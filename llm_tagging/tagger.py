"""Send turns to a model on OpenRouter, check the replies and store the results.

Each run lives in llm_tagging/runs/<name>/:
  config.json   the settings the run was started with (fixed for the life of the run)
  preds.jsonl   one record per attempt; the latest record per turn wins, and the
                charged cost of every attempt counts toward the spending cap
Running again only sends turns without a successful record, so an interrupted or
partly failed run can simply be started again.
"""
from __future__ import annotations

import glob
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field

import httpx

from . import prompts
from .data import Corpus, Turn

RUNS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
MODES = ("zero", "fixed", "knn", "correct")
REASONING = ("none", "minimal", "low", "medium", "high")
BASE_URL = "https://openrouter.ai/api/v1"
MAX_TRIES = 5


@dataclass
class RunConfig:
    name: str
    mode: str = "zero"                 # zero | fixed | knn | correct
    guide: str = "apls"                # ptb | apls (see prompts.py)
    model: str = "qwen/qwen3.5-9b"
    reasoning: str = "none"            # none turns reasoning off
    k: int = 8                         # few-shot examples (fixed, knn)
    context: bool = True               # include the previous turn as context
    hint_columns: list[str] = field(default_factory=lambda: ["flair_pos_tags", "pos_tags_bidirectional"])
    max_tokens: int = 8000             # reasoning counts toward this
    provider: str = "deepinfra"        # the one provider this run may use
    quantization: str = "bf16"
    temperature: float = 0.0


class RunStore:
    def __init__(self, name: str):
        self.dir = os.path.join(RUNS_DIR, name)
        self.preds_path = os.path.join(self.dir, "preds.jsonl")
        self.config_path = os.path.join(self.dir, "config.json")
        self._lock = threading.Lock()

    def exists(self) -> bool:
        return os.path.exists(self.config_path)

    def load_config(self) -> RunConfig:
        with open(self.config_path, encoding="utf-8") as f:
            return RunConfig(**json.load(f))

    def save_config(self, cfg: RunConfig):
        os.makedirs(self.dir, exist_ok=True)
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(asdict(cfg), f, indent=2)

    def all_records(self) -> list[dict]:
        if not os.path.exists(self.preds_path):
            return []
        with open(self.preds_path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def records(self) -> dict[str, dict]:
        """Latest record per turn id; a successful record is never replaced by a failure."""
        out = {}
        for r in self.all_records():
            if r["ok"] or not out.get(r["id"], {}).get("ok"):
                out[r["id"]] = r
        return out

    def append(self, record: dict):
        with self._lock, open(self.preds_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def total_spent() -> float:
    """Dollars charged so far by OpenRouter across every run, failed attempts included."""
    return sum(cost(RunStore(os.path.basename(d)).all_records())["usd"]
               for d in glob.glob(os.path.join(RUNS_DIR, "*")))


# ---------- requests ----------

class RequestBuilder:
    def __init__(self, corpus: Corpus, cfg: RunConfig):
        self.corpus, self.cfg = corpus, cfg
        self._fixed = {}
        self._knn = prompts.KnnSelector(corpus.gold_turns()) if cfg.mode == "knn" else None

    def fixed_examples(self, fold: int) -> list[Turn]:
        if fold not in self._fixed:
            pool = prompts.example_pool(self.corpus.turns, fold)
            self._fixed[fold] = prompts.select_fixed(pool, self.cfg.k, seed=fold)
        return self._fixed[fold]

    def prompt(self, turn: Turn) -> tuple[str, str]:
        """(system text, user text). The system text is the same for every turn of a fold."""
        cfg = self.cfg
        system, examples, hints = prompts.GUIDES[cfg.guide], None, None
        if cfg.mode == "fixed":
            system += "\n\n" + prompts.examples_block(self.fixed_examples(turn.fold))
        elif cfg.mode == "knn":
            examples = self._knn.select(turn, prompts.example_pool(self.corpus.turns, turn.fold), cfg.k)
        elif cfg.mode == "correct":
            hints = prompts.hints_for(turn, self.corpus.dfs[turn.file], cfg.hint_columns)
        previous = self.corpus.previous(turn) if cfg.context else None
        return system, prompts.user_text(turn, previous, examples, hints)

    def body(self, turn: Turn) -> dict:
        """Chat completions request. Routing only uses the configured provider at the
        configured precision, and only if it supports every parameter sent, keeps no
        data and does not train on it; otherwise the request fails."""
        cfg = self.cfg
        system, user = self.prompt(turn)
        return {
            "model": cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": cfg.max_tokens,
            "temperature": cfg.temperature,
            "reasoning": {"enabled": False} if cfg.reasoning == "none" else {"effort": cfg.reasoning},
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "pos_tags", "strict": True,
                                                "schema": prompts.OUTPUT_SCHEMA}},
            "provider": {"order": [cfg.provider], "allow_fallbacks": False,
                         "quantizations": [cfg.quantization], "require_parameters": True,
                         "zdr": True, "data_collection": "deny"},
        }


# ---------- replies ----------

def new_record(turn: Turn, error: str | None = None) -> dict:
    return {"id": turn.id, "fold": turn.fold, "ok": False, "tags": None, "error": error,
            "model": None, "provider": None, "finish_reason": None, "usage": None}


def parse_response(data: dict, turn: Turn) -> dict:
    """ok only if the reply has exactly one tag per piece."""
    rec = new_record(turn)
    u = data.get("usage") or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    rec.update(model=data.get("model"), provider=data.get("provider"),
               usage={"input": (u.get("prompt_tokens") or 0) - cached, "cache_read": cached,
                      "output": u.get("completion_tokens") or 0, "usd": u.get("cost") or 0.0})
    choice = (data.get("choices") or [{}])[0]
    rec["finish_reason"] = choice.get("finish_reason")
    error = data.get("error") or choice.get("error")
    if error:
        rec["error"] = f"api error: {error}"
        return rec
    if rec["finish_reason"] == "length":
        rec["error"] = "hit max_tokens"
        return rec
    text = (choice.get("message") or {}).get("content")
    try:
        items = json.loads(text)["tags"]
        pieces, tags = [t["piece"] for t in items], [t["tag"] for t in items]
    except (TypeError, ValueError, KeyError) as e:
        rec["error"] = f"unparseable output: {e}"
        rec["raw_text"] = (text or "")[:2000]
        return rec
    want = turn.pieces
    if len(tags) != len(want):
        rec["error"] = f"length mismatch: got {len(tags)} tags for {len(want)} pieces"
        rec["raw_text"] = text
        return rec
    # Same length: accept by position, but count echoed pieces that differ.
    rec["piece_mismatches"] = sum(a.strip().lower() != b.lower() for a, b in zip(pieces, want))
    rec["tags"] = tags
    rec["ok"] = True
    return rec


# ---------- running ----------

class StopRun(Exception):
    """Every further request would fail or overspend (bad key, no credits, budget reached)."""


def make_client() -> httpx.Client:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit(
            "OPENROUTER_API_KEY is not set. In your own PowerShell window (not in a chat), run\n"
            '  $env:OPENROUTER_API_KEY = "<your key>"\n'
            'or set it permanently with  setx OPENROUTER_API_KEY "<your key>"  and open a new terminal.')
    return httpx.Client(base_url=BASE_URL, headers={"Authorization": f"Bearer {key}"},
                        timeout=httpx.Timeout(180.0, connect=20.0))


def send(client: httpx.Client, body: dict, turn: Turn) -> dict:
    """One request, retrying rate limits, server errors and dropped connections."""
    last = None
    for attempt in range(MAX_TRIES):
        if attempt:
            time.sleep(min(60, 2 ** attempt) + random.random())
        try:
            r = client.post("/chat/completions", json=body)
        except httpx.TransportError as e:
            last = f"{type(e).__name__}: {e}"
            continue
        if r.status_code in (401, 402, 403):
            raise StopRun(f"HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            continue
        try:
            data = r.json()
        except ValueError:
            data = None
        if r.status_code != 200 or not isinstance(data, dict):
            return new_record(turn, f"HTTP {r.status_code}: {r.text[:500]}")
        return parse_response(data, turn)
    return new_record(turn, f"gave up after {MAX_TRIES} tries: {last}")


def run(corpus: Corpus, cfg: RunConfig, store: RunStore, turns: list[Turn], budget: float,
        client: httpx.Client, workers: int = 4) -> list[dict]:
    """Tag the turns that have no successful record yet. Stops before total spending
    across all runs reaches `budget` dollars (it may pass it by the requests in flight)."""
    builder = RequestBuilder(corpus, cfg)
    done = {i for i, r in store.records().items() if r["ok"]}
    todo = [t for t in turns if t.id not in done]
    spent = total_spent()
    print(f"{len(turns) - len(todo)} of {len(turns)} turns already done; sending {len(todo)}. "
          f"Spent so far (all runs): ${spent:.4f} of ${budget:.2f}")
    lock, stop = threading.Lock(), threading.Event()

    def one(turn: Turn) -> dict | None:
        nonlocal spent
        if stop.is_set():
            return None
        if spent >= budget:
            stop.set()
            raise StopRun(f"budget of ${budget:.2f} reached (spent ${spent:.4f})")
        try:
            rec = send(client, builder.body(turn), turn)
        except StopRun:
            stop.set()
            raise
        with lock:
            spent += rec["usage"]["usd"] if rec["usage"] else 0.0
        store.append(rec)
        return rec

    out, stopped = [], None
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, t) for t in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                rec = fut.result()
            except StopRun as e:
                stopped = stopped or str(e)
                continue
            if rec is None:
                continue
            out.append(rec)
            print(f"[{i}/{len(todo)}] {rec['id']}: " + ("ok" if rec["ok"] else f"FAILED ({rec['error']})"))
    if stopped:
        print(f"stopped early: {stopped}")
    print(f"spent so far (all runs): ${spent:.4f}")
    return out


def cost(records: list[dict]) -> dict:
    """Token totals and the dollars OpenRouter charged."""
    tot = {"input": 0, "cache_read": 0, "output": 0, "usd": 0.0}
    for r in records:
        for k in tot:
            tot[k] += (r.get("usage") or {}).get(k, 0)
    return tot
