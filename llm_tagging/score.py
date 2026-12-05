"""Join per-piece LLM tags back into words and score them like the notebook does.

Scoring is exact match per word against the gold string (e.g. "PRP VBP"), the same
rule as get_accuracy_scores.py and the notebook. Every run is compared with the
existing taggers on exactly the gold words it covers, so a 20-turn pilot is compared
fairly with the baselines on those same 20 turns.
"""
from __future__ import annotations

import os
from collections import Counter

import pandas as pd

from .data import ROOT, Corpus
from .tagger import RunStore, cost

BASELINES = {"Stanford bidirectional": "pos_tags_bidirectional",
             "Flair": "flair_pos_tags",
             "QCRI BERT": "qcri_bert",
             "BERT + linear (CV)": "bert_linear_cv",
             "RoBERTa + linear (CV)": "roberta_linear_cv"}


def column_name(run: str) -> str:
    return f"llm_{run}"


def add_run_column(corpus: Corpus, run: str) -> dict:
    """Write the run's word-level predictions into corpus.dfs[*]['llm_<run>']. Returns run stats."""
    store = RunStore(run)
    recs = store.records()
    turns = corpus.by_id()
    col = column_name(run)
    for df in corpus.dfs.values():
        df[col] = pd.NA
    ok = [r for r in recs.values() if r["ok"]]
    for r in ok:
        tags = iter(r["tags"])
        turn = turns[r["id"]]
        df = corpus.dfs[turn.file]
        for w in turn.words:
            df.at[w.row, col] = " ".join(next(tags) for _ in w.pieces)
    return {"turns_ok": len(ok), "turns_failed": len(recs) - len(ok),
            "piece_mismatches": sum(r["piece_mismatches"] for r in ok),
            "served_by": Counter(r["provider"] for r in ok),
            "cost": cost(store.all_records()), "config": store.load_config()}


def _acc(g: pd.DataFrame, col: str) -> float:
    return 100 * (g[col] == g["golden"]).mean() if len(g) else float("nan")


def report(corpus: Corpus, run: str, stats: dict) -> pd.DataFrame:
    col = column_name(run)
    gold = {n: d[d["golden"].notna()] for n, d in corpus.dfs.items()}
    total = sum(len(g) for g in gold.values())
    cov = {n: g[g[col].notna()] for n, g in gold.items()}
    pooled = pd.concat(cov.values())
    uh = pooled["golden"] == "UH"
    rows = {label: {**{n: _acc(g, c) for n, g in cov.items()},
                    "Pooled": _acc(pooled, c),
                    "UH": _acc(pooled[uh], c),
                    "non-UH": _acc(pooled[~uh], c)}
            for label, c in {f"LLM: {run}": col, **BASELINES}.items()}
    table = pd.DataFrame(rows).T.round(2)

    cfg, c = stats["config"], stats["cost"]
    print(f"\n=== {run}: mode={cfg.mode} guide={cfg.guide} model={cfg.model} reasoning={cfg.reasoning}"
          + (f" k={cfg.k}" if cfg.mode in ("fixed", "knn") else ""))
    print("served by: " + ", ".join(f"{p} ({n} turns)" for p, n in stats["served_by"].most_common()))
    print(f"turns ok {stats['turns_ok']}, failed {stats['turns_failed']}; "
          f"gold words covered {len(pooled)}/{total} ({100 * len(pooled) / total:.1f}%); "
          f"echoed-piece mismatches {stats['piece_mismatches']}")
    print(f"tokens: input {c['input']:,}, cache read {c['cache_read']:,}, output {c['output']:,}; "
          f"cost ${c['usd']:.4f}")
    print("Accuracy (%) on the covered gold words:")
    print(table.to_string())
    return table


def confusions(corpus: Corpus, run: str, n: int = 10):
    col = column_name(run)
    g = pd.concat(d[d["golden"].notna() & d[col].notna()] for d in corpus.dfs.values())
    wrong = g[g[col] != g["golden"]]
    print(f"\n{run}: top confusions (gold -> predicted)")
    print(wrong.groupby(["golden", col]).size().nlargest(n).to_string())
    print(f"\n{run}: words with the most errors")
    print(wrong["token"].value_counts().head(n).to_string())


def save(corpus: Corpus) -> list[str]:
    """Write *_with_llm_preds.csv: the transformer-preds columns plus one llm_<run> column per run."""
    paths = []
    for name, df in corpus.dfs.items():
        path = os.path.join(ROOT, f"{name}interview1_with_llm_preds.csv")
        df.to_csv(path, index=False)
        paths.append(path)
    return paths
