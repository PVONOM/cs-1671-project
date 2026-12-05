"""Command line for the LLM tagging experiments. Run from the project folder:

  python -m llm_tagging.run preview --mode knn          # show one prompt, no API call
  python -m llm_tagging.run run --limit 20              # pilot: the same 20 turns every time
  python -m llm_tagging.run run                         # all 454 gold turns
  python -m llm_tagging.run score --confusions          # score every run, write *_with_llm_preds.csv

A run's name is built from its settings (e.g. zero-apls-qwen3.5-9b-noreason) unless
--name is given. Its settings are stored on first use and reused by later commands.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

from . import score as scoring
from .data import Corpus, load
from .tagger import (MODES, REASONING, RUNS_DIR, RequestBuilder, RunConfig, RunStore, make_client, run,
                     total_spent)

CONFIG_FLAGS = ("mode", "guide", "model", "reasoning", "k", "context", "hint_columns",
                "provider", "quantization", "temperature")


def default_name(cfg: RunConfig) -> str:
    reasoning = "noreason" if cfg.reasoning == "none" else cfg.reasoning
    name = f"{cfg.mode}-{cfg.guide}-{cfg.model.split('/')[-1]}-{reasoning}"
    if cfg.mode in ("fixed", "knn"):
        name += f"-k{cfg.k}"
    if not cfg.context:
        name += "-noctx"
    return name


def resolve_config(args) -> tuple[RunConfig, RunStore]:
    """The stored settings of an existing run, or new settings from the flags."""
    given = {f: getattr(args, f) for f in CONFIG_FLAGS if getattr(args, f) is not None}
    name = args.name or default_name(RunConfig(name="", **given))
    store = RunStore(name)
    if not store.exists():
        return RunConfig(name=name, **given), store
    cfg = store.load_config()
    clash = {f: (getattr(cfg, f), v) for f, v in given.items() if getattr(cfg, f) != v}
    if clash:
        sys.exit(f"run {name!r} already exists with different settings {clash}; "
                 f"pick a new --name or drop those flags")
    return cfg, store


def select_turns(corpus: Corpus, limit: int | None, folds: list[int] | None, ids: list[str] | None):
    """Gold turns in a fixed random order, so --limit N always picks the same N turns."""
    turns = sorted(corpus.gold_turns(), key=lambda t: t.id)
    random.Random(0).shuffle(turns)
    if ids:
        wanted = set(ids)
        turns = [t for t in turns if t.id in wanted]
    if folds is not None:
        turns = [t for t in turns if t.fold in folds]
    return turns[:limit] if limit else turns


def cmd_preview(args, corpus):
    cfg, _ = resolve_config(args)
    turns = select_turns(corpus, None, args.folds, [args.turn] if args.turn else None)
    if not turns:
        sys.exit("no matching turn")
    turn = turns[0]
    system, user = RequestBuilder(corpus, cfg).prompt(turn)
    print(f"===== run {cfg.name} | {cfg.model} | turn {turn.id} (fold {turn.fold}, {len(turn.pieces)} pieces)")
    print("===== SYSTEM\n" + system)
    print("===== USER\n" + user)
    if turn.fully_gold:
        print("===== GOLD\n" + " ".join(f"{a}/{b}" for a, b in zip(turn.pieces, turn.gold_tags())))
    print(f"\n~{len(system) // 4:,} system tokens, ~{len(user) // 4:,} user tokens (characters / 4)")


def cmd_run(args, corpus):
    cfg, store = resolve_config(args)
    client = make_client()
    if not store.exists():
        store.save_config(cfg)
    turns = select_turns(corpus, args.limit, args.folds, args.turns)
    print(f"run {cfg.name}: {len(turns)} turns selected")
    run(corpus, cfg, store, turns, budget=args.budget, workers=args.workers, client=client)
    print_score(corpus, cfg.name)


def print_score(corpus, name, confusions=False):
    stats = scoring.add_run_column(corpus, name)
    if not stats["turns_ok"]:
        print(f"{name}: no successful turns yet")
        return
    scoring.report(corpus, name, stats)
    if confusions:
        scoring.confusions(corpus, name)


def cmd_score(args, corpus):
    existing = os.listdir(RUNS_DIR) if os.path.isdir(RUNS_DIR) else []
    names = args.names or sorted(d for d in existing if RunStore(d).exists())
    if not names:
        sys.exit("no runs to score")
    for name in names:
        print_score(corpus, name, args.confusions)
    for p in scoring.save(corpus):
        print("saved", p)
    print(f"\ntotal spent across all runs: ${total_spent():.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m llm_tagging.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def config_flags(p):
        p.add_argument("--name", help="run name (default: built from the settings)")
        p.add_argument("--mode", choices=MODES, help="default zero")
        p.add_argument("--guide", choices=["ptb", "apls"], help="instruction layers (default apls)")
        p.add_argument("--model", help="OpenRouter model id (default qwen/qwen3.5-9b)")
        p.add_argument("--reasoning", choices=REASONING, help="default none (reasoning off)")
        p.add_argument("--provider", help="the one provider to use (default deepinfra)")
        p.add_argument("--quantization", help="required precision (default bf16)")
        p.add_argument("--temperature", type=float, help="default 0")
        p.add_argument("--k", type=int, help="few-shot examples for fixed/knn (default 8)")
        p.add_argument("--no-context", dest="context", action="store_const", const=False,
                       help="leave out the previous turn")
        p.add_argument("--hint-columns", nargs="+", help="tagger columns shown in correct mode")
        p.add_argument("--folds", type=int, nargs="+", help="only turns in these folds")

    p = sub.add_parser("preview", help="print the prompt for one turn (no API call)")
    config_flags(p)
    p.add_argument("--turn", help="turn id such as CB01-12 (default: first pilot turn)")
    p.set_defaults(func=cmd_preview)

    p = sub.add_parser("run", help="tag turns")
    config_flags(p)
    p.add_argument("--limit", type=int, help="only the first N turns of the fixed pilot order")
    p.add_argument("--turns", nargs="+", help="only these turn ids")
    p.add_argument("--workers", type=int, default=4, help="requests in parallel (default 4)")
    p.add_argument("--budget", type=float, default=1.0,
                   help="stop before total spending across all runs reaches this many dollars (default 1)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("score", help="score runs and write *_with_llm_preds.csv")
    p.add_argument("names", nargs="*", help="runs to score (default: all)")
    p.add_argument("--confusions", action="store_true")
    p.set_defaults(func=cmd_score)

    args = ap.parse_args(argv)
    args.func(args, load())


if __name__ == "__main__":
    main()
