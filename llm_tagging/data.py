"""Load the APLS interviews and split them into the turns the LLM tags.

Preprocessing matches bert_roberta_pos_eval.ipynb: same cleaning, same Treebank
contraction split and same turn-level 5-fold assignment, so LLM results are
comparable fold for fold with the notebook's.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd
from nltk.tokenize import TreebankWordTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Gold tags, the original taggers and the notebook's transformer predictions, one row per word.
FILES = {"CB01": "CB01interview1_with_transformer_preds.csv",
         "HD20": "HD20interview1_with_transformer_preds.csv"}
SEED = 0
N_FOLDS = 5

_tb = TreebankWordTokenizer()


def split_word(word: str) -> list[str]:
    """i'm -> [i, 'm]; don't -> [do, n't]; wanna -> [wan, na]."""
    return _tb.tokenize(word) or [word]


@dataclass
class Word:
    row: int            # row index in the interview's DataFrame
    token: str
    pieces: list[str]
    gold: str | None    # word-level gold string, e.g. "PRP VBP" for "i'm"

    @property
    def gold_pieces(self) -> list[str] | None:
        """One gold tag per piece, or None if there is no gold or the counts differ."""
        if self.gold is None:
            return None
        tags = self.gold.split()
        return tags if len(tags) == len(self.pieces) else None


@dataclass
class Turn:
    file: str
    turn: int
    fold: int
    words: list[Word]

    @property
    def id(self) -> str:
        return f"{self.file}-{self.turn}"

    @property
    def pieces(self) -> list[str]:
        return [p for w in self.words for p in w.pieces]

    @property
    def has_gold(self) -> bool:
        return any(w.gold is not None for w in self.words)

    @property
    def fully_gold(self) -> bool:
        """Every word has one gold tag per piece, so the turn can serve as an example."""
        return all(w.gold_pieces is not None for w in self.words)

    def gold_tags(self) -> list[str]:
        return [t for w in self.words for t in w.gold_pieces]

    def text(self) -> str:
        return " ".join(w.token for w in self.words)


@dataclass
class Corpus:
    dfs: dict[str, pd.DataFrame]       # one DataFrame per interview, one row per word
    turns: list[Turn]                  # every turn, in file then turn order

    def __post_init__(self):
        self._prev = {b.id: a for a, b in zip(self.turns, self.turns[1:]) if a.file == b.file}

    def by_id(self) -> dict[str, Turn]:
        return {t.id: t for t in self.turns}

    def gold_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.has_gold]

    def previous(self, turn: Turn) -> Turn | None:
        """The turn just before this one in the same interview (any speaker)."""
        return self._prev.get(turn.id)


def load() -> Corpus:
    dfs = {}
    for name, fn in FILES.items():
        df = pd.read_csv(os.path.join(ROOT, fn))
        df = df[df["token"].notna()].reset_index(drop=True)
        df["token"] = df["token"].astype(str).replace({"TRUE": "true"})
        dfs[name] = df

    groups = {(name, int(turn)): g for name, df in dfs.items() for turn, g in df.groupby("turn", sort=True)}

    # Same fold assignment as the notebook: shuffle the turn keys with SEED, deal round-robin.
    tk = pd.DataFrame(list(groups), columns=["file", "turn"])
    tk = tk.sample(frac=1, random_state=SEED).reset_index(drop=True)
    fold_of = {(f, t): i % N_FOLDS for i, (f, t) in enumerate(zip(tk["file"], tk["turn"]))}

    turns = []
    for (name, turn), g in groups.items():
        words = [Word(row=int(r), token=tok, pieces=split_word(tok),
                      gold=gold if isinstance(gold, str) else None)
                 for r, tok, gold in zip(g.index, g["token"], g["golden"])]
        turns.append(Turn(file=name, turn=turn, fold=fold_of[(name, turn)], words=words))
    return Corpus(dfs=dfs, turns=turns)
