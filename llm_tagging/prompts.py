"""Prompt text, output schema, and few-shot example selection.

Two layers of instructions, so their effect can be measured separately:
- PTB_GUIDE: standard Penn Treebank conventions, plus how the input is pre-split.
  Nothing in it was read off the gold data.
- APLS_GUIDE: conventions of the APLS gold annotation that depart from or sharpen
  PTB (fillers as UH, prepositional "to" as IN, lowercase names as NNP). These were
  identified by looking at the gold tags, which include the test turns, so report
  results with and without this block (--guide ptb vs --guide apls).
"""
from __future__ import annotations

import math
import random
from collections import Counter

from .data import Turn

# The 36 Penn Treebank word-level tags. The transcripts have no punctuation, so the
# punctuation tags are left out, and so is the gold data's one typo tag, "MMP".
PTB_TAGS = {
    "CC": "coordinating conjunction (and, but, or)",
    "CD": "cardinal number (one, nineteen, fifty)",
    "DT": "determiner (the, a, this, that, no, all, some)",
    "EX": "existential there (there is, there were)",
    "FW": "foreign word",
    "IN": "preposition or subordinating conjunction (in, of, because, if)",
    "JJ": "adjective",
    "JJR": "comparative adjective (bigger, more + adjective is RBR + JJ)",
    "JJS": "superlative adjective (biggest)",
    "LS": "list item marker",
    "MD": "modal (can, could, will, would, should, 'll, 'd = would)",
    "NN": "common noun, singular or mass",
    "NNS": "common noun, plural",
    "NNP": "proper noun, singular",
    "NNPS": "proper noun, plural",
    "PDT": "predeterminer (all the, both the, half a)",
    "POS": "possessive ending ('s)",
    "PRP": "personal pronoun (i, you, he, it, them, myself)",
    "PRP$": "possessive pronoun (my, your, their)",
    "RB": "adverb (also n't, not)",
    "RBR": "comparative adverb",
    "RBS": "superlative adverb",
    "RP": "particle (pick UP, find OUT)",
    "SYM": "symbol",
    "TO": "to",
    "UH": "interjection",
    "VB": "verb, base form",
    "VBD": "verb, past tense",
    "VBG": "verb, gerund or present participle",
    "VBN": "verb, past participle",
    "VBP": "verb, non-3rd-person singular present",
    "VBZ": "verb, 3rd-person singular present",
    "WDT": "wh-determiner (which, that as a relative pronoun)",
    "WP": "wh-pronoun (who, what)",
    "WP$": "possessive wh-pronoun (whose)",
    "WRB": "wh-adverb (when, where, why, how)",
}
PTB_GUIDE = """\
You are an expert linguistic annotator. You assign Penn Treebank part-of-speech tags to transcribed conversational speech from sociolinguistic interviews.

# Input
- You get one speaker turn, already split into numbered pieces. Contractions are pre-split in Penn Treebank style: "don't" is "do" + "n't", "i'm" is "i" + "'m", "gonna" is "gon" + "na", "wanna" is "wan" + "na".
- The transcripts are all lowercase and have no punctuation, so capitalization tells you nothing.
- You may also get the previous turn, for context only. Do not tag it.

# Output
Return exactly one tag per numbered piece, in order, and copy each piece exactly as given. Never merge, split, skip or add pieces, even when the speech is disfluent.

# Conventions
- Follow the standard Penn Treebank tagging guidelines.
- Contraction pieces: "n't" is RB; "'m" and "'re" are VBP; "'s" is VBZ (is/has) or POS (possessive); "'ll" is MD; "'d" is MD (would) or VBD (had); "'ve" is VBP or VB. "gon" + "na" is VBG + TO. "wan" + "na" gets the tag "want" would get, then TO.
- Disfluencies: tag a repeated or restarted word as it would be tagged in its complete form; tag a cut-off fragment as the word it most likely starts.
- Spoken material that is not a word in a grammatical role (fillers, hesitations, backchannels, exclamations) is UH.

# Tags
""" + "\n".join(f"- {t}: {d}" for t, d in PTB_TAGS.items())

APLS_GUIDE = """

# Conventions of this annotation project
These override the general conventions above where they differ.
- Lowercase names are still proper nouns: people, places (including Pittsburgh neighborhoods, streets and rivers), organizations and brands are NNP, or NNPS if plural.
- Fillers, backchannels, interjections and discourse markers are UH: um, uh, mmm, hmm, mhm, huh, oh, yeah, yes, okay, alright; "no" as an answer; "right" as a response or tag question; "well" opening or hedging an utterance; and "like" as a discourse marker or hedge (not as a verb or a comparison preposition).
- "to" is TO before a verb (infinitive) and IN when it introduces a noun phrase (preposition): "want to/TO go", "close to/IN the turnpike".
- "that" is DT as a demonstrative, WDT as a relative pronoun, IN as a complementizer ("i think that/IN ...").
- "there" is EX in "there is/was/are"; otherwise RB."""


GUIDES = {"ptb": PTB_GUIDE, "apls": PTB_GUIDE + APLS_GUIDE}

# One {piece, tag} entry per input piece. A schema cannot fix the array length, so
# tagger.parse_response checks it.
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "tags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "piece": {"type": "string"},
                    "tag": {"type": "string", "enum": list(PTB_TAGS)},
                },
                "required": ["piece", "tag"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["tags"],
    "additionalProperties": False,
}


# ---------- formatting ----------

SHORT_NAMES = {"flair_pos_tags": "flair",
               "pos_tags_bidirectional": "stanford",
               "pos_tags_left3words": "stanford_l3w"}


def format_example(turn: Turn) -> str:
    """A tagged example turn: piece/TAG pairs on one line."""
    return " ".join(f"{p}/{t}" for p, t in zip(turn.pieces, turn.gold_tags()))


def examples_block(examples: list[Turn]) -> str:
    lines = ["# Tagged examples from the same interviews"]
    lines += [f"Example {i}: {format_example(t)}" for i, t in enumerate(examples, 1)]
    return "\n".join(lines)


def hints_for(turn: Turn, df, columns: list[str]) -> list[str]:
    """Per-piece hint strings from other taggers' columns, for the correction mode.

    A tagger's word-level tag string is split across the word's pieces when the counts
    match (Stanford: "PRP VBP" for i + 'm). Otherwise (Flair gives "wanna" one tag) the
    whole string is shown on the word's first piece.
    """
    out = []
    for w in turn.words:
        per_piece = [[] for _ in w.pieces]
        for col in columns:
            val = df.at[w.row, col]
            tags = val.split() if isinstance(val, str) else []
            name = SHORT_NAMES.get(col, col)
            if len(tags) == len(w.pieces):
                for k, t in enumerate(tags):
                    per_piece[k].append(f"{name}={t}")
            elif tags:
                per_piece[0].append(f"{name}={' '.join(tags)} (whole word)")
        out.extend("; ".join(h) for h in per_piece)
    return out


def user_text(turn: Turn, previous: Turn | None, examples: list[Turn] | None,
              hints: list[str] | None) -> str:
    parts = []
    if examples:
        parts.append(examples_block(examples))
    if previous is not None:
        words = previous.text().split()
        ctx = " ".join(words[-60:])
        parts.append(f"# Previous turn (context only, do not tag)\n{'... ' if len(words) > 60 else ''}{ctx}")
    lines = []
    for i, p in enumerate(turn.pieces, 1):
        line = f"{i}\t{p}"
        if hints is not None and hints[i - 1]:
            line += f"\t[{hints[i - 1]}]"
        lines.append(line)
    head = f"# Turn to tag ({len(turn.pieces)} pieces)"
    if hints is not None:
        head += ("\nThe bracketed tags come from automatic taggers. They are usually right "
                 "but make mistakes; keep a suggestion only when you agree with it.")
    parts.append(head + "\n" + "\n".join(lines))
    return "\n\n".join(parts)


# ---------- few-shot selection ----------
# Examples always come from fully gold turns in OTHER folds than the turn being tagged,
# so no test turn is ever shown to the model as an example of itself.

def example_pool(turns: list[Turn], test_fold: int, min_len: int = 5, max_len: int = 60) -> list[Turn]:
    """Fully gold turns from other folds. Turns whose gold uses a tag outside PTB_TAGS
    (the "MMP" typo for "shadyside") are left out, so examples never show an invalid tag."""
    return [t for t in turns
            if t.fold != test_fold and t.fully_gold and min_len <= len(t.pieces) <= max_len
            and all(g in PTB_TAGS for g in t.gold_tags())]


def select_fixed(pool: list[Turn], k: int, seed: int = 0) -> list[Turn]:
    """Greedy tag coverage: repeatedly add the turn bringing the most unseen tags.

    Ties are broken by a seeded shuffle, so the choice is deterministic per fold.
    """
    rng = random.Random(seed)
    cand = sorted(pool, key=lambda t: t.id)
    rng.shuffle(cand)
    chosen, seen = [], set()
    for _ in range(min(k, len(cand))):
        best = max(cand, key=lambda t: (len(set(t.gold_tags()) - seen), -abs(len(t.pieces) - 20)))
        chosen.append(best)
        seen |= set(best.gold_tags())
        cand.remove(best)
    return chosen


class KnnSelector:
    """TF-IDF cosine similarity over lowercased pieces; returns the k most similar pool turns."""

    def __init__(self, all_turns: list[Turn]):
        df = Counter()
        for t in all_turns:
            df.update(set(t.pieces))
        n = len(all_turns)
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self._vec = {}

    def vec(self, turn: Turn) -> dict[str, float]:
        if turn.id not in self._vec:
            tf = Counter(turn.pieces)
            v = {w: c * self.idf[w] for w, c in tf.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self._vec[turn.id] = {w: x / norm for w, x in v.items()}
        return self._vec[turn.id]

    def select(self, target: Turn, pool: list[Turn], k: int) -> list[Turn]:
        tv = self.vec(target)
        def sim(t):
            v = self.vec(t)
            return sum(x * v.get(w, 0.0) for w, x in tv.items())
        return sorted(pool, key=lambda t: (-sim(t), t.id))[:k]
