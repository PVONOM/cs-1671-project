"""Error analysis for all taggers, computed from the notebooks' saved predictions.

Reads the *_with_twostage_uncased_preds.csv files written by bert_twostage_uncased_pos_eval.ipynb.
They carry every earlier prediction column too (Stanford, Flair, QCRI, frozen probes, fine-tuned
and two-stage BERT). If the *_with_apls_holdout_preds.csv files (from bert_apls_holdout_eval.ipynb)
have been copied into this folder, the APLS holdout section is printed as well.
Needs only pandas; run from anywhere:  python POS-tagging/error_analysis.py
"""
import math
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = {"CB01": "CB01interview1_with_twostage_uncased_preds.csv",
         "HD20": "HD20interview1_with_twostage_uncased_preds.csv"}
MODELS = {"Stanford left3words": "pos_tags_left3words",
          "Stanford bidirectional": "pos_tags_bidirectional",
          "Flair": "flair_pos_tags",
          "QCRI BERT": "qcri_bert",
          "BERT + linear": "bert_linear_cv",
          "RoBERTa + linear": "roberta_linear_cv",
          "BERT top-4 fine-tune": "bert_top4_ft_cv",
          "BERT full fine-tune": "bert_full_ft_cv",
          "BERT-cased EWT only": "bert_ewt_only",
          "BERT-cased two-stage": "bert_twostage_cv",
          "BERT-uncased EWT only": "bert_uncased_ewt_only",
          "BERT-uncased two-stage": "bert_uncased_twostage_cv"}
CONFUSION_COLS = ["flair_pos_tags", "qcri_bert", "bert_linear_cv", "bert_full_ft_cv",
                  "bert_twostage_cv", "bert_uncased_twostage_cv"]
EXAMPLE_COLS = ["flair_pos_tags", "qcri_bert", "bert_linear_cv", "bert_twostage_cv", "bert_uncased_twostage_cv"]

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)

dfs = {n: pd.read_csv(os.path.join(HERE, f)) for n, f in FILES.items()}
gold = {n: d[d["golden"].notna()].assign(file=n) for n, d in dfs.items()}
g = pd.concat(gold.values())
g["interviewee"] = g["speaker"] == g["file"]   # interviewee rows carry the file name as speaker


def acc(df, col, mask=None):
    df = df if mask is None else df[mask]
    return 100 * (df[col] == df["golden"]).mean()


def f1(tag, col):
    pred, true = g[col] == tag, g["golden"] == tag
    tp = (pred & true).sum()
    if tp == 0:
        return 0.0
    p, r = tp / pred.sum(), tp / true.sum()
    return 100 * 2 * p * r / (p + r)


def mcnemar(ok_a, ok_b):
    """Exact two-sided McNemar test on two boolean 'correct' series."""
    x, y = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    p = min(1.0, 2 * sum(math.comb(x + y, i) for i in range(min(x, y) + 1)) / 2 ** (x + y)) if x + y else 1.0
    return x, y, p


print("== Accuracy (%), exact match on gold words")
table = pd.DataFrame({**{n: [acc(d, c) for c in MODELS.values()] for n, d in gold.items()},
                      "Pooled": [acc(g, c) for c in MODELS.values()],
                      "Errors": [int((g[c] != g["golden"]).sum()) for c in MODELS.values()]}, index=list(MODELS))
print(table.round(2), "\n")

print("== Accuracy (%) by speaker (CB01 = white speaker's interview, HD20 = Black speaker's interview)")
subsets = {"CB01 interview": g["file"] == "CB01", "HD20 interview": g["file"] == "HD20",
           "CB01 interviewee": (g["file"] == "CB01") & g["interviewee"],
           "HD20 interviewee": (g["file"] == "HD20") & g["interviewee"],
           "CB01 interviewer": (g["file"] == "CB01") & ~g["interviewee"],
           "HD20 interviewer": (g["file"] == "HD20") & ~g["interviewee"]}
by_spk = pd.DataFrame({s: [acc(g, c, m) for c in MODELS.values()] for s, m in subsets.items()}, index=list(MODELS))
by_spk["Interviewee gap"] = by_spk["CB01 interviewee"] - by_spk["HD20 interviewee"]
print("words:", {s: int(m.sum()) for s, m in subsets.items()})
print(by_spk.round(2), "\n")

print("== Each model vs Flair, pooled (exact McNemar test)")
f_ok = g["flair_pos_tags"] == g["golden"]
rows = []
for name, col in MODELS.items():
    if col == "flair_pos_tags":
        continue
    x, y, p = mcnemar(g[col] == g["golden"], f_ok)
    rows.append({"model": name, "only model right": x, "only Flair right": y, "p": round(p, 4)})
print(pd.DataFrame(rows).to_string(index=False), "\n")

print("== Accuracy (%) on fillers (gold UH) vs all other words")
uh = g["golden"] == "UH"
print(pd.DataFrame({"UH": [acc(g, c, uh) for c in MODELS.values()],
                    "non-UH": [acc(g, c, ~uh) for c in MODELS.values()]},
                   index=list(MODELS)).round(1), "\n")

print("== Per-tag F1 (%), 14 most frequent gold tags")
top = g["golden"].value_counts().head(14)
print(pd.DataFrame({"n": top, **{m: [f1(t, c) for t in top.index] for m, c in MODELS.items()}}).round(1), "\n")

for col in CONFUSION_COLS:
    wrong = g[g[col] != g["golden"]]
    print(f"== {col}: top 10 confusions (gold -> predicted)")
    print(wrong.groupby(["golden", col]).size().nlargest(10).to_string(), "\n")
    print(f"== {col}: words with the most errors")
    print(wrong["token"].value_counts().head(12).to_string(), "\n")

print("== QCRI BERT: filler words (gold UH) it mis-tagged")
print(g[uh & (g["qcri_bert"] != "UH")]["token"].value_counts().head(8).to_string(), "\n")

print("== Gold tag of the word 'to', by interview and use (next gold word VB = infinitive)")
rows = []
for n, d in dfs.items():
    d = d.reset_index(drop=True)
    for i in d.index[(d["token"].astype(str).str.lower() == "to") & d["golden"].notna()]:
        nxt = d.loc[i + 1, "golden"] if i + 1 in d.index and d.loc[i + 1, "turn"] == d.loc[i, "turn"] else None
        use = "infinitive" if nxt == "VB" else ("no next gold word" if not isinstance(nxt, str) else "prepositional/other")
        rows.append((n, use, d.loc[i, "golden"]))
print(pd.crosstab([pd.Series([r[0] for r in rows], name="file"), pd.Series([r[1] for r in rows], name="use")],
                  pd.Series([r[2] for r in rows], name="gold")), "\n")

print("== Example: first 12 words of CB01 turn 1")
print(dfs["CB01"].head(12)[["token", "golden"] + EXAMPLE_COLS].to_string(index=False), "\n")

HO_FILES = {n: os.path.join(HERE, f.replace("_with_twostage_uncased_preds.csv", "_with_apls_holdout_preds.csv"))
            for n, f in FILES.items()}
if all(os.path.exists(f) for f in HO_FILES.values()):
    H = pd.concat([pd.read_csv(f).assign(file=n) for n, f in HO_FILES.items()])
    H = H[H["golden"].notna()]
    H["speaker_group"] = H["file"] + " " + (H["speaker"] == H["file"]).map({True: "interviewee", False: "interviewer"})
    HO_MODELS = {"BERT + linear": "bert_linear_ho", "RoBERTa + linear": "roberta_linear_ho",
                 "BERT top-4 fine-tune": "bert_top4_ft_ho", "BERT full fine-tune": "bert_full_ft_ho",
                 "BERT-cased two-stage": "bert_twostage_ho", "BERT-uncased two-stage": "bert_uncased_twostage_ho",
                 "Stanford left3words": "pos_tags_left3words", "Stanford bidirectional": "pos_tags_bidirectional",
                 "Flair": "flair_pos_tags", "QCRI BERT": "qcri_bert",
                 "BERT-cased EWT only": "bert_ewt_only", "BERT-uncased EWT only": "bert_uncased_ewt_only"}
    ho, pool = H[H["is_holdout"]], H[~H["is_holdout"]]
    hsub = {"pooled": ho["file"] != "", "CB01": ho["file"] == "CB01", "HD20": ho["file"] == "HD20",
            **{s: ho["speaker_group"] == s for s in sorted(ho["speaker_group"].unique())}}
    print("== APLS holdout (bert_apls_holdout_eval.ipynb): 10% of each speaker's gold words, never trained on")
    print("Retrained models: 6-fold CV on the other 90%; holdout words tagged by the 6 fold models averaged.")
    print("words:", {s: int(m.sum()) for s, m in hsub.items()})
    print(pd.DataFrame({"CV on 90%": [acc(pool, c) for c in HO_MODELS.values()],
                        **{s: [acc(ho, c, m) for c in HO_MODELS.values()] for s, m in hsub.items()}},
                       index=list(HO_MODELS)).round(2), "\n")
    print("== APLS holdout: BERT-uncased two-stage vs each model (exact McNemar test)")
    main_ok = ho["bert_uncased_twostage_ho"] == ho["golden"]
    rows = []
    for name, col in HO_MODELS.items():
        if col == "bert_uncased_twostage_ho":
            continue
        x, y, p = mcnemar(main_ok, ho[col] == ho["golden"])
        rows.append({"model": name, "only two-stage right": x, "only model right": y, "p": round(p, 4)})
    print(pd.DataFrame(rows).to_string(index=False), "\n")
    print("== APLS holdout: bert_uncased_twostage_ho confusions (gold -> predicted)")
    wrong = ho[ho["bert_uncased_twostage_ho"] != ho["golden"]]
    print(wrong.groupby(["golden", "bert_uncased_twostage_ho"]).size().nlargest(10).to_string(), "\n")
else:
    print("(APLS holdout section skipped: copy *_with_apls_holdout_preds.csv from Drive into POS-tagging/ to include it)")
