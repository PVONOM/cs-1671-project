# Report: Fine-tuned and Two-Stage BERT POS Taggers for Pittsburgh Interview Speech

This report follows `REPORT.md`. That report found that a frozen BERT encoder with a linear layer only matched the Stanford tagger APLS uses (91.27 vs 91.75 pooled). Flair remained clearly best (95.94). This report tests whether **training BERT itself** closes that gap.

## Summary
- **Fine-tuning on the gold data alone is not enough.**
  - A full fine-tune of BERT reaches 92.98 pooled, better than the frozen probe but well below Flair.
  - It does not transfer across interviews: trained on HD20 and tested on CB01, it scores only 60.41.
- **Two-stage training matches Flair.** BERT is first fine-tuned on a public treebank (UD English EWT), then on the APLS gold data.
  - Cased BERT: 95.99 pooled; uncased BERT: 96.33; Flair: 95.94.
  - Neither difference from Flair is statistically significant (McNemar p = 0.95 and 0.27).
- **Two-stage training also solves the cross-interview problem.** Trained on HD20 and tested on CB01, it scores 96.06 (cased) and 96.50 (uncased).
- **Most of the gain comes from the public treebank.** BERT trained only on EWT, without any APLS gold, already reaches 95.26 (cased) and 95.56 (uncased) pooled.
- **APLS holdout test (443 gold words, 10% of each speaker's, never used for training or tuning):**
  - With every model retrained on the other 90%, two-stage BERT is the most accurate: 95.49 for both cased and uncased, against 94.36 for Flair.
  - It is significantly better than every model trained on APLS gold alone, and than Stanford and QCRI.
  - It is not significantly better than Flair (p = 0.40) or than the EWT-only models. That is the same conclusion as cross-validation, now on data that no design choice ever saw.
- **Gold annotation problem found:** the word "to" is tagged inconsistently between the two interviews (Section 5.3). This affects every model, and has been sent to the annotators.

## 1. Data
The data is the same as in `REPORT.md`: 4,388 gold-tagged words from two APLS interviews.

| Interview | Speaker | Gold words | Interviewee words | Interviewer words |
|---|---|---|---|---|
| CB01 | white speaker | 3,375 | 2,184 | 1,191 |
| HD20 | Black speaker | 1,013 | 460 | 553 |

One external corpus was used:

| Corpus | Used for | Size after preprocessing |
|---|---|---|
| UD English EWT r2.14, web text | Stage-1 training | train 12,481 sentences (204,578 tokens → 180,067 without punctuation); dev 1,979 sentences |

- EWT uses Penn Treebank tags in its XPOS column, and splits contractions the way APLS does (`do n't`, `gon na`).
- The APLS transcripts are all lowercase and have no punctuation. So EWT was lowercased and its punctuation tokens were dropped.

## 2. Method

### 2.1 Gold-only fine-tuning (`POS-tagging/bert_finetune_pos_eval.ipynb`)
The model is `bert-base-cased` with a token-classification head. Each word piece is labelled on its first subword. Two variants were trained:

| Variant | What is trained | Learning rate |
|---|---|---|
| top-4 | layers 8–11 + head (embeddings and layers 0–7 frozen) | 5e-5 |
| full | all parameters | 3e-5 |

Training settings, the same for every fine-tuned model in this report:
- AdamW with weight decay 0.01
- 10% linear warmup, then linear decay
- batch size 16, bf16 autocast
- at most 10 epochs
- early stopping with patience 2, on a dev set of 10% of the training turns. The test fold is never used to select a model.

### 2.2 Two-stage training (`bert_twostage_pos_eval.ipynb`, `bert_twostage_uncased_pos_eval.ipynb`)
1. **Stage 1:** full fine-tune on EWT train. Learning rate 3e-5, batch 32, at most 3 epochs, early stopping on EWT dev.
   - EWT dev accuracy: 95.70 (cased) and 96.39 (uncased).
   - The models are saved as `bert_ewt_stage1` and `bert_uncased_ewt_stage1`.
2. **Stage 2:** start from the stage-1 model and fully fine-tune on the APLS gold data. Learning rate 2e-5; other settings as in 2.1.

The label set is the union of the EWT and gold tags (40 tags). This was run for both `bert-base-cased` and `bert-base-uncased`.

### 2.3 Evaluation
- **5-fold cross-validation grouped by turn.** The folds are identical to those in `REPORT.md`, seed 0.
  - Each fold uses about 72% of turns for training, about 8% for dev and 20% for test.
  - Predictions from the 5 folds are pooled, so every gold word is tagged once, by a model that never saw its turn.
- **Cross-interview check:** train on one interview and test on the other.
- **Scoring:** exact match per word, the same rule as `get_accuracy_scores.py`.
- **Significance:** exact McNemar test on the words where the two models disagree.
- **APLS holdout (`bert_apls_holdout_eval.ipynb`):** a separate run with 10% of the gold held out, described in Section 6.

## 3. Results on APLS gold

### 3.1 Accuracy (%), 5-fold CV for the trained models
| Tagger | CB01 | HD20 | Pooled | Errors |
|---|---|---|---|---|
| Stanford bidirectional (APLS) | 91.88 | 91.31 | 91.75 | 362 |
| Flair (no APLS training) | 96.30 | 94.77 | 95.94 | 178 |
| BERT + linear (frozen, `REPORT.md`) | 91.73 | 89.73 | 91.27 | 383 |
| BERT top-4 fine-tune | 90.01 | 88.06 | 89.56 | 458 |
| BERT full fine-tune | 93.66 | 90.72 | 92.98 | 308 |
| BERT-cased, EWT only (no APLS training) | 95.91 | 93.09 | 95.26 | 208 |
| **BERT-cased, two-stage** | 96.41 | 94.57 | 95.99 | 176 |
| BERT-uncased, EWT only (no APLS training) | 96.12 | 93.68 | 95.56 | 195 |
| **BERT-uncased, two-stage** | **96.65** | **95.26** | **96.33** | **161** |

### 3.2 Compared with Flair (pooled, exact McNemar)
| Model | Only model right | Only Flair right | p |
|---|---|---|---|
| BERT full fine-tune | 86 | 216 | < 0.0001 |
| BERT-cased, EWT only | 120 | 150 | 0.077 |
| BERT-cased, two-stage | 106 | 104 | 0.95 |
| BERT-uncased, EWT only | 116 | 133 | 0.31 |
| BERT-uncased, two-stage | 113 | 96 | 0.27 |

Both two-stage models are statistically tied with Flair. Uncased two-stage has the fewest errors, but the margin is not significant.

### 3.3 Cross-interview check
| Model | CB01 → HD20 | HD20 → CB01 |
|---|---|---|
| BERT + linear (frozen) | 87.86 | 84.80 |
| BERT top-4 fine-tune | 85.69 | 62.67 |
| BERT full fine-tune | 88.65 | 60.41 |
| BERT-cased, two-stage | 94.37 | 96.06 |
| BERT-uncased, two-stage | 94.37 | 96.50 |

- With only HD20's 1,013 gold words, gold-only fine-tuning collapses.
- Two-stage models stay above 94 in both directions. This is the clearest evidence that the EWT stage supplies the general tagging knowledge that the small gold set cannot.

### 3.4 Cased vs uncased
- Uncased is slightly better at every stage: EWT dev +0.7; APLS pooled +0.3 for EWT only and +0.3 for two-stage.
- Neither APLS difference is significant on its own (p = 0.26 and 0.16), but they all point the same way. This fits the lowercase transcripts.

## 4. White vs Black speaker
Accuracy (%) on each speaker's own words (interviewee only), and on whole interviews:

| Tagger | CB01 interview | HD20 interview | CB01 interviewee | HD20 interviewee | Interviewee gap |
|---|---|---|---|---|---|
| Flair | 96.30 | 94.77 | 96.06 | 96.09 | −0.02 |
| BERT full fine-tune | 93.66 | 90.72 | 93.13 | 90.22 | 2.91 |
| BERT-cased, EWT only | 95.91 | 93.09 | 96.02 | 92.83 | 3.19 |
| BERT-cased, two-stage | 96.41 | 94.57 | 96.52 | 95.00 | 1.52 |
| BERT-uncased, EWT only | 96.12 | 93.68 | 96.11 | 93.48 | 2.63 |
| BERT-uncased, two-stage | 96.65 | 95.26 | 96.79 | 94.57 | 2.23 |

- **Every model scores lower on the HD20 interview as a whole.**
- **Flair's gap comes from the HD20 interviewer, not the Black interviewee.** Flair tags the two interviewees equally well; on the HD20 interviewer it scores 93.67.
- **The BERT models show a 1.5–3.2 point gap between interviewees.** Training on APLS gold narrows it (cased: 3.19 → 1.52).
- **With only 460 Black-interviewee words, accuracy is uncertain by about ±2 points.** Only the largest gap (cased EWT-only, about 3.2) is likely more than noise.
- **This is one speaker per group,** with different interviewers and topics. These results describe these two interviews, not white vs Black speakers in general.

## 5. Error Analysis (`python POS-tagging/error_analysis.py`)

### 5.1 Fillers are solved by training on APLS
| Accuracy (%) | UH words | All other words |
|---|---|---|
| Flair | 99.3 | 95.4 |
| BERT-cased, EWT only | 93.1 | 95.6 |
| BERT-cased, two-stage | 98.4 | 95.6 |
| BERT-uncased, two-stage | 98.8 | 96.0 |

- EWT is written web text, so the stage-1 model is weaker on fillers.
- Stage 2 adds about 5 points on UH and almost nothing elsewhere. This is where the APLS gold data pays off.
- On non-filler words, the two-stage models are slightly better than Flair.

### 5.2 Proper nouns improve most from the public treebank
NNP F1 (74 gold NNP words):

| Model | NNP F1 |
|---|---|
| Stanford bidirectional | 13.0 |
| Flair | 47.4 |
| BERT full fine-tune | 65.6 |
| BERT-cased, EWT only | 76.7 |
| BERT-cased, two-stage | 79.2 |
| BERT-uncased, two-stage | 79.2 |

- Flair's most common error on APLS is NNP → NN (47 errors). It relies on capital letters, which the lowercase transcripts don't have.
- Training on lowercased EWT teaches BERT to find names without capitals. NN ↔ NNP errors drop to 11–15 each for the two-stage models.

### 5.3 The gold data tags "to" inconsistently
The most common two-stage error is gold `TO` → predicted `IN` (17 errors), and "to" is the most-missed word for every top model. The gold data itself is inconsistent:

| Interview | Use of "to" | Gold IN | Gold TO |
|---|---|---|---|
| CB01 | infinitive | 0 | 27 |
| CB01 | prepositional / other | 8 | 22 |
| CB01 | no following gold word | 0 | 3 |
| HD20 | infinitive | 0 | 2 |
| HD20 | prepositional / other | 13 | 1 |

- **Infinitive "to" is always TO.** Prepositional "to" is mostly TO in CB01, which follows the Penn Treebank guide (`TAGGUID2.pdf`). In HD20 it is mostly IN, the EWT/OntoNotes convention.
- **No single rule matches all the gold.** "Always TO" would still get 21 of 76 wrong; "IN for prepositions" would get about 26 wrong.
- **This caps every model.** Flair loses 22 words to it, and two-stage BERT about 17. That is more than the gap between those two models.
- **Status:** sent to the annotators to choose one convention. The gold data is unchanged here.

### 5.4 Remaining confusions
After "to", the two-stage models' errors are spread thinly:
- IN ↔ RB (`of`, `over`, `up`)
- NN ↔ NNP (local names such as `city`)
- WDT ↔ WP (`what`)
- the hedge "kind of"

There are also about 12 errors that no single-tag model can avoid. "wanna", "gonna" and "lotta" need two gold tags. Flair can't split these words, but the BERT pipeline does split "wanna" and "gonna".

## 6. APLS Holdout Test (`bert_apls_holdout_eval.ipynb`)
The cross-validation in Sections 3–5 used all the gold data, and design choices (two-stage, uncased) were made after seeing those results. This test sets aside gold data that no model or decision ever touched.

**Design**
- **Holdout:** whole turns adding up to 10% of each speaker's gold words (seed 0), 443 words in total. The list is saved in `apls_holdout_turns.csv`.

  | Speaker | Holdout words | Remaining 90% |
  |---|---|---|
  | CB01 interviewee (white) | 218 | 1,966 |
  | CB01 interviewer (white) | 120 | 1,071 |
  | HD20 interviewee (Black) | 46 | 414 |
  | HD20 interviewer (Black) | 59 | 494 |

- **Retraining:** every model trained on APLS was retrained with 6-fold CV on the remaining 90%, giving 70% train / 5% dev / 15% test. The recipes are unchanged from Section 2.
- **Holdout tags:** the 6 fold models' probabilities are averaged on each holdout word. Each fold model's own holdout accuracy is also reported.
- **Reference taggers:** Stanford, Flair, QCRI and the EWT-only models never trained on APLS, so their existing tags were scored on the same words.

**Accuracy (%)**

| Tagger | CV on the 90% | Holdout | Holdout CB01 (338 words) | Holdout HD20 (105 words) | Single fold models on holdout |
|---|---|---|---|---|---|
| Stanford bidirectional | 91.89 | 90.52 | 91.12 | 88.57 | — |
| Flair | 96.12 | 94.36 | 95.86 | 89.52 | — |
| QCRI BERT | 87.00 | 82.39 | 82.25 | 82.86 | — |
| BERT + linear (frozen) | 91.71 | 88.04 | 89.35 | 83.81 | 87.43 ± 0.80 |
| RoBERTa + linear (frozen) | 89.61 | 89.39 | 90.53 | 85.71 | 87.85 ± 0.62 |
| BERT top-4 fine-tune | 88.95 | 87.13 | 89.05 | 80.95 | 86.83 ± 1.01 |
| BERT full fine-tune | 92.93 | 91.87 | 93.20 | 87.62 | 91.46 ± 0.53 |
| BERT-cased, EWT only | 95.44 | 93.68 | 94.67 | 90.48 | — |
| **BERT-cased, two-stage** | 96.15 | **95.49** | 96.45 | 92.38 | 94.77 ± 0.46 |
| BERT-uncased, EWT only | 95.64 | 94.81 | 96.45 | 89.52 | — |
| **BERT-uncased, two-stage** | **96.60** | **95.49** | 96.45 | 92.38 | **95.26 ± 0.34** |

**Uncased two-stage vs each tagger on the holdout (exact McNemar)**

| Tagger | Only two-stage right | Only other right | p |
|---|---|---|---|
| Stanford bidirectional | 30 | 8 | 0.0005 |
| Flair | 14 | 9 | 0.40 |
| QCRI BERT | 66 | 8 | < 0.0001 |
| BERT + linear (frozen) | 41 | 8 | < 0.0001 |
| RoBERTa + linear (frozen) | 34 | 7 | < 0.0001 |
| BERT top-4 fine-tune | 42 | 5 | < 0.0001 |
| BERT full fine-tune | 20 | 4 | 0.0015 |
| BERT-cased, EWT only | 11 | 3 | 0.057 |
| BERT-cased, two-stage | 2 | 2 | 1.00 |
| BERT-uncased, EWT only | 6 | 3 | 0.51 |

**By speaker (holdout, %).** The HD20 counts are very small, so these are only indications.

| Tagger | CB01 interviewee (218) | HD20 interviewee (46) | CB01 interviewer (120) | HD20 interviewer (59) |
|---|---|---|---|---|
| Flair | 95.87 | 95.65 | 95.83 | 84.75 |
| BERT-uncased, EWT only | 96.79 | 93.48 | 95.83 | 86.44 |
| BERT-cased, two-stage | 96.79 | 95.65 | 95.83 | 89.83 |
| BERT-uncased, two-stage | 97.25 | 95.65 | 95.00 | 89.83 |

**Interpretation**
- **The ranking from cross-validation holds on unseen data.** Two-stage is best, followed by Flair and EWT-only, then gold-only fine-tuning and the frozen probes.
- **Two-stage is significantly better than every model trained on APLS gold alone.** It also beats Stanford and QCRI.
- **It is still statistically tied with Flair and with the EWT-only models.** The holdout has only 443 words, so a difference of about 1 point can't be confirmed.
- **The holdout is harder than average, not overfit.** Every tagger scores lower on it than in cross-validation, including Flair and the EWT-only models, which never saw APLS. Flair drops 1.8 points; uncased two-stage drops 1.1.
- **Averaging the fold models adds little.** Single uncased two-stage fold models score 95.26 ± 0.34, against 95.49 for the average, so the result does not depend on the ensemble.
- **Errors:** the uncased two-stage model makes 20 holdout errors, spread thinly. The most frequent are NNP → NN (3), "kind of" / "sort of" (3) and WP → WDT (2).

**Caveats**
- **Small sample:** 443 words, with only 46 and 59 for the two HD20 speakers. One error on the HD20 interviewee is worth 2.2 points.
- **Not perfectly independent:** the hyperparameters were chosen in earlier runs that saw all the gold data, though the holdout words themselves were never trained on.
- **Single seed.**

## 7. Conclusions
1. **Two-stage BERT is the best method tried, and ties Flair on APLS.**
   - Cross-validation: the uncased version has the fewest errors (161, against Flair's 178).
   - APLS holdout: two-stage 95.49 vs Flair 94.36 (p = 0.40).
2. **The public treebank stage matters most.** It fixes the data shortage (cross-interview 60 → 96) and proper nouns.
3. **The APLS stage then teaches fillers and the corpus's conventions.** This makes the model more APLS-specific.
4. **Recommended model:** `bert-base-uncased`, two-stage. Report the APLS holdout result (95.49) as the held-out estimate.

## 8. Limitations and next steps
- **Fix the "to" annotation convention**, then re-score every model.
- **Single seed.** Differences under about 1 point on APLS (4,388 words) are within noise.
- **Only two speakers.** The white vs Black comparison can't be generalized. A proper test would hand-tag new speakers, for example from APLS or CORAAL (the Corpus of Regional African American Language), without showing annotators model output.
- **The gold data was made by correcting machine tags** (`REPORT.md`). This may bias it towards the original taggers.

## Reproducing these results
- **Notebooks**, run on Colab GPUs, in `POS-tagging/`:
  - `bert_finetune_pos_eval.ipynb`: top-4 and full fine-tune
  - `bert_twostage_pos_eval.ipynb`: cased two-stage
  - `bert_twostage_uncased_pos_eval.ipynb`: uncased two-stage
  - `bert_apls_holdout_eval.ipynb`: APLS holdout
- **Sections 3–5:** `python POS-tagging/error_analysis.py`. It reads `*_with_twostage_uncased_preds.csv`.
- **Section 6:** outputs of `bert_apls_holdout_eval.ipynb`. They are also printed by `error_analysis.py` once the `*_with_apls_holdout_preds.csv` files are copied into `POS-tagging/`. The single-fold accuracies are printed only by the notebook.
