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
- **Holdout test on spoken GUM (about 70k words, never used for training or tuning):**
  - All BERT variants beat Flair by 1.7–2.6 points, a significant difference.
  - The APLS stage helps significantly on conversational speech: on GUM's conversation genre, uncased two-stage BERT scores 95.41, against 94.60 for uncased EWT-only (McNemar p < 0.0001) and 92.93 for Flair.
  - Pooled over all spoken genres, the APLS stage hurts slightly (uncased: 95.51 vs 95.63, p = 0.037), mainly on genres full of names.
- **Gold annotation problem found:** the word "to" is tagged inconsistently between the two interviews (Section 5.3). This affects every model, and has been sent to the annotators.

## 1. Data
The data is the same as in `REPORT.md`: 4,388 gold-tagged words from two APLS interviews.

| Interview | Speaker | Gold words | Interviewee words | Interviewer words |
|---|---|---|---|---|
| CB01 | white speaker | 3,375 | 2,184 | 1,191 |
| HD20 | Black speaker | 1,013 | 460 | 553 |

Two external corpora were used:

| Corpus | Used for | Size after preprocessing |
|---|---|---|
| UD English EWT r2.14, web text | Stage-1 training | train 12,481 sentences (204,578 tokens → 180,067 without punctuation); dev 1,979 sentences |
| UD English GUM r2.14, spoken genres only | Holdout test only | 5,653 sentences, 69,565 words |

- Both corpora use Penn Treebank tags in their XPOS column, and split contractions the way APLS does (`do n't`, `gon na`).
- The APLS transcripts are all lowercase and have no punctuation. So both corpora were lowercased, curly apostrophes were straightened, and punctuation tokens were dropped.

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
- **GUM holdout (`bert_gum_holdout_eval.ipynb`):**
  - One final stage-2 model per casing was trained on all APLS gold, with early stopping on 10% of APLS turns.
  - It was scored on GUM once, with no tuning on GUM.
  - Flair was given the same pre-split, lowercased words.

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

## 6. Holdout Test: UD English GUM, spoken genres
GUM was never used for training, tuning or model selection. Accuracy (%):

| Genre | Words | Flair | Cased EWT only | Cased two-stage | Uncased EWT only | Uncased two-stage |
|---|---|---|---|---|---|---|
| **conversation** | 13,068 | 92.93 | 94.31 | 94.90 | 94.60 | **95.41** |
| interview | 15,933 | 92.39 | 95.97 | 94.41 | **96.34** | 95.68 |
| vlog | 14,740 | 93.53 | 94.75 | 95.12 | 94.93 | **95.33** |
| speech | 14,816 | 92.74 | 95.88 | 94.45 | **96.43** | 95.57 |
| court | 6,109 | 94.04 | 95.24 | 94.65 | **95.86** | 95.48 |
| podcast | 4,899 | 93.37 | 95.10 | 95.04 | 95.47 | **95.69** |
| **All spoken** | 69,565 | 93.02 | 95.25 | 94.73 | **95.63** | 95.51 |
| All spoken, excluding "to" | 67,876 | 92.89 | 95.16 | 94.73 | 95.54 | 95.54 |

The final stage-2 models stopped at epoch 4 (cased, APLS dev 96.53) and epoch 1 (uncased, APLS dev 96.24).

**Compared with Flair (exact McNemar), every BERT model is significantly better** (p < 0.0001):

| Model | Conversation: only BERT right | Conversation: only Flair right | All spoken: only BERT right | All spoken: only Flair right |
|---|---|---|---|---|
| Cased, EWT only | 469 | 289 | 2,676 | 1,124 |
| Cased, two-stage | 449 | 191 | 2,052 | 866 |
| Uncased, EWT only | 471 | 253 | 2,883 | 1,069 |
| Uncased, two-stage | 498 | 174 | 2,579 | 846 |

**Two-stage vs EWT only (exact McNemar): does the APLS stage help?**

| Model | Scope | Only two-stage right | Only EWT-only right | p | Effect |
|---|---|---|---|---|---|
| Cased | conversation | 250 | 172 | 0.0002 | helps |
| Cased | all spoken | 777 | 1,143 | < 0.0001 | hurts |
| Uncased | conversation | 216 | 110 | < 0.0001 | helps |
| Uncased | all spoken | 692 | 773 | 0.037 | hurts slightly |

**Interpretation**
- **The EWT stage holds up on unseen data.** Even without any APLS training, BERT beats Flair on every spoken genre.
- **The APLS stage helps on speech most like the interviews.** It adds +0.6 (cased) and +0.8 (uncased) on conversation, and gives small gains on vlog and podcast. The conversation gain is significant (see the table below).
- **The APLS stage hurts on interview, speech and court, by up to 1.5 points.** The main cause is proper nouns:
  - NNP → NN errors rise from 673 to 1,219 (cased) and from 549 to 782 (uncased).
  - APLS gold has only 74 lowercase NNP words, so stage 2 pushes unfamiliar lowercase words towards NN. GUM's interviews and speeches are full of names.
  - The "to" convention adds about 90–100 IN → TO errors (about 0.1 points), because GUM follows the IN convention.
- **Flair's low GUM score is mostly proper nouns.** Of its 4,854 errors, about 2,260 are NNP/NNPS tagged as NN, JJ or NNS. On lowercased text Flair loses its main cue for names. APLS has few names, so this weakness barely showed there.

**Caveats**
- GUM and EWT are both Universal Dependencies treebanks with closely aligned conventions (for example prepositional "to" = IN). That favours the EWT-trained models.
- Flair was trained on OntoNotes conventions and on cased text, so part of its 2-point deficit on GUM comes from conventions and casing, not tagging ability.
- GUM is broad spoken English, not Pittsburgh sociolinguistic interviews. The conversation genre is the closest proxy.

## 7. Conclusions
1. **Two-stage BERT is the best method tried, and ties Flair on APLS.** The uncased version has the fewest errors: 161, against Flair's 178.
2. **The public treebank stage matters most.** It fixes the data shortage (cross-interview 60 → 96) and proper nouns.
3. **The APLS stage then teaches fillers and the corpus's conventions.** That helps on conversational speech, but makes the model more APLS-specific.
4. **Recommended model:** `bert-base-uncased`, two-stage. Report the GUM conversation number (95.41) as the external holdout result.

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
  - `bert_gum_holdout_eval.ipynb`: GUM holdout
- **Sections 3–5:** `python POS-tagging/error_analysis.py`. It reads `*_with_twostage_uncased_preds.csv`.
- **Section 6:** outputs of `bert_gum_holdout_eval.ipynb`. They are also printed by `error_analysis.py`, which reads `POS-tagging/gum_spoken_holdout_preds.csv`; the Flair-vs-BERT McNemar table is from the notebook.
