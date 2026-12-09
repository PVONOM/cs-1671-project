# CS1671 Project: POS Tagging of APLS Interview Speech

This project compares part-of-speech taggers on hand-checked tags from two sociolinguistic interviews in the [Archive of Pittsburgh Language and Speech (APLS)](https://apls.pitt.edu).
- **Taggers compared:**
  - Stanford (two models), Flair, and a ready-made BERT POS tagger (QCRI)
  - frozen `bert-base-cased` / `roberta-base` with a trained linear layer
  - fine-tuned BERT: top-4 layers and full
  - two-stage BERT (cased and uncased): fine-tuned on UD English EWT, then on the APLS gold
- **Holdout test:** the spoken genres of UD English GUM, which no model was trained or tuned on.
- **Results, method and error analysis:**
  - **[REPORT_baseline.md](BERT_finetuning_methods/REPORT_baseline.md):** baselines and frozen linear probes
  - **[report_bert_finetune.md](BERT_finetuning_methods/report_bert_finetune.md):** fine-tuned and two-stage BERT, the speaker comparison, and the GUM holdout



## How to run
1. **Notebooks.** These need a GPU.
   1. Open each notebook in Google Colab and choose an A100 or L4 runtime. bf16 is slow on a T4.
   2. Put the two `*_with_golden_manual.csv` files in a Google Drive folder, and set `DATA_DIR` in each notebook to that folder.
   3. Run all cells. Each notebook writes its outputs to `DATA_DIR`.

   Run the notebooks in this order, because each one reads the files the one before it saved:

   | # | Notebook (`POS-tagging/`) | What it does | Reads | Writes |
   |---|---|---|---|---|
   | 1 | `bert_roberta_pos_eval.ipynb` | QCRI BERT, and frozen BERT/RoBERTa with a linear layer (5-fold CV) | `*_with_golden_manual.csv` | `*_with_transformer_preds.csv` |
   | 2 | `bert_finetune_pos_eval.ipynb` | BERT fine-tuned on APLS gold only: top-4 layers and full | `*_with_transformer_preds.csv` | `*_with_finetune_preds.csv` |
   | 3 | `bert_twostage_pos_eval.ipynb` | Two-stage `bert-base-cased`: EWT, then APLS gold | `*_with_finetune_preds.csv`, plus EWT downloaded from GitHub | `bert_ewt_stage1/` (model), `*_with_twostage_preds.csv` |
   | 4 | `bert_twostage_uncased_pos_eval.ipynb` | Same as 3, with `bert-base-uncased` | `*_with_twostage_preds.csv`, plus EWT | `bert_uncased_ewt_stage1/` (model), `*_with_twostage_uncased_preds.csv` |
   | 5 | `bert_gum_holdout_eval.ipynb` | Trains one final two-stage model per casing on all APLS gold, then scores it, the EWT-only models and Flair on spoken GUM | `*_with_golden_manual.csv`, both stage-1 models, plus GUM downloaded from GitHub | `bert_twostage_final/`, `bert_uncased_twostage_final/` (models), `gum_spoken_holdout_preds.csv` |

   - **Run times:** notebook 1 takes a few minutes. Notebooks 2–5 each fine-tune BERT several times, roughly 15–60 minutes on an L4.
   - **Saved models are reused:** if a saved model folder already exists in `DATA_DIR`, notebooks 3–5 load it instead of retraining. Delete the folder to retrain.
   - **Requirements:** PyTorch, `transformers`, pandas and nltk. Notebook 5 also needs `flair`. The first cell of each notebook installs whatever Colab doesn't already have. If Colab asks to restart after installing `flair`, restart and continue from the next cell.
2. **Error analysis.** This runs locally with no GPU and needs only pandas.
   ```
   python POS-tagging/error_analysis.py
   ```
   - It reads the two `*_with_twostage_uncased_preds.csv` files and prints the APLS tables in both reports. Those files contain every model's predictions.
   - If `gum_spoken_holdout_preds.csv` is in `POS-tagging/`, it also prints the GUM holdout tables.
   - Copy these CSVs from `DATA_DIR` into `POS-tagging/` first.

## Credits
- The original pipeline scripts and gold data are from the APLS project (summer 2024, Haiwei Hu); see `POS-tagging/README.md`.
- The original scripts need the Stanford POS Tagger and Flair to rerun, but their outputs are already stored in the gold CSVs.
- External corpora:
  - [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT), used for stage-1 training
  - [UD English GUM](https://github.com/UniversalDependencies/UD_English-GUM), used as the holdout
  - both release r2.14
