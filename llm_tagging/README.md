# LLM tagging (Phase 3)

Tags the APLS gold turns with a small prompted LLM on OpenRouter and scores the result the same way as the notebook. The default model is **Qwen3.5-9B** (`qwen/qwen3.5-9b`). A full run of all 454 turns costs a few cents. Spending is capped at **$1 in total** across all runs. No GPU is needed.

## Setup
```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
Create a key at openrouter.ai and set it in your own PowerShell window. Never paste it into a chat.
```
$env:OPENROUTER_API_KEY = "<your key>"         # this window only
setx OPENROUTER_API_KEY "<your key>"           # or permanently; open a new terminal afterwards
```
In OpenRouter's privacy settings, turn on "Zero Data Retention" and turn off providers that may train on inputs. Every request asks for both anyway. The account setting also excludes "Safety Retention" endpoints.

Run every command from the project folder with the venv's Python: `.venv\Scripts\python -m llm_tagging.run ...`.

## How it works
- **Data:** turns are sent without speaker names. Check that sending APLS transcripts to an outside API is allowed under the archive's terms before the first real run.
- **Input:** each gold turn (454 turns, 4,388 gold words), split into pieces with the same Treebank tokenizer as the notebook, so "i'm" is sent as "i" + "'m".
- **Output:** JSON with one `{piece, tag}` per piece, forced by a strict JSON schema. Each tag must be one of the 36 Penn Treebank word tags. The code checks that the number of tags matches the number of pieces. A turn that fails is recorded as failed and sent again on the next run.
- **Folds:** the same turn-level 5-fold split as the notebook. Few-shot examples always come from other folds than the turn being tagged.
- **Context:** the previous turn is included for context only (`--no-context` to drop it).

### Modes
| `--mode` | What the model sees |
|---|---|
| `zero` | Instructions only |
| `fixed` | Instructions plus `k` example turns per fold, chosen to cover as many tags as possible |
| `knn` | Instructions plus the `k` training turns most similar to this one (TF-IDF over pieces) |
| `correct` | Instructions plus Flair's and Stanford's tags for every piece; the model keeps or fixes them |

### Instruction layers (`--guide`)
- `ptb`: standard Penn Treebank conventions only.
- `apls` (default): adds the conventions of this annotation project, such as fillers as UH and prepositional "to" as IN. These were read off the gold tags, test turns included, so report `ptb` and `apls` side by side.

### Model and routing
| Flag | Default | Why |
|---|---|---|
| `--model` | `qwen/qwen3.5-9b` | Small open-weight model (Apache 2.0) |
| `--reasoning` | `none` | Reasoning off. Tagging needs little of it, and it adds cost and time. Try `low` to compare. |
| `--provider` | `deepinfra` | Each run uses one provider with no fallback, because providers can serve the same model differently |
| `--quantization` | `bf16` | Full precision only; some providers serve 4- or 8-bit versions |
| `--temperature` | `0` | As close to repeatable as the provider allows |

Every request also requires a provider that supports the strict JSON format, keeps no data and doesn't train on inputs. If no provider matches, the request fails instead of going somewhere else.

## Commands
```
python -m llm_tagging.run preview --mode knn --turn CB01-12    # print the prompt; no API call
python -m llm_tagging.run run --limit 20                       # pilot on 20 turns
python -m llm_tagging.run run                                  # all 454 turns
python -m llm_tagging.run run --mode knn --guide ptb
python -m llm_tagging.run score --confusions                   # score all runs, write *_with_llm_preds.csv
```
- Each run gets a name from its settings, such as `zero-apls-qwen3.5-9b-noreason`, and lives in `llm_tagging/runs/<name>/`. `--limit N` always selects the same N turns, so pilots of different modes are comparable.
- Commands can be repeated safely. Only turns without a successful result are sent again.
- `score` compares each run with the original taggers **on the same gold words**. It shows the provider used, token counts and the cost OpenRouter charged. It adds an `llm_<name>` column to `*_with_llm_preds.csv` and prints the total spent.

## Cost cap
`run` adds up the cost OpenRouter reports for every request so far, across all runs and including failed ones. It stops before the total reaches `--budget` (default **$1.00**). Requests already in flight can pass the cap slightly, by well under a cent with this model. Before a run starts, the command prints how much has been spent. Rate limits and server errors are retried up to 5 times. A rejected key or an out-of-credit (402) reply stops the run at once.

## Things to know
- **Accuracy ceiling:** the five gold words that no tagger can match (see REPORT.md) are joined by "shadyside", whose gold tag is the typo `MMP`. The model can only answer with real Penn Treebank tags, so its maximum accuracy is 99.91% on CB01 and 99.70% on HD20. Few-shot examples never include that turn (HD20-46).
- **Reproducibility:** even at temperature 0, providers aren't fully deterministic. Keep every run's `preds.jsonl`.
