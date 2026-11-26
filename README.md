# SQL-GRPO

> Training small open LLMs with reinforcement learning (GRPO) to write correct SQL, and to fix their own mistakes from database feedback.

**🚀 [Try the live demo](https://huggingface.co/spaces/bimal2004/sql-grpo-demo)**: ask a database a question and compare the untrained and GRPO-trained models side by side.

**Status:** single-turn training and evaluation complete; self-correction baseline measured; multi-turn (self-correction) GRPO training in progress. This project is the basis of my senior honors thesis on agentic AI at St. Joseph's University New York.

## Research question

> **Can a small language model learn, through reinforcement learning on execution feedback, to act as a self-correcting database agent?**

Phase 1 (done) trains models to write correct SQL in one attempt. Phase 2 (in progress) trains them to read a database error and fix their own query.

## Headline results

- **Qwen2.5-1.5B: 40.72% → 57.74%** execution accuracy on Spider dev (+17 points), closing **about half the gap** to gpt-4.1-mini (74.37%).
- **Qwen2.5-0.5B: 18.18% → 41.68%** (2.3×): the trained 0.5B model **beats the untrained 1.5B model**, which is 3× its size.
- **Self-correction is the open problem:** letting the trained 1.5B model read the error and retry adds only **+1.9 points** (to 59.67%). It turns just **~11% of its erroring answers** into correct ones.
- Every model trained in a few hours on a **free Kaggle T4 GPU**, with no human-labeled feedback: the database itself is the judge.

## How it works

1. **Prompt** = database schema + natural-language question
2. **Model** generates a group of 8 candidate SQL queries per question
3. **Reward** runs each query on SQLite and scores it:

| Component | Score | Rule |
| --- | --- | --- |
| Execution match | +1.0 | Returns the same rows as the gold SQL |
| Valid SQL | +0.2 | Runs without error |
| Format | +0.1 | Answer inside `<sql>...</sql>` tags |
| Length penalty | −0.1 | Output longer than 1,500 characters |

4. **GRPO** compares each answer to its group's average and pushes the model toward the better ones. There is no separate critic model, so it fits on a free 16GB GPU.

**Safety:** every query runs on a read-only connection, only `SELECT`/`WITH` statements are allowed, and queries are killed after 2 seconds, so a bad model output can never modify data or hang training.

## Phase 1 results: single-attempt SQL

| System | Accuracy (%) | Valid SQL (%) | Format (%) | Cost / 1k queries ($) |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct (untrained) | 18.18 | 35.40 | 66.73 | 0.00* |
| **Qwen2.5-0.5B + GRPO** | **41.68** | **73.21** | **99.81** | 0.00* |
| Qwen2.5-1.5B-Instruct (untrained) | 40.72 | 58.41 | 76.89 | 0.00* |
| **Qwen2.5-1.5B + GRPO** | **57.74** | **82.40** | **100.00** | 0.00* |
| gpt-4.1-mini (prompted) | 74.37 | 98.74 | 100.00 | 0.21 |

*Spider dev set, 1,034 questions on databases **not seen during training**. Execution accuracy = the predicted SQL returns the same rows as the gold SQL (order enforced only when the gold query uses `ORDER BY`).*
\* *Run on a free Kaggle T4; no per-query API cost.*

### Accuracy by question type (1.5B)

| Gold SQL contains... | n | Untrained | GRPO | Gain |
| --- | --- | --- | --- | --- |
| Aggregation | 549 | 41.3% | 59.6% | +18.3 |
| GROUP BY | 277 | 33.2% | 48.7% | +15.5 |
| Nested query | 159 | 27.7% | 39.6% | +11.9 |
| JOIN | 408 | 31.9% | 41.9% | +10.0 |

GRPO improved every question type, not just formatting. JOINs and nested queries remain the hardest (~40%).

### Training curves

| 0.5B | 1.5B |
| --- | --- |
| ![0.5B curves](results/training_curves_grpo-0.5b.png) | ![1.5B curves](results/training_curves_grpo-1.5b.png) |

### Findings

1. **Two learning phases.** The format reward saturates first (~step 80 for 0.5B, ~step 45 for 1.5B); the execution reward keeps climbing until ~step 150 as the model learns to write SQL that returns the right rows.
2. **Both model sizes plateau around step 150.** Since the plateau appears at the same point for both sizes, the limit is likely the training setup (2 questions per step, a fixed reward, the same data) rather than training length.
3. **Bigger models gain differently.** For 0.5B, correctness *among well-formatted answers* rose from ~27% to ~42%: real new SQL skill. For 1.5B it rose from ~53% to ~58%, with more of the gain coming from reliably following the output format.
4. **Shorter, cleaner answers.** Answer length fell (0.5B: ~65 → ~30 tokens; 1.5B: ~48 → ~37) as models stopped adding explanations. This was not forced by the length penalty, which only applies above 1,500 characters.
5. **Borderline answers are sensitive to numerics.** A few answers flip under slightly different conditions (precision, batching, merged vs. unmerged LoRA). The 1,034-question evaluation, not any single example, is the reliable measure.

### Failure analysis (1.5B + GRPO)

Of 437 remaining failures (categories are keyword-based heuristics, so approximate):

| Failure category | Count | % of failures |
| --- | --- | --- |
| Error: wrong column name | 150 | 34.3% |
| Valid SQL, same structure, wrong details (values/conditions) | 106 | 24.3% |
| Missing or unnecessary JOIN | 91 | 20.8% |
| Missing or unnecessary nested query | 32 | 7.3% |
| Other | 58 | 13.3% |

**The #1 remaining problem is schema linking:** the model references columns that don't exist. SQLite reports these errors explicitly (`no such column: ...`), which motivates Phase 2.

## Phase 2: self-correction

### Baseline: retry on error, no extra training

Each model answers once. If its query errors (or has no `<sql>` block), it sees the database's error message and tries again, up to 3 attempts. The model never sees the correct answer, only the feedback a real agent would get (`src/agent_eval.py`).

![Self-correction results](results/self_correction_grpo-1.5b.png)

| Model | Attempt 1 | Attempt 2 | Attempt 3 | Gain | Erroring after attempt 1 | Fixed by retrying |
| --- | --- | --- | --- | --- | --- | --- |
| Untrained 1.5B | 40.72% | 46.32% | 46.91% | +6.19 | 430 | 64 (~15%) |
| **GRPO-trained 1.5B** | **57.74%** | **59.19%** | **59.67%** | **+1.93** | **182** | **20 (~11%)** |

What this shows:

1. **GRPO beats retrying.** The trained model with *no* retries (57.7%) is far ahead of the untrained model even with 3 attempts (46.9%).
2. **The trained model rarely fixes itself.** Only ~20 of its 182 erroring answers become correct after reading the error.
3. **The untrained model's larger gain is mostly easy fixes,** such as adding missing `<sql>` tags after a reminder.
4. **Almost all of the benefit comes on the second attempt;** the third adds about half a point.

### Multi-turn GRPO (in progress)

The model has only ever been trained on first attempts, so it has never practiced fixing a mistake. Phase 2 trains that skill directly:

1. **Merge** the trained 1.5B adapter into the base model (`scripts/merge_adapter.py`), so training starts from the 57.7% model.
2. **Collect real mistakes:** sample answers to 3,000 *training* questions and keep those that fail. This produced **990 correction prompts** (question → failed query → error message) (`src/make_correction_data.py`).
3. **Train with GRPO on the fix step,** mixed 70/30 with normal first-attempt questions so first-attempt skill isn't forgotten. The reward is unchanged: the corrected query must return the right rows (`src/train_mt.py`, `configs/1.5b-mt.yaml`).
4. **Re-run the 3-attempt evaluation** and compare the fix rate against the ~11% baseline.

**Planned control:** the same number of extra training steps on first-attempt questions only, to show any gain comes from correction practice and not just from more training.

**Known limitation:** the correction prompts come from the model *before* this training (off-policy data). Fully on-policy multi-turn RL, generating every attempt live during training, is left as future work.

## Demo

The [Gradio demo](https://huggingface.co/spaces/bimal2004/sql-grpo-demo) runs on Hugging Face ZeroGPU. It loads the 1.5B model once and toggles the LoRA adapter off and on, so a single model shows both the untrained and trained answers. Each answer is executed against the real Spider database, and the returned rows (or the error) are shown.

## Use the trained models

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
model = PeftModel.from_pretrained(base, "bimal2004/sql-grpo-1.5b")
tokenizer = AutoTokenizer.from_pretrained("bimal2004/sql-grpo-1.5b")
```

Models: [bimal2004/sql-grpo-1.5b](https://huggingface.co/bimal2004/sql-grpo-1.5b) · [bimal2004/sql-grpo-0.5b](https://huggingface.co/bimal2004/sql-grpo-0.5b) (LoRA adapters)

Prompt format: a system message asking for one SQLite query inside `<sql></sql>` tags, then the database schema and question (see `src/data.py`).

## Stack

- **Training:** Unsloth + Hugging Face TRL (`GRPOTrainer`), LoRA (rank 32), Kaggle T4 GPU
- **Data:** Spider (7,000 train / 1,034 dev questions across 200 SQLite databases; 6,289 train examples after filtering very long schemas)
- **Reward / eval:** Python + SQLite (runs locally, no GPU)
- **Baselines:** untrained Qwen2.5-0.5B/1.5B-Instruct and OpenAI `gpt-4.1-mini`, all with the same prompt
- **Demo:** Gradio on Hugging Face Spaces (ZeroGPU)

## Repo structure

```
sql-grpo/
├── app.py                       # Gradio demo (Hugging Face Space)
├── requirements-space.txt       # dependencies for the Space
├── configs/                     # training configs (0.5b, 1.5b, 1.5b-mt)
├── scripts/
│   ├── download_spider.py       # download + checksum-verify Spider databases
│   ├── plot_training.py         # training curves from trainer_state.json
│   ├── analyze_failures.py      # failure categories + accuracy by question type
│   ├── merge_adapter.py         # merge a LoRA adapter into its base model
│   ├── linkedin_curves.py       # single-chart training summary
│   └── deploy_space.py          # upload the demo to a Hugging Face Space
├── src/
│   ├── data.py                  # load Spider, build prompts from real schemas
│   ├── sql_exec.py              # safe, read-only SQL execution with timeout
│   ├── reward.py                # reward functions for GRPO
│   ├── train.py                 # single-turn GRPO training
│   ├── generate_hf.py           # predictions with any HF model (+ LoRA adapter)
│   ├── eval.py                  # score predictions on the dev set
│   ├── baselines.py             # prompted OpenAI baseline
│   ├── agent_eval.py            # self-correction eval: retry on database errors
│   ├── make_correction_data.py  # collect the model's own mistakes as training prompts
│   └── train_mt.py              # multi-turn (self-correction) GRPO training
├── tests/                       # reward + result-comparison tests (16)
└── results/                     # predictions, metrics, failures, curves, analysis
```

## Progress

- [x] Data loading, safe SQL executor, reward functions (16 tests passing)
- [x] Evaluation pipeline with oracle sanity check
- [x] Baselines: gpt-4.1-mini, untrained Qwen 0.5B and 1.5B
- [x] GRPO on 0.5B: 18.18% → 41.68%
- [x] GRPO on 1.5B: 40.72% → 57.74%
- [x] Training curves and failure analysis
- [x] Live Gradio demo on Hugging Face Spaces
- [x] Self-correction baseline: retrying adds +1.9 (trained) and +6.2 (untrained)
- [x] Multi-turn training pipeline; 990 correction prompts collected
- [ ] Multi-turn GRPO training run *(in progress)*
- [ ] Control run and reward ablations (partial credit, group size)
- [ ] Thesis write-up

## Dev log

- **2026-11-17**: Built the multi-turn self-correction pipeline (merge, mistake collection, `train_mt.py`) and collected 990 correction prompts from the trained 1.5B model. The first full training run crashed silently and is being debugged.
- **2026-11-17**: Self-correction baseline: with up to 3 attempts, the trained 1.5B reaches 59.67% (+1.93) and fixes only ~11% of its erroring answers; the untrained 1.5B gains +6.19, mostly from easy format fixes.
- **2026-10-22**: Launched the Gradio demo on Hugging Face ZeroGPU.
- **2026-10-21**: GRPO on 1.5B (400 steps, free T4): 40.72% → 57.74%. Failure analysis: schema linking (wrong column names) is the top remaining error.
- **2026-10-21**: GRPO on 0.5B: 18.18% → 41.68%. Added training-curve plotting.
- **2026-10-21**: Baselines: untrained Qwen 0.5B 18.18%, 1.5B 40.72%; gpt-4.1-mini 74.37% for $0.21 per 1k queries.
- **2026-10-20**: Planned the project, built the data/reward/eval pipeline, ran the Unsloth GRPO demo.

## Reproduce

```bash
git clone https://github.com/bimal1023/sql-grpo.git
cd sql-grpo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_spider.py
pytest
```

Single-turn training and evaluation (GPU, e.g. Kaggle T4):

```bash
pip install -r requirements-train.txt
python -m src.train --config configs/1.5b.yaml
python -m src.generate_hf --model Qwen/Qwen2.5-1.5B-Instruct --adapter outputs/grpo-1.5b/final_lora --name grpo-1.5b
python -m src.eval results/preds_grpo-1.5b.jsonl
python scripts/plot_training.py --run outputs/grpo-1.5b --name grpo-1.5b
python scripts/analyze_failures.py grpo-1.5b
```

Self-correction evaluation and multi-turn training (GPU):

```bash
python -m src.agent_eval --model Qwen/Qwen2.5-1.5B-Instruct --adapter bimal2004/sql-grpo-1.5b --name grpo-1.5b
python scripts/merge_adapter.py Qwen/Qwen2.5-1.5B-Instruct bimal2004/sql-grpo-1.5b merged-1.5b
python -m src.make_correction_data --model merged-1.5b --limit 3000
python -m src.train_mt --config configs/1.5b-mt.yaml
```

Deploy the demo (after `huggingface_hub` login):

```bash
python scripts/deploy_space.py <your-username>/sql-grpo-demo
```

---
Built by [Bimal Kumal](https://bimalkumal7.com.np) · [GitHub](https://github.com/bimal1023) · [Hugging Face](https://huggingface.co/bimal2004)
