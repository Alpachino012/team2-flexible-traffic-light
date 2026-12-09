# Banking Complaint Intelligence & Triage

A hierarchical multi-task transformer reads a consumer complaint narrative, predicts
**product → issue → sub-issue**, estimates how reliable that prediction is, and either routes the
complaint automatically or escalates it to a human reviewer with a reason. The focus is _reliable
automation under uncertainty_: calibration, selective prediction (risk–coverage), temporal drift and
out-of-distribution detection, not just F1.

Data: CFPB Consumer Complaint Database, historical export (Dec 2011 – Apr 2018).
Design document: [Banking_Complaint_Triage_Capstone_Guide.md](Banking_Complaint_Triage_Capstone_Guide.md).
Track 2 (applied / domain research) of the DLE-AI-202 final project.

## One-command reproduction

On the Academy cluster, from the repository root in the JupyterLab terminal:

```bash
bash scripts/reproduce.sh
```

This installs the pinned environment (if needed), downloads the three encoders, and submits
[scripts/pipeline.sh](scripts/pipeline.sh): **one self-resubmitting Slurm job** that runs every stage
in order and skips whatever is already done:

| Stage      | What runs                                                                                                           | Module                                 |
| ---------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------- |
| data       | cleaning, de-duplication, chronological split, EDA figures                                                          | `src.data.prepare`, `src.analysis.eda` |
| e1         | TF-IDF + logistic regression, grid on validation                                                                    | `src.baselines.tfidf`                  |
| train      | E2 BERT / RoBERTa, E3 DeBERTa multi-task + issue-only, E4 hierarchical + consistency loss, E5 four more seeds of E4 | `src.models.train`                     |
| predict    | all models on validation, then (after all training) the test months; MC dropout, embeddings, older narratives       | `src.models.predict`                   |
| explain    | Integrated Gradients faithfulness check                                                                             | `src.analysis.explain`                 |
| al         | E9 active learning, random vs uncertainty sampling, 3 seeds                                                         | `src.analysis.active_learning`         |
| retraining | monthly retraining study on the test months                                                                         | `src.analysis.retraining`              |
| analysis   | E5–E8 + drift: every number, table and figure                                                                       | `src.reproduce` → `src.report.build`   |
| deploy     | dashboard bundle + CPU latency for the deployment note                                                              | `src.app.export`, `src.app.benchmark`  |

Progress: `squeue --me`, `tail -f slurm-triage-pipeline-<job>.out`, `python -m src.pipeline --list`.
The job checkpoints and resubmits itself before each 8-hour limit; re-running the command continues.
Rough estimate before any GPU run (to be replaced by the measured `train_minutes` in each
`runs/*/train_summary.json`): 15–25 slice hours of the team's 145.

Outputs: [runs/final/results.json](runs/final/results.json) (all metrics),
[runs/final/summary.md](runs/final/summary.md) (the tables in Markdown), `report/generated/` (LaTeX
tables and number macros), `report/figures/`, one directory per run under `runs/` and
`runs/leaderboard_val.csv`.

**From saved predictions only** (CPU, minutes, any machine with the prediction bundles):
`python -m src.reproduce`. **From the committed results only** (no data, no GPU): `python -m src.report.build`.

## Status

| Stage                                           | State                                                                                                   |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Data pipeline, EDA, E1 baseline (validation)    | done, results below                                                                                     |
| E2–E9 code, analysis, dashboard, paper, slides  | done; every stage tested end to end on CPU with tiny random encoders (`python -m src.pipeline --smoke`) |
| GPU runs (E2–E9) and the one-time test scoring  | **to run**: `bash scripts/reproduce.sh`                                                                 |
| Paper / slides text that depends on the results | marked red `TODO` / `[pending]` until the runs finish (`python -m src.report.check`)                    |

## Method in one paragraph

DeBERTa-v3-base, mean-pooled, with one head per level. The hierarchical model (E4) factorises
`p(product, issue, sub-issue | x) = p(product|x) p(issue|product,x) p(sub-issue|product,issue,x)`, each
conditional masked to the children seen in training, so every prediction is a valid path; it is compared
with independent heads (E3), a hierarchy-aware consistency loss, post-hoc constrained decoding, BERT /
RoBERTa (E2) and TF-IDF (E1). A deep ensemble of five seeds (E5) and MC dropout give predictive, aleatoric
and epistemic uncertainty; temperature scaling (E6) calibrates each distribution. The decision layer (E7)
routes a complaint automatically only if its calibrated confidence clears a threshold chosen on
validation (Clopper–Pearson upper bound on the error rate ≤ 3%; global, per-product and cost-aware
variants) **and** an OOD gate (E8; score chosen on the validation month) does not flag it. Extensions:
temporal drift by month and on older narratives, monthly retraining, active learning (E9), Integrated
Gradients explanations, and a reviewer dashboard.

**Protocol.** Train Apr–Nov 2017, validation Dec 2017 (best epoch, architecture choice, temperatures,
thresholds, OOD gate), test Jan–Apr 2018 scored once after all training. Every test-period read is
logged in `runs/test_access.log`; the deployed architecture and headline system are fixed in
[configs/pipeline.yaml](configs/pipeline.yaml) before test scoring.

## Getting the data

Place the CFPB export at
`data/raw/CCDB_Export_1_December_2011_through_April_2018.csv` (546 MB, 1,031,863 complaints).
The current database is at <https://www.consumerfinance.gov/data-research/consumer-complaints/>;
this project uses the historical export distributed with the course. Narratives are published by
the CFPB with personal information redacted (`XXXX`); the pipeline never attempts to reverse
redactions, and the dashboard masks residual PII before display.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # data pipeline, EDA, E1, analysis
# transformers (on the cluster torch must come from the CUDA 12.8 index; on a laptop use .../whl/cpu)
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-gpu.txt
pip install -r requirements-app.txt                     # dashboard (adds gradio)
```

The pins were resolved on Python 3.14; pandas 3 needs Python ≥ 3.11.

## Running stages by hand

```bash
python -m src.data.prepare                                # ~3 min, ~3 GB RAM
python -m src.baselines.tfidf                             # E1 grid on validation (~80 min, 6 cores)
python -m src.models.download                             # encoders into .hf_cache (needs internet)
sbatch scripts/smoke_gpu.sh                               # 10-min memory check on the debug slice
python -m src.models.download --smoke-models && sbatch scripts/smoke_pipeline.sh   # every stage on GPU, tiny models
sbatch scripts/train.sh configs/e3_deberta_mtl.yaml       # one training run
bash scripts/submit_e2_e4.sh                              # queue E2-E4 (uses 6 of 8 job slots)
sbatch scripts/train.sh configs/e4_deberta_hier.yaml --seed 2   # an E5 ensemble member
python -m src.models.predict --run e4_deberta_hier_s42 --sets val ood_val --embeddings --mc 10
python -m src.models.predict --run e4_deberta_hier_s42 --sets test ood_test --embeddings --mc 10 --final
python -m src.reproduce                                   # analysis, tables, figures
sbatch scripts/pipeline.sh --only al                      # any single pipeline stage as a job
python -m src.pipeline --smoke                            # the whole chain on CPU with tiny models
```

Any config value can be overridden: `--set optim.epochs=4`. All settings live in `configs/`.

## Data decisions (and the evidence for them)

| Finding                                                                                                                                                                                                          | Decision                                                                                                                                                                  |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Narratives exist only from **2015-03-19** (291,574 of 1,031,863 rows).                                                                                                                                           | Narrative-less complaints are excluded (740,289, reported).                                                                                                               |
| CFPB changed its product/issue taxonomy on **2017-04-24**: 91 issues before, 80 after, only 11 names shared; before the change sub-issue is empty for most products.                                             | The hierarchical model uses the new taxonomy only (127,587 narratives). Older narratives are kept with a harmonised product label for a long-horizon product-drift study. |
| Sub-issue missingness is fully determined by the (product, issue) pair; no pair is partially missing.                                                                                                            | Missing sub-issue is an explicit `__none__` class, not a masked target.                                                                                                   |
| 14.6% of new-era narratives (18,565 of 127,587) are exact or near duplicates (the same text filed against several companies; templates repeated up to 514 times). 679 val/test rows copied an earlier complaint. | Exact + MinHash-LSH (Jaccard ≥ 0.8) clustering; only the chronologically first complaint of each cluster is kept, so no template crosses splits.                          |
| Post-outcome fields (company response, timely response, public response, date sent) are only known after a complaint arrives.                                                                                    | Never loaded.                                                                                                                                                             |
| Issue and sub-issue labels are long-tailed.                                                                                                                                                                      | Classes with fewer than 50 training examples merge into `__other__` (0.7% / 1.7% of train rows).                                                                          |

**Chronological split (in-distribution, after de-duplication):**

| Split | Dates                                                                                                   | Rows   |
| ----- | ------------------------------------------------------------------------------------------------------- | ------ |
| train | 2017-04-24 – 2017-11-30                                                                                 | 63,030 |
| val   | 2017-12-01 – 2017-12-31                                                                                 | 7,336  |
| test  | 2018-01-01 – 2018-04-30 (4 monthly buckets for drift)                                                   | 35,129 |
| OOD   | _Money transfer, virtual currency, or money service_ (held out of all splits; 1,662 in the test months) | 3,527  |

Labels: 8 products, 48 issues, 105 sub-issues; 91 valid (product, issue) pairs and 269 valid triples
observed in train, covering 99.94% of true test triples.

**Sequence length:** the median narrative is 159 tokens with the DeBERTa-v3 tokenizer (167–169 with
BERT/RoBERTa); 71% fit in 256 and 91% in 512 tokens. Training uses `max_len=512`, padding each batch
only to its own longest narrative. The ~9% longer narratives keep their first 128 and last 382 tokens.

## Results so far (validation only; test is scored once at the end)

The full results (E2–E9, test) appear in [runs/final/summary.md](runs/final/summary.md) after the
pipeline has run.

**E1 — TF-IDF (1–2-grams) + logistic regression, one model per task** (validation, Dec 2017, n = 7,336).
Selected on validation macro-F1: `C = 16`, class-balanced weights for all three tasks
([runs/e1_tfidf_logreg/best_params.json](runs/e1_tfidf_logreg/best_params.json)).

| Task                                   | Accuracy | Macro-F1 | ECE   | Coverage at 5% risk |
| -------------------------------------- | -------- | -------- | ----- | ------------------- |
| Product (8)                            | 0.832    | 0.806    | 0.038 | 54.2%               |
| Issue (48)                             | 0.554    | 0.447    | 0.064 | 0.1%                |
| Sub-issue (105)                        | 0.463    | 0.309    | 0.073 | 2.0%                |
| Routing (product and issue both right) | 0.529    | —        | —     | 0.3%                |

- Independent per-task models produce an invalid (product, issue, sub-issue) combination for
  25.7% of complaints, the motivation for the hierarchical model (E4).
- Decoding the same probabilities under the train hierarchy (`e1_tfidf_logreg+hdec`) makes every
  prediction valid and raises routing accuracy from 0.529 to 0.555, but the renormalised probabilities
  are overconfident (issue ECE 0.064 → 0.188), a case for temperature scaling (E6).
- Issue errors persist even among the most confident predictions: the top-10% most confident issue
  predictions are still only 83% correct, mostly between overlapping consumer-chosen categories. Low-risk
  automation is expected to be achievable at product level well before issue level.

## Reviewer dashboard and deployment

```bash
python -m src.app.export                 # deploy/bundle: fp16 weights, tokenizer, thresholds, OOD state
python -m src.app.dashboard              # http://127.0.0.1:7860 (CPU is enough)
python -m src.app.benchmark              # latency and size -> runs/final/deployment.json
docker build -t complaint-triage . && docker run --rm -p 7860:7860 complaint-triage
```

For one complaint the dashboard shows the predicted product / issue / sub-issue with calibrated
probabilities, uncertainty (entropy, epistemic mutual information, OOD score), the words behind the
decision (Integrated Gradients), whether automatic routing is allowed and, if not, why; a correction
form (restricted to valid label combinations) appends to `feedback/corrections.jsonl`.
`python -m src.app.export --system single` gives a smaller one-model bundle. The Dockerfile has not been
built yet; it expects `deploy/bundle` to exist.

## Paper, slides and contribution report

`report/report.tex` (IEEE two-column), `presentation/presentation.tex` (15-minute Beamer deck) and
`contribution_report.tex` take every number from `report/generated/` and every figure from
`report/figures/`, both written by `src.reproduce`. Build the PDFs with
`python -m src.report.build --pdf` (needs `latexmk` or `tectonic`) or upload `report/` and
`presentation/` to Overleaf. Before the code freeze, `python -m src.report.check` must report nothing:
it lists pending numbers, red TODO notes (author names, GitHub link, interpretation of the results,
AI-assistance statement), missing figures and PDFs, and checks that every macro, reference, citation and
input file resolves.

## Tests

`pytest` (hierarchy decoding, metrics, temperature scaling, thresholds, OOD scores, the hierarchical
model's joint likelihood, Integrated Gradients completeness, PII masking, the test-split guard) and
`ruff check src tests`; both run on every push via [.github/workflows/ci.yml](.github/workflows/ci.yml).

## Repository layout

```
configs/            data.yaml, e1_tfidf.yaml, train_base.yaml + one file per experiment, pipeline.yaml
src/data/           clean.py, dedup.py, labels.py, prepare.py, splits.py (evaluation sets, test guard)
src/analysis/       eda.py, token_lengths.py, explain.py, active_learning.py, retraining.py
src/baselines/      tfidf.py (E1)
src/models/         model.py (flat / hierarchical heads), data.py, train.py, predict.py, finetune.py,
                    runtime.py, download.py
src/uncertainty/    systems.py (single / MC dropout / ensemble + uncertainty), calibration.py
src/eval/           metrics.py, evaluate.py, hierarchy.py, selective.py, ood.py, rescore.py
src/app/            system.py (deployed decision), dashboard.py, export.py, benchmark.py, pii.py
src/report/         build.py (tables, macros, figures), check.py (pre-freeze check)
src/pipeline.py     end-to-end driver;  src/reproduce.py  final analysis;  src/tracking.py  run tracking
runs/               tracked runs, metric logs, leaderboards, final results (committed)
report/             report.tex, references.bib, generated/, figures/
presentation/       presentation.tex
scripts/            reproduce.sh, pipeline.sh, train.sh, smoke_gpu.sh, submit_e2_e4.sh (Slurm)
tests/              pytest suite
```

## Running on the Academy GPU cluster

GPU work runs only as Slurm jobs on a 20 GB MIG slice (`--gres=gpu:2g.20gb:1`, ≤ 8 h per job,
145 h team budget, one fast slice and 8 submitted jobs per team). The JupyterLab notebook has no GPU,
1 CPU and 6 GB RAM. Clone the repository into `/data/teams/teamN/`, upload `data/processed/` (≈ 150 MB)
or the raw CSV, then run `bash scripts/reproduce.sh`. Tell your teammates before submitting: the team
runs one fast-slice job at a time.

## Team workflow

The contribution report is cross-checked against Git history, so each member should commit the
module they own from their own account, and every member must be able to explain the whole system.
Tag the final commit `v1.0-final` before the freeze and link it from the paper's abstract.
