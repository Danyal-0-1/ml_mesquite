# Step 3 explained: where to start

These are Step 3's explanation files (Step 3 brief §12). Two are written, and they are the ones needed to write the
models:

| file | answers | time to read |
|---|---|---|
| [DATASET_CARD.md](DATASET_CARD.md) | What is in `twin_v1`, and what can a loader rely on? | 20 min |
| [LEARN_THE_MODEL.md](LEARN_THE_MODEL.md) | How do I write, train and score TCN-P? A two-day track of lessons | 2 days, with the code |

**The order:** read the dataset card, then follow the course lesson by lesson. Each lesson ends with the test that
tells you it is done.

**The guided builds.** [step3_simulation_explanation/](step3_simulation_explanation/README.md) expands the course's
lessons, one file per lesson, into a function-by-function build with worked numbers from `twin_v1`. Its README gives
the order:
- Lesson 2, the loader;
- Lessons 4 and 5, TCN-P and TCN-EVF;
- Lesson 6, the losses;
- Lesson 7, the training loop.

**Not written yet, at Danyal's request** (2026-11-18, to save tokens; ask for any of them by name):
- `MENTAL_PICTURE.md`, `PIPELINE_EXPLAINED.md`, `MATH_EXPLAINED.md`, `CODE_EXPLAINED.md` and `THEORY.md`;
- `REFERENCES.md`, with `references.bib`;
- `FIDELITY.md`, the twin's fidelity ledger;
- `MODEL_CARD_TEMPLATE.md`.

Until they exist, the work log's Step 3 entries ([WORKLOG.md](../../WORKLOG.md), S3-M0 to S3-M10) and the module
docstrings carry their content. The Step 3 results are in [docs/RESULTS_STEP3.md](../RESULTS_STEP3.md).
[REPOSITORY_GUIDE.md](../../REPOSITORY_GUIDE.md) maps every file of the repository to its step.
