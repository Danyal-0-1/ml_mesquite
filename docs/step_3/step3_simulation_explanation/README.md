# Step 3 lessons: build TCN-P yourself

These are the guided builds of the course in [LEARN_THE_MODEL.md](../LEARN_THE_MODEL.md), one file per lesson, written
for Danyal at Danyal's request.
- **What each lesson does.** It takes one file of `mesqsim/learn/` one function at a time, in dependency order, so
  that you write the code yourself.
- **Where the numbers come from.** Every number, shape, error message and expected output in them was produced by a
  command run on this Mac against `twin_v1`, with a scratch copy of the code. Each lesson's last section says how.

## The order

| # | file | course lesson | you write | the kit's tests that turn green | time |
|---|---|---|---|---|---|
| 0 | [MOTION_SIMULATION_TUTORIAL.md](MOTION_SIMULATION_TUTORIAL.md) | the map and the rotation mathematics | nothing: reading | none | – |
| 1 | [LESSON_2_THE_LOADER.md](LESSON_2_THE_LOADER.md) | 2 | `mesqsim/learn/loader.py` | the three loader tests | 3 h |
| 2 | [LESSON_4_5_THE_MODEL.md](LESSON_4_5_THE_MODEL.md) | 4 and 5 | `mesqsim/learn/models.py`: TCN-P, then TCN-EVF | parameter counts, receptive field, common turn | 3 h, plus 2.5 h for TCN-EVF |
| 3 | [LESSON_6_THE_LOSSES.md](LESSON_6_THE_LOSSES.md) | 6 | `mesqsim/learn/loss.py` | `test_danyals_cos_loss`, `test_danyals_von_mises_nll_matches_scipy` | 1.5 h |
| 4 | [LESSON_7_THE_TRAINING_LOOP.md](LESSON_7_THE_TRAINING_LOOP.md) | 7 | `mesqsim/learn/train.py`, the launcher `scripts/train_tcnp.py`, and `PodTCN` (TCN-P with a bounded log κ) in `models.py` | `test_one_small_batch_can_be_overfitted_and_training_is_deterministic` | 2 h, then the runs |
| | Lesson 8, scoring | 8 | the wrapper in `models.py` | the turned-pod test (Lesson 9) | not written yet: ask for it |

The times are the course's guesses (LEARN_THE_MODEL, *The two-day track*), not measurements.

**The status on 2026-11-27.**
- `loader.py` is written (commit `130e391`).
- `models.py` is started and not committed.
- `loss.py` and `train.py` were written in full on 2026-11-28 at Danyal's request: the references of Lessons 6
  and 7 (`WORKLOG.md`).
- The `models.py`, `loss.py` and `train.py` at the repository root are empty, and nothing imports them. The kit
  imports `mesqsim.learn.<name>` ([tests/test_model_kit.py](../../../tests/test_model_kit.py), lines 1–9), so the
  code goes in `mesqsim/learn/`.

## How each lesson is laid out

**One function at a time:**
- **The front.** Read it, and answer its questions on paper:
  1. the contract: shapes, dtypes and units, and what the function must never do;
  2. where it sits in the call graph;
  3. a mental image;
  4. the mathematics, with a worked example from real data;
  5. notebook questions;
  6. pseudocode with a shape trace;
  7. probes, with their exact outputs;
  8. the signature and docstring;
  9. a check script and its exact output.
- **Write the body**, with a 15-minute cap. Then run the check script and `python -m ruff check <file>` (line length
  120; the repository is hand-formatted, so never run `ruff format`).
- **The back,** folded under "THE BACK", is for after you have tried:
  1. the answers;
  2. a hint ladder;
  3. a reference;
  4. line by line, with each pitfall and its real error message;
  5. two drills.

**About the reference code.** The backs hold reference code because your tutoring format asks for it. That is an
exception to CLAUDE.md rule 14, logged in [WORKLOG.md](../../../WORKLOG.md) each time. Nothing is written to
`mesqsim/learn/` for you.

## Before every lesson

```bash
source .venv/bin/activate
export MESQ_DATA_DIR=../mesquite_work/data MESQ_OUTPUT_DIR=../mesquite_work/outputs
export MESQ_TEST_DATASET="$MESQ_OUTPUT_DIR/datasets/twin_v1"
python -m pytest tests/test_model_kit.py -q      # what is green, what still skips
```

**The rules that every lesson keeps** (CLAUDE.md):
- labels reach training only through `mesqsim.learn.targets`, and never reach a model (rule 8);
- causal: an output at step t uses inputs up to t (rule 10);
- radians in code, the unit in the name (`_rad`, `_deg`, `_s`);
- weights and logs go under `$MESQ_OUTPUT_DIR/models/`, never into git (rule 3);
- train on `train`, decide on `val`, open `test` once at the end.

## Where else to look

- **[DATASET_CARD.md](../DATASET_CARD.md):** what `twin_v1` holds, and what a loader can rely on.
- **[LEARN_THE_MODEL.md](../LEARN_THE_MODEL.md):** the course these lessons expand, with its worked examples G1 to G8.
- **[docs/explain/MATH_EXPLAINED.md](../../explain/MATH_EXPLAINED.md):** the rotation and von Mises mathematics of
  Steps 1 and 2.
- **[Step 3 brief §7](../../brief/STEP3_BRIEF.md):** the specification of TCN-P, TCN-J and the model kit.
