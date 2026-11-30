---
name: step3-no-explanation-md
description: "Step 3 of ml_mesquite - write the Markdown explanation files (docs/step_3/, brief §11 doc updates) only when asked; which are done, which still wait"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 64b26f9f-6c3f-4ea9-8a2b-9daeb0d4335d
  modified: 2026-11-21T23:56:47.210Z
---

For Step 3 (docs/brief/STEP3_BRIEF.md), do not write the Markdown explanation files (the docs/step_3/ set of brief
§12, and the hand-written doc updates of §11) unless the person asks for a specific one. Keep a list of the parts
they can request instead.

**Why:** the person running the session said on 2026-11-18, at S3-M0: "avoid the explanation files ... to save
tokens and just give me a list of them md explanation parts i must request to make for the step 3 to make them
later".

**Done on request (2026-11-21):** docs/step_3/README.md, DATASET_CARD.md and LEARN_THE_MODEL.md. LEARN_THE_MODEL is
the two-day track: lessons 1, 2 and 4-9 in full, 3 and 10-12 in brief. Its worked examples G1-G8 and D1-D6 are
checked by tests/test_step3_guide_examples.py. **Still waiting to be requested:** MENTAL_PICTURE, PIPELINE_EXPLAINED,
MATH_EXPLAINED, CODE_EXPLAINED, THEORY, REFERENCES (+ references.bib), FIDELITY, MODEL_CARD_TEMPLATE, and the §11
updates (README picture and quickstart, SIMULATOR, DATA, PIPELINE, MATH, CODE, MUST_KNOW, analysis_plan_DRAFT).

**How to apply:** this is Step 3 only; Step 2's docs/explain/ is not affected. Still write code, tests, generated
files (docs/VALIDATION.md, docs/RESULTS_STEP3.md) and WORKLOG entries. The current list is in REPOSITORY_GUIDE.md §4
and docs/step_3/README.md. The person learns deep learning (DLS Course 1 per the brief, as of 2026-11-17) and wants a
first TCN-P within about two days. My reading, not stated: keep logs and replies compact too. Related:
[[step3-worktree-and-state]].
