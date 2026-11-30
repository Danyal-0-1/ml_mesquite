---
name: lesson-tutoring-format
description: "How Danyal wants the LEARN_THE_MODEL lessons taught - one function per turn, math and every line explained; complete code only when they ask, logged in WORKLOG"
metadata:
  node_type: memory
  type: feedback
  originSessionId: e6dc0993-7328-4b27-ab00-4308db38b4ff
  modified: 2026-11-26T02:09:47.874Z
---

Danyal learns the Step 3 model kit by writing it themselves. On 2026-11-22 they asked for Lesson 2 (the loader)
"the same way" as `MOTION_SIMULATION_TUTORIAL.md`. For each function they want: what is needed, the contract, the
pseudocode, the mathematics explained, the code line by line, the conventions and industry style (Fluent Python, the
habits of top engineers), drills to master it afterwards, and what comes next.

**Why:** they want to learn by doing and to write professional code on their own. CLAUDE.md rule 14 and Step 3 brief
§7.5 also forbid a finished loader, model, loss or training loop.

**How to apply:**
- Write each lesson as `docs/step3_simulation_explanation/LESSON_<n>_<TOPIC>.md` (Lesson 2 is
  `LESSON_2_THE_LOADER.md`).
- Give the module skeleton (imports, types, stubs), the pseudocode, the math, and "line by line" tables that map each
  pseudocode line to the Python construct, shown on toy arrays. Never write the function bodies.
- Verify every number against `twin_v1` and run every quoted error message before writing it down.
- Add a WORKLOG entry and a sentence to the tutoring paragraph at the end of REPOSITORY_GUIDE.md.
- Once they have written the code, offer a line-by-line review.
- 2026-11-23: they then asked for a chat walkthrough, one function per turn, in the style of their Lesson 1 tutoring
  (they take notes). That style is: the habits it trains, a call-graph sketch, the mental image, the math, the
  pseudocode with a shape trace, then line by line the syntax, the style, the pitfalls and real error messages, and
  it ends with checks that have exact expected output and "paste it for review". Lesson 1 got complete code because an
  inspection script is outside rule 14. For the loader, show the syntax on toys and give the exact shapes for their
  arrays, never the assembled body. Order: `pod_inputs` (done), `loss_mask`, `__init__`, the file cache,
  `__getitem__`, `collate`, the `DataLoader`.
- 2026-11-23: after the walkthrough, they explicitly asked for `pod_inputs`' complete code "with the explanations".
  I gave an annotated version for their notes and a lean version for the file, both checked in a scratch copy, and
  logged the exception to rule 14 in WORKLOG. For each later function, teach first. Give the complete code only when
  they ask for it explicitly, and log it the same way.
- 2026-11-23: for `loss_mask` they asked straight away for "the explanations on each math and each line" plus the
  final code to retype ("I'm rewriting your code, not copying it"). That format: the contract, a mental image, each
  formula explained, the pseudocode with a shape trace, each code line followed by its syntax, reasons and real error
  messages, the final lean function, then checks with exact expected output. Log each exception in WORKLOG. When
  their file is open, point out the bugs that would block the next check.
- Progress: the whole loader was given in full, as one module to retype (2026-11-23 and 2026-11-24, logged in
  WORKLOG). Next: a line-by-line review of their `mesqsim/learn/loader.py` once typed, then Lesson 4 (causal
  convolutions) in the same format. Their file was still at the repo root with typos on 2026-11-24.
- The repository is hand-formatted (aligned continuation lines); only `ruff check` is enforced. Never advise
  `ruff format` on their files.
- Next expected after the loader: Lesson 4 (causal convolutions) in the same format.
- 2026-11-25: time is short. They study by reading the lesson, working the math on paper, retyping the code and
  taking notes in a paper notebook, and asked for a super-short answer on how top engineers work. I advised keeping
  the math, but writing each function from its contract and pseudocode with the code hidden (15 min cap, peek one
  line when stuck), running it, then diffing with the reference and noting only their own mistakes; rewriting it from
  memory the next day; ruff and the check after every function. Keep answers to quick questions short.
- 2026-11-25, later: they had already retyped the whole loader at the repo root (`loader.py`, committed as 4886fae
  on main and pushed), with 9 bugs, and had started `dataloader.py`. When they asked to be taught "the rest" with this
  method, I gave a debugging loop (ruff, then checks 1-3 with exact output, then the kit tests, then a diff against
  the reference) and put the bug table, answers and hints "at the back". `dataloader.py` was written attempt-first.
  Next time, review their fixed `mesqsim/learn/loader.py` and `dataloader.py`, then do Lesson 4 attempt-first.

Related: [[step3-no-explanation-md]].
