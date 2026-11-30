---
name: long-runs-on-this-mac
description: "How to run hour-long simulation jobs (calibration, dataset, results) on Danyal's Mac without losing them"
metadata:
  node_type: memory
  type: feedback
  originSessionId: 64b26f9f-6c3f-4ea9-8a2b-9daeb0d4335d
  modified: 2026-11-21T22:21:01.135Z
---

Long jobs (twin-calibrate, twin-dataset, make_results_step3.py) must survive the Claude Code session and the machine's
memory limits. Learned in Step 3 (2026-11-21), when a 1-hour calibration died with the session and earlier runs swapped
to a halt.

**Why:** a session end kills its background shells; the Mac has 17 GB RAM and Danyal's other apps hold much of it
(swap reached 37 GB with 8 workers); Python 3.11's `ProcessPoolExecutor(max_tasks_per_child=...)` does not replace
retired workers (a pool ran down to one).

**How to apply:**
- Launch with `subprocess.Popen(..., start_new_session=True)` (a small launcher script), log to a file, record the PID;
  stop with `kill -TERM -<pgid>`, never a broad pattern kill.
- Checkpoint every batch so a rerun resumes (the calibration's `run_checkpointed`, the dataset's finished shards).
- Use 4-5 workers, and `multiprocessing.get_context("spawn").Pool(maxtasksperchild=...)` to recycle them.
- Outputs go to `../mesquite_work/outputs` (MESQ_OUTPUT_DIR), not the session scratchpad, which can be cleared.
