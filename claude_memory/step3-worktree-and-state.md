---
name: step3-worktree-and-state
description: "State of ml_mesquite after Step 3: one folder, one branch (main), everything published on GitHub since 2026-11-21"
metadata:
  node_type: memory
  type: project
  originSessionId: 64b26f9f-6c3f-4ea9-8a2b-9daeb0d4335d
  modified: 2026-11-21T23:19:21.281Z
---

Step 3 is done (tag `step3` = 09da94f). Since 2026-11-21 the repository has one folder (`ml_mesquite`) and one
branch (`main`), locally and on GitHub. Milestones are tags (`step2-m0`..`step2-m8`, `step3-m0`..`step3-m10`), and
the releases are `v1.0.0` = step1, `v2.0.0` = step2 and `v3.0.0` (Step 3 plus CHANGELOG.md and REPOSITORY_GUIDE.md).
On 2026-11-21 the person also replaced the 2026-11-17 disclosure answer ("keep Step 3 local") with "push
everything". `main` (288577d) and all 26 tags were pushed, GitHub's default branch changed from m5-results to `main`,
the merged branches m5-results and s2-m0..s2-m8 were deleted, and the local pre-push guard was removed.

**Why:** the person wanted the code in one place, labelled by step in an industry-standard way, and public.

**How to apply:** work in the main folder on `main`, using a short-lived branch per milestone that is deleted after
merging, with its tag kept. Update REPOSITORY_GUIDE.md when adding files or folders; tests/test_repo_guide.py checks
the folders and links. Before any later push, still scan for home paths, secrets and data files (rule 3). Data are in
../mesquite_work/data and outputs in ../mesquite_work/outputs (set MESQ_DATA_DIR and MESQ_OUTPUT_DIR); use the main
folder's .venv python. Related: [[step3-no-explanation-md]], [[paper-kept-local]], [[long-runs-on-this-mac]].
