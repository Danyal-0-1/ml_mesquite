---
name: paper-kept-local
description: The paper skeleton final_paper/ and its work-log entries (WORKLOG.local.md) are local-only in ml_mesquite; never commit or push them
metadata:
  node_type: memory
  type: project
  originSessionId: 64b26f9f-6c3f-4ea9-8a2b-9daeb0d4335d
  modified: 2026-11-21T22:49:43.125Z
---

`final_paper/` (an ACM/Overleaf manuscript skeleton, 2026-11-16) is excluded through `.git/info/exclude`, by
Danyal's choice: keep the paper out of the public repository. Its two work-log entries had sat uncommitted inside
WORKLOG.md; on 2026-11-21 they were moved unchanged to `WORKLOG.local.md` at the repository root (also excluded).

**Why:** the repository is public; the paper and its metadata are not to be published. Left inside WORKLOG.md, the
entries would have gone out with the next WORKLOG commit and made every run `+dirty`.

**How to apply:** never stage `final_paper/` or `WORKLOG.local.md`, and do not move the entries back into WORKLOG.md
unless Danyal asks. Related: [[step3-worktree-and-state]].
