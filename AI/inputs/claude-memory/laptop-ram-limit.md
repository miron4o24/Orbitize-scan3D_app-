---
name: laptop-ram-limit
description: "The user's laptop has 16 GB RAM; heavy jobs crash the session - run one at a time with a memory cap"
metadata:
  node_type: memory
  type: feedback
  originSessionId: c1498db5-1898-486a-bd3a-a75604841870
  modified: 2026-12-09T11:25:46.306Z
---

The laptop has 16 GB RAM (about 14.3 GB usable). On 2026-12-09 several Claude Code sessions died because I ran heavy jobs at once (full backend pytest + model downloads + Depth Anything V2 Large / Florence-2 / SAM 2.1 loads). The user said every interruption was me using ALL the RAM.

**Why:** when RAM runs out, the Claude Code process itself gets killed and the work is lost.
**How to apply:** run only one heavy job at a time (tests that load AI models, model inference, builds). Cap memory, e.g. `systemd-run --user --scope -p MemoryMax=6G ...`, and set `PAR_MODELS=1` for backend AI steps. Run the backend test suite in chunks rather than all at once. Check `free -m` before starting something heavy. Related: [[test-runs-locally]]
