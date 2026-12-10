---
name: test-runs-locally
description: "Run Orbitize pipeline test runs on this local PC, not on the Windows server"
metadata:
  node_type: memory
  type: feedback
  originSessionId: c1498db5-1898-486a-bd3a-a75604841870
  modified: 2026-11-23T15:37:51.654Z
---

Run reconstruction/pipeline test runs on the local PC (16 threads, RTX 5050, Ubuntu 26.04), not on the production
Windows server at the Tailscale Funnel address in `.env.local`.

**Why:** the user said the local machine is "wayy more powerful" than the server, which has a weak GPU. Uploading over
Funnel was also slow and flaky (HTTP/2 framing errors).

**How to apply:** get test data from the server if needed (e.g. `GET /jobs/{id}/frames.zip` with the admin token),
then run the backend locally. Don't create jobs on the server for testing.
