---
name: presentation-design
description: "User rejected the plain dark card-grid deck; wants bold, visual, competition-style slides"
metadata:
  node_type: memory
  type: feedback
  originSessionId: c1498db5-1898-486a-bd3a-a75604841870
  modified: 2026-12-02T16:17:42.483Z
---

The user called the first tournament deck (dark background, small text in rows of identical cards) "ass", even though the content was fine. The redesign they got instead (2026-11-24): pre-drawn art per slide (orbit rings around big 3D renders, glows, cyan = AI mode, amber = engineering mode), one message per slide, big numbers, native editable text, and the demo video embedded.

**Why:** they compared it against competition decks and wanted something that looks winning, not templated.
**How to apply:** for any slides, leaflets or visuals for this project, lead with large visuals and few words; avoid generic card grids. The original builders (deck_art.py, build_decks.js) were lost when the scratchpad was cleared; edit the .pptx XML directly instead. Durable helpers are in ~/Documents/Orbitize/.build/tools: addslide.py (copy slide 9's style into a new slide), art.py (browser-frame art + Ionicons icons in the deck style), shot.js (playwright-core screenshots of the live site). Since 2026-12-02 the deck has 11 slides; slide 7 is the website. Related: [[no-phantom-features]].

On 2026-12-03 the user edited the deck directly in Google Drive (reordered slides: 6 architecture, 7 accuracy, 8 website, 9 app demo; removed some lines). Always download the Drive copy and edit that, never overwrite it from an older local one. They also want the figurine called „фигурка“, not „Фродо“, in presentation materials.
