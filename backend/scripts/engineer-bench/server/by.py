"""by.py <kind>...: which model cut out each photo (ai is the main one)."""
import json, sys
from pathlib import Path
dev = Path(__file__).resolve().parent.parent
for k in sys.argv[1:]:
    for f in sorted((dev / k).glob("*/cad/shots.json")):
        d = json.loads(f.read_text(encoding="utf-8")); print(k, f.parent.parent.name, {n: q.get("by") for n, q in d.items() if q.get("by") != "ai"} or "all ai", len(d))
