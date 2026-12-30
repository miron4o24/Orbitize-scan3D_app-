#!/bin/bash
S="$BENCH_TMP"
for t in "$@"; do echo "[$t]"; $S/res.sh $t | grep -a '^{"name": "' | python3 -c "
import sys,json
for l in sys.stdin:
    try: r=json.loads(l)
    except Exception: print(l[:120]); continue
    print(' ',r.get('name'),r.get('iou'),r.get('placed','-'),'extra',r.get('extra','-'),'miss',r.get('missing','-'),r.get('size','-'),str(r.get('error',''))[:80])"; done
