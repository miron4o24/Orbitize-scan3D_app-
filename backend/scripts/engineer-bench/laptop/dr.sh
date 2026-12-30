#!/bin/bash
S="$BENCH_TMP"
for t in "$@"; do echo "[$t]"; $S/res.sh $t | grep -a '^{"name"' | python3 -c "
import sys,json
for l in sys.stdin:
    try: r=json.loads(l)
    except Exception: print(l[:90]); continue
    if 'tless' in r['name']: continue
    print(' ',r['name'],r.get('photo',{}).get('iou'),r.get('measured',{}).get('iou'),r.get('s'),'s',str(r.get('error',''))[:60])"; done
