#!/bin/bash
# cmp.sh <tag> <part>...: true | before | after pictures, stacked, in $S/cmp.png; also the scores
S="$BENCH_TMP"; R="$BENCH_DIR"; t=$1; shift; mkdir -p $S/$t $S/base
for p in "$@"; do case $p in tless*) f=${p}_sheet.jpg;; *) f=sheet_photo_$p.jpg;; esac
 [ -f $S/base/$f ] || scp -q "$BENCH_HOST:$R/out/base/$f" $S/base/; scp -q "$BENCH_HOST:$R/out/$t/$f" $S/$t/; [[ $p == tless* ]] && scp -q "$BENCH_HOST:$R/out/$t/${p}_design.json" $S/$t/; done
python3 - $t "$@" <<'P'
import sys
from PIL import Image
import os; S=os.environ['BENCH_TMP']+'/'; t,*ps=sys.argv[1:]; rows=[]
for p in ps:
    f=f"{p}_sheet.jpg" if p.startswith("tless") else f"sheet_photo_{p}.jpg"
    a,b=Image.open(S+"base/"+f),Image.open(S+t+"/"+f); x=1260 if p.startswith("tless") else 420
    c=Image.new("RGB",(1260,420)); c.paste(a.crop((x,0,x+840,420)),(0,0)); c.paste(b.crop((x+420,0,x+840,420)),(840,0)); rows.append(c)
o=Image.new("RGB",(1260,420*len(rows)))
for i,c in enumerate(rows): o.paste(c,(0,420*i))
o.resize((int(o.width*1.4),int(o.height*1.4))).save(S+"cmp.png")
P
