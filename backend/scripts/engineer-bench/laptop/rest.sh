#!/bin/bash
S="$BENCH_TMP"; R="$BENCH_DIR"
f(){ grep -a "exit\|STOP\|NOT START\|^{\|^OUTL\|declined" | cut -c1-200; }; cp_(){ ssh -n -o BatchMode=yes "$BENCH_HOST" "powershell -NoProfile -ExecutionPolicy Bypass -File $R/tools/shots.ps1 -from $1 -to $2 -parts $3"; }
outl(){ k=$1; t=$2; shift 2; for p in "$@"; do $S/go2.sh -tag $t -code base -gb 5 -kind py -parts $(for i in 1 2 3 4 5 6; do printf "+outl.py,$k,tless_$p,$i"; done | cut -c2-) | f; done; }
outl set4b fair5_base_outl 16 23 18
$S/go2.sh -tag fair5_base -code base -gb 5 -kind set4b -parts 16+23+18 | f
cp_ set4b set4n 20+16+23+18+07
$S/go2.sh -tag fair5_new -code r26 -gb 5 -kind set4n -parts 20+16+23+18+7 | f
outl set4h re4_outl 09 25 27 29
cp_ set4h set4i 09+25+27+29
$S/go2.sh -tag re4_base -code base -gb 5 -kind set4h -parts 9+25+27+29 | f
$S/go2.sh -tag re4_new -code r26 -gb 5 -kind set4i -parts 9+25+27+29 | f
echo ALLDONE
