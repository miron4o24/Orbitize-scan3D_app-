for p in 11 15 02 10 22 03 05 06 09 25 27 29 04 24 08; do $BENCH_TMP/go.sh -tag mk -code r9 -gb 5 -kind py -parts mk.py,tless_$p,base.OD | grep -a "exit\|saved\|Error"; done
