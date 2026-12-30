for p in 24 08 02 15 22 10 09 06 05 03 11 25 27 29; do $BENCH_TMP/go.sh -tag cuts -code r10 -gb 4 -kind py -parts tr4.py,tless_${p}_base+tr4.py,tless_${p}_OD | grep -a "exit\|Error"; done
