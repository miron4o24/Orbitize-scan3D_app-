sleep 1500
sv(){ $BENCH_TMP/go.sh -tag sv_$1_$2 -code r9 -gb 5 -kind py -parts sv.py,tless_$1,$2 | grep -a "exit\|STOP\|WAIT"; }
sv 22 base.OD; sv 04 base.OD
