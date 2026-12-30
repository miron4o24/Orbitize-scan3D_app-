ssh -n -o BatchMode=yes "$BENCH_HOST" "powershell -NoProfile -ExecutionPolicy Bypass -File $BENCH_DIR/tools/q.ps1"
