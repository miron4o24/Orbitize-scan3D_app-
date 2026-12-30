#!/bin/bash
# go.sh <run.ps1 args>
ssh -o BatchMode=yes -o ServerAliveInterval=30 "$BENCH_HOST" "powershell -NoProfile -ExecutionPolicy Bypass -File $BENCH_DIR/tools/run.ps1 $*"
