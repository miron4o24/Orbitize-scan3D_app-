#!/bin/bash
ssh -n -o BatchMode=yes "$BENCH_HOST" "powershell -NoProfile -ExecutionPolicy Bypass -File $BENCH_DIR/tools/res.ps1 -tag $1 -like ${2:-*}"
