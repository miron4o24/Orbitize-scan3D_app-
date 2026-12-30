#!/bin/bash
# upc.sh <commit> <tag>: send the backend of a commit to engineer-dev\code\<tag>
set -e; cd "$(git rev-parse --show-toplevel)"; S="$BENCH_TMP"
R="$BENCH_DIR"
git archive --format=tar $1:backend app scripts tests examples | gzip > $S/$2.tgz
scp -q -o BatchMode=yes $S/$2.tgz "$BENCH_HOST:$R/code/$2.tgz"
ssh -n -o BatchMode=yes "$BENCH_HOST" "powershell -NoProfile -Command \"cd '$R/code'; if(Test-Path $2){Remove-Item $2 -Recurse -Force}; mkdir $2 | Out-Null; tar -xzf $2.tgz -C $2; Remove-Item $2.tgz; (Get-ChildItem $2).Name -join ' '\""
