#!/bin/bash
# up.sh <tag>: send this worktree's backend code (no secrets, git-tracked files only) to engineer-dev\code\<tag>
set -e; cd "$(git rev-parse --show-toplevel)"
R="$BENCH_DIR"
git ls-files -co --exclude-standard backend/app backend/scripts backend/tests backend/examples | grep -v '\.env' | tar czf $BENCH_TMP/code.tgz --transform 's,^backend/,,' -T -
scp -q -o BatchMode=yes $BENCH_TMP/code.tgz "$BENCH_HOST:$R/code/$1.tgz"
ssh -o BatchMode=yes "$BENCH_HOST" "powershell -NoProfile -Command \"cd '$R/code'; if(Test-Path $1){Remove-Item $1 -Recurse -Force}; mkdir $1 | Out-Null; tar -xzf $1.tgz -C $1; Remove-Item $1.tgz; (Get-ChildItem $1).Name -join ' '\""
