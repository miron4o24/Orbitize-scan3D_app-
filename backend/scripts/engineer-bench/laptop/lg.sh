#!/bin/bash
# lg.sh <tag> <kind>: errors in the logs and how many depth maps each part has
R="$BENCH_DIR"
ssh -n -o BatchMode=yes "$BENCH_HOST" "powershell -NoProfile -ExecutionPolicy Bypass -File $R/tools/errs.ps1 -tag $1" | cut -c1-260
ssh -n -o BatchMode=yes "$BENCH_HOST" "powershell -NoProfile -Command \"Get-ChildItem $R/$2 -Directory | % { \$_.Name + ' depth maps ' + @(Get-ChildItem (\$_.FullName + '/cad/levels') -EA 0).Count }; Select-String -Path $R/out/$1/*.err.txt -Pattern 'allocate|BiasGelu|FusedMatMul|1455|MemoryError' | % { \$_.Filename + ' MEMORY' }\""
