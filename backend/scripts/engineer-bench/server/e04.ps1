$R=(Split-Path $PSScriptRoot)
Get-Content "$R\out\t4_base\4.err.txt" -Encoding UTF8 | select -First 40
Get-Content "$R\out\t4_base\results_4.json" -Encoding UTF8; Get-Content "$R\out\ref_base\results_4.json" -Encoding UTF8
"-- code base"; Get-ChildItem "$R\code\base\app\cad\*.py" | sort LastWriteTime -Descending | select -First 3 | % { "$($_.Name) $($_.LastWriteTime)" }
"-- diff bench"; Get-ChildItem "$R\code\base\scripts\cad_real_bench.py","$R\code\r9\scripts\cad_real_bench.py","$R\code\base\app\cad\levels.py","$R\code\r9\app\cad\levels.py" | % { "$($_.FullName.Substring($R.Length)) $((Get-FileHash $_.FullName -Algorithm MD5).Hash)" }
