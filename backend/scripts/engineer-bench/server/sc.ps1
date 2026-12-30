param([string]$tag)
$d="$(Split-Path $PSScriptRoot)\out"
foreach($f in Get-ChildItem "$d\$tag\*.out.txt" | sort LastWriteTime){ $n=$f.Name -replace '\.out\.txt',''; $t=(Get-Content $f.FullName -Encoding UTF8 | sls 'mean IoU','passed','failed','^E  ' | select -Last 4 | % { $_.Line.Substring(0,[Math]::Min(110,$_.Line.Length)) }) -join ' | '; "$n  $t" }
