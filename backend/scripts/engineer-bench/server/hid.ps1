$d="$(Split-Path $PSScriptRoot)\out"
Get-ChildItem "$d\sv_*\*.err.txt","$d\t4_*\*.err.txt" | % { $n=@(Select-String -Path $_ -Pattern '^\w*(Error|Exception)\b|^MemoryError|bad allocation|^\w+(\.\w+)*Error:'); if($n){ "$($_.Name): $($n.Count)"; $n | select -First 3 | % { '   '+$_.Line.Substring(0,[math]::Min(160,$_.Line.Length)) } } }
Get-CimInstance Win32_Process -Filter "name='python.exe'" | ? { $_.CommandLine -match 'engineer-dev' } | % { "RUNNING $($_.ProcessId)" }; 'checked'
