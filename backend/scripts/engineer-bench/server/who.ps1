Get-CimInstance Win32_Process -Filter "name='powershell.exe'" | ? CommandLine -match 'engineer-dev' | % { "$($_.ProcessId) $([int]((Get-Date)-$_.CreationDate).TotalSeconds)s $($_.CommandLine -replace '.*run\.ps1','run')" }
Get-ChildItem "$(Split-Path $PSScriptRoot)\out\base" results* | % { "$($_.LastWriteTime.ToString('HH:mm:ss')) $($_.Name)" }
