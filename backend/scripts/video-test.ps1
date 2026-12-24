# Проба: колко точен е ИИ моделът от видео и кое го прави по-остър (scripts\video_test.py), върху предмети с известна
# точна форма. Всичко е на процесора на този сървър, в tools\videotest; приложението и data не се променят. Около час
# и половина. Пуснете в PowerShell в папката backend, когато никой не прави модел:
#   .\scripts\video-test.ps1
param([string[]]$Objects = @('Nintendo_Mario_Action_Figure', 'Schleich_Lion_Action_Figure'))
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ProgressPreference = 'SilentlyContinue'  # иначе Invoke-WebRequest е много бавен
$dir = Join-Path $root 'tools\videotest'
foreach ($name in $Objects) {
  $to = Join-Path $dir "objects\$name"
  if (Test-Path (Join-Path $to 'meshes\model.obj')) { continue }
  Write-Host "Downloading $name..."
  New-Item -ItemType Directory -Force $to | Out-Null
  $zip = Join-Path $dir "$name.zip"
  Invoke-WebRequest "https://fuel.gazebosim.org/1.0/GoogleResearch/models/$name.zip" -OutFile $zip -UseBasicParsing
  Expand-Archive $zip $to -Force
  Remove-Item $zip -Force
}
Write-Host 'Running (about an hour and a half; the first line comes within a minute)...' -ForegroundColor Cyan
$env:PYTHONIOENCODING = 'utf-8'
$ErrorActionPreference = 'Continue'  # PowerShell 5.1 спира при първия ред от stderr
$results = Join-Path $dir 'results.txt'
& $python -u (Join-Path $PSScriptRoot 'video_test.py') $dir @Objects 2>&1 | ForEach-Object { "$_" } |
  Where-Object { $_ -match '^(RESULT|Traceback|\s+File |\w*(Error|Exception|Failed)\b)' } | Tee-Object -FilePath $results
Write-Host "Done. Send these lines (also in $results) to Claude." -ForegroundColor Green
