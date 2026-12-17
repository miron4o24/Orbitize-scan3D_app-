# Проба: колко време и памет иска TripoSG (VAST, MIT) на процесора на този сървър за модел от една снимка. Нищо в
# приложението не се променя: кодът, библиотеките и теглата отиват в tools\triposg (около 8 GB), а моделът в
# tools\triposg\test.ply. Стартирайте в PowerShell в папката backend, когато не тече сканиране:
#   .\scripts\triposg-test.ps1                 (снимката на стойката за телефон)
#   .\scripts\triposg-test.ps1 -Job <id>       (друга задача с една снимка)
param([string]$Job = 'f1e63a084bc549329d9d3dc493604d05', [int]$Steps = 15, [int]$Resolution = 192, [string]$Precision = 'bf16')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
$dir = Join-Path $root 'tools\triposg'
$COMMIT = 'fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c'   # github.com/VAST-AI-Research/TripoSG
$WEIGHTS = '2c1c516d22d58db486a058d98d31bb6177344e06'  # huggingface.co/VAST-AI/TripoSG
New-Item -ItemType Directory -Force $dir | Out-Null

$code = Join-Path $dir 'code'
if (-not (Test-Path (Join-Path $code "commit-$COMMIT"))) {
  Write-Host "Downloading the TripoSG code..."
  $zip = Join-Path $dir 'code.zip'
  $tmp = Join-Path $dir 'code.tmp'
  Invoke-WebRequest "https://github.com/VAST-AI-Research/TripoSG/archive/$COMMIT.zip" -OutFile $zip -UseBasicParsing
  Remove-Item $tmp, $code -Recurse -Force -ErrorAction SilentlyContinue
  Expand-Archive $zip $tmp -Force
  Move-Item (Join-Path $tmp "TripoSG-$COMMIT") $code
  Remove-Item $tmp, $zip -Recurse -Force
  New-Item -ItemType File (Join-Path $code "commit-$COMMIT") | Out-Null
}

$pkgs = Join-Path $dir 'pkgs'
if (-not (Test-Path (Join-Path $pkgs 'diffusers'))) {
  Write-Host "Installing diffusers (separately from the app's libraries)..."
  & $python -m pip install -q --no-deps --target $pkgs 'diffusers<0.36' jaxtyping typeguard wadler-lindig
  if ($LASTEXITCODE) { throw 'pip failed.' }
}

Write-Host "Downloading the weights (7.5 GB the first time)..."
& $python -c "from huggingface_hub import snapshot_download; snapshot_download('VAST-AI/TripoSG', revision='$WEIGHTS', local_dir=r'$dir\weights')"
if ($LASTEXITCODE) { throw 'The weights download failed. Run this again.' }

$photo = Get-ChildItem (Join-Path $env:DATA_DIR "$Job\photos") -Filter *.jp*g | Select-Object -First 1
if (-not $photo) { throw "No photo in $env:DATA_DIR\$Job\photos." }
Write-Host "Making the model from $($photo.Name) ($Steps steps, grid $Resolution, $Precision)..." -ForegroundColor Cyan
$env:PYTHONPATH = $pkgs
Remove-Item (Join-Path $dir 'test.ply.lat.pt') -ErrorAction SilentlyContinue  # иначе пропуска генерирането
$ErrorActionPreference = 'Continue'  # PowerShell 5.1 спира при първия ред от stderr (предупрежденията на torch)
$watch = [Diagnostics.Stopwatch]::StartNew()
& $python (Join-Path $PSScriptRoot 'triposg_test.py') $code (Join-Path $dir 'weights') $photo.FullName (Join-Path $dir 'test.ply') $Steps $Resolution $Precision 2>&1 |
  Where-Object { "$_" -match '^(loaded|encoded|step|shape|coarse|fine|mesh|Traceback|\w+Error)' } | ForEach-Object { "$_" }
Write-Host ("Done in {0:N0} s. Send these lines to Claude." -f $watch.Elapsed.TotalSeconds) -ForegroundColor Green
