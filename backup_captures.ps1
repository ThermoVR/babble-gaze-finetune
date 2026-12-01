# Archive Baballonia calibration captures before the next calibration overwrites them.
# Skips the backup if these exact captures are already archived.
$src  = Join-Path $env:APPDATA 'ProjectBabble\ModelData'
$arch = Join-Path $PSScriptRoot 'archive'
$bins = @(Get-ChildItem -Path $src -Filter *.bin -ErrorAction SilentlyContinue)
if ($bins.Count -eq 0) { Write-Host "No captures found in $src - calibrate in Baballonia first."; exit 1 }

$known = @{}
Get-ChildItem -Path $arch -Recurse -Filter *.bin -ErrorAction SilentlyContinue |
    ForEach-Object { $known[(Get-FileHash $_.FullName -Algorithm SHA1).Hash] = $true }
$new = @($bins | Where-Object { -not $known.ContainsKey((Get-FileHash $_.FullName -Algorithm SHA1).Hash) })
if ($new.Count -eq 0) { Write-Host 'Current captures are already backed up - nothing to do.'; exit 0 }

$dst = Join-Path $arch (Get-Date -Format 'yyyyMMdd_HHmmss')
New-Item -ItemType Directory -Path $dst -Force | Out-Null
$new | Copy-Item -Destination $dst   # Copy-Item keeps the original file dates
Write-Host "Backed up $($new.Count) new capture file(s) to $dst"
$new | ForEach-Object { Write-Host "  $($_.Name)  $($_.LastWriteTime)" }
