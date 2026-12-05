#Requires -RunAsAdministrator
$ErrorActionPreference = 'Stop'

$key = 'HKLM:\Software\Microsoft\Windows\Windows Error Reporting\LocalDumps'
$nativeKey = 'HKLM\Software\Microsoft\Windows\Windows Error Reporting\LocalDumps'
$timestamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$backup = Join-Path $env:USERPROFILE "Desktop\LocalDumps-$timestamp.reg"

& reg.exe export $nativeKey $backup /y
if ($LASTEXITCODE -ne 0) {
    throw "Registry backup failed with exit code $LASTEXITCODE"
}

$globalValues = @('DumpFolder', 'DumpType', 'DumpCount', 'CustomDumpFlags')
foreach ($name in $globalValues) {
    $property = Get-ItemProperty -LiteralPath $key -Name $name -ErrorAction SilentlyContinue
    if ($null -ne $property) {
        Remove-ItemProperty -LiteralPath $key -Name $name
        Write-Host "Removed global value: $name" -ForegroundColor Green
    }
}

$remaining = Get-ChildItem -LiteralPath $key | Select-Object -ExpandProperty PSChildName
Write-Host "Global full-memory dumps disabled. Backup: $backup" -ForegroundColor Green
Write-Host "Per-program entries preserved: $($remaining.Count)"
