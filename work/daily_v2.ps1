# Daily run of the composite model v2: update data -> project lines -> retrain -> ensemble -> ledger.
# Run after each draw is published (about 6-8 minutes on this machine):
#   powershell -ExecutionPolicy Bypass -File D:\lootery\work\daily_v2.ps1
$ErrorActionPreference = 'Stop'
$work = 'D:\lootery\work'
$raw = 'D:\lootery\rawdata'
$repo = 'D:\lootery\repo\co-data-mingpan-refactor-generation-core'
$py = "$work\.venv\Scripts\python.exe"
$ua = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36'
$env:PYTHONUTF8 = '1'

function Invoke-Step([string]$Label, [scriptblock]$Body) {
    Write-Host "== $Label"
    & $Body
    if ($LASTEXITCODE -ne 0) { throw "$Label failed with exit code $LASTEXITCODE" }
}

foreach ($name in 'kl82_asc', 'kl8_asc', 'ssq_asc') {
    # the local proxy is rate-limited by the data site, so connect directly
    curl.exe -sS -L -m 120 --noproxy '*' -A $ua -e 'https://www.17500.cn/' -o "$raw\$name.new" "https://data.17500.cn/$name.txt"
    if ($LASTEXITCODE -ne 0 -or (Get-Item "$raw\$name.new").Length -lt 400000) { throw "download of $name failed; local data left unchanged" }
    Move-Item -Force "$raw\$name.new" "$raw\$name.txt"
}

Invoke-Step 'project refresh (history, charts, daily report)' {
    $env:PYTHONPATH = "$repo\src"
    Push-Location $repo
    try { & $py -m co_data_mingpan.cli integrated --game keno8 --update-history --backtest-window 40 | Select-Object -Last 1 }
    finally { Pop-Location; $env:PYTHONPATH = $null }
}
Set-Location $work
Invoke-Step 'project lines' { & $py p1_project_lines.py | Select-Object -First 6 }
Invoke-Step 'trees + linear' { & $py t1_trees.py | Select-Object -Last 1 }
Invoke-Step 'networks (attention)' { & $py t2_nets.py --models setattn --seeds 2 --threads 8 --out "$work\preds_t2a.npz" | Select-Object -Last 1 }
Invoke-Step 'networks (embedding, sequence)' { & $py t2_nets.py --models 'ctxemb,seq' --seeds 2 --threads 8 --out "$work\preds_t2b.npz" | Select-Object -Last 1 }
Invoke-Step 'ensemble + ledger' { & $py t3_ensemble.py | Select-Object -Last 16 }
Invoke-Step 'AutoStage (per-draw stage fitting): results by play, tickets, ledger' { & $py u2_autostage.py | Select-Object -Last 22 }
Invoke-Step 'reversion forward test' { & $py track_reversion.py }
