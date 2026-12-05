param(
    [string]$RemoteUrl = "https://github.com/Ssubird/lootery.git",
    [string]$Branch = "main"
)

# 仓库根目录是 D:\lootery（本脚本位于 repo\co-data-mingpan-refactor-generation-core\ 下）
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $RepoRoot

if (-not (Test-Path ".git")) {
    Write-Error "在 $RepoRoot 找不到 .git，请先在仓库根目录执行 git init。"
    exit 1
}

$hasOrigin = git remote | Select-String -Pattern "^origin$"
if ($hasOrigin) {
    git remote set-url origin $RemoteUrl
} else {
    git remote add origin $RemoteUrl
}

$current = git rev-parse --abbrev-ref HEAD
if ($current -ne $Branch) {
    git switch $Branch
}

Write-Host "仓库根目录: $RepoRoot" -ForegroundColor Cyan
Write-Host "origin -> $RemoteUrl ($Branch)" -ForegroundColor Green
Write-Host "下一步: git add -A; git commit -m 'feat: ...'; git push -u origin $Branch" -ForegroundColor Yellow
