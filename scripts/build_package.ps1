$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$packageDir = Join-Path $projectRoot "outputs\package"
New-Item -ItemType Directory -Force -Path $packageDir | Out-Null
$zipPath = Join-Path $packageDir "breast-cancer-classification-submit.zip"
if (Test-Path $zipPath) {
  Remove-Item $zipPath
}
$items = @(
  "README.md",
  "requirements.txt",
  "dataset",
  "src",
  "scripts",
  "notebooks",
  "outputs\figures",
  "outputs\results",
  "outputs\models",
  "docs",
  "完整大作业报告_待填写.docx",
  "个人报告1_姓名_学号.docx",
  "个人报告2_姓名_学号.docx",
  "app.py",
  "run_all.bat",
  "run_gui.bat",
  "build_exe.bat",
  "tests"
)
$paths = $items | ForEach-Object { Join-Path $projectRoot $_ } | Where-Object { Test-Path $_ }
Compress-Archive -Path $paths -DestinationPath $zipPath -Force
Write-Host "Created package: $zipPath"
