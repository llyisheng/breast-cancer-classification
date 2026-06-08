@echo off
setlocal
where pyinstaller >nul 2>nul
if errorlevel 1 (
  echo PyInstaller is not installed. Please run: pip install pyinstaller
  exit /b 1
)
pyinstaller --onefile --windowed --name BreastCancerClassifier app.py
endlocal
