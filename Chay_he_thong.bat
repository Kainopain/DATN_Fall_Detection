@echo off
rem Bam dup de chay he thong giam sat te nga: tu mo trinh duyet tai http://127.0.0.1:8000
rem Ket noi camera (dien thoai DroidCam / webcam) ngay tren giao dien. Dong cua so nay de tat.
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Khong tim thay .venv\Scripts\python.exe - hay cai dat theo README muc 1.
  pause
  exit /b 1
)
echo Dang khoi dong... trinh duyet se tu mo. Dong cua so nay de tat he thong.
".venv\Scripts\python.exe" -m app.main --open %*
pause
