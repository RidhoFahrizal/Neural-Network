@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  Hotel Booking ML Analytics - Streamlit App
echo ============================================

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python tidak ditemukan di PATH. Silakan install Python 3.10+ terlebih dahulu.
    pause
    exit /b 1
)

echo [1/2] Memeriksa dan menginstall dependency dari requirements.txt...
python -m pip install -q -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Gagal menginstall dependency.
    pause
    exit /b 1
)

echo [2/2] Menjalankan Streamlit Dashboard di http://localhost:8501 ...
python -m streamlit run app.py --server.port 8501
endlocal
