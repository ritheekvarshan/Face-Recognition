@echo off
title FaceAttend AI System Launcher
echo ========================================================
echo        STARTING FACEATTEND AI SYSTEM MANAGEMENT
echo ========================================================
echo.
echo [1/3] Checking SQLite Database...
if not exist attendance.db (
    echo Database not found. Initializing database schema...
    python -c "import database; database.init_db()"
)

echo [2/3] Launching Web Browser in 3 seconds...
:: Launches a delayed command to open the browser once the Streamlit server finishes booting
start "" cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8501"

echo [3/3] Starting Streamlit Application Server...
echo.
echo Press Ctrl+C in this window to stop the server.
echo.
python -m streamlit run app.py
pause
