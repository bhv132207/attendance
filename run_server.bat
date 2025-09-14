@echo off
echo Starting PSNA Attendance System...
echo.

REM Check Python 3.10 installation
C:\Users\shrir\AppData\Local\Programs\Python\Python310\python.exe --version
if %errorlevel% neq 0 (
    echo Python 3.10 not found. Please install Python 3.10.
    pause
    exit /b 1
)

echo Using Python 3.10...
echo.

REM Navigate to backend directory
cd /d "c:\Users\shrir\OneDrive\Documents\Attendance Mobile\backend"

REM Run the Flask server with Python 3.10
C:\Users\shrir\AppData\Local\Programs\Python\Python310\python.exe app.py

pause