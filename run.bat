@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call ".venv\Scripts\activate.bat"
) else (
    echo Virtual environment .venv not found. Using current Python environment...
)

python -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [ERROR] Required packages such as streamlit are not installed in this Python environment.
    echo Please set up a Python 3.12 virtual environment and install dependencies:
    echo   py -3.12 -m venv .venv
    echo   .venv\Scripts\activate
    echo   pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo Launching Exoplanet Detection ^& Physical Characterization Dashboard...
python -m streamlit run app.py
pause
