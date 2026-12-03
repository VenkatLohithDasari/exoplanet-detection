@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call ".venv\Scripts\activate.bat"
) else (
    echo Virtual environment .venv not found. Using current Python environment...
)

echo Launching Exoplanet Detection & Physical Characterization Dashboard...
python -m streamlit run app.py
pause
