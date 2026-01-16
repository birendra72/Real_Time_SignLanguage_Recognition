@echo off
REM Quick Start Script for ASL Recognition System
REM This script sets up the environment and helps you get started

echo ================================================
echo ASL Recognition System - Quick Start
echo ================================================
echo.

REM Check Python installation
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher
    pause
    exit /b 1
)

echo [1/5] Checking Python installation... OK
echo.

REM Create virtual environment if it doesn't exist
if not exist "venv\" (
    echo [2/5] Creating virtual environment...
    python -m venv venv
    echo Virtual environment created successfully
) else (
    echo [2/5] Virtual environment already exists... OK
)
echo.

REM Activate virtual environment
echo [3/5] Activating virtual environment...
call venv\Scripts\activate.bat
echo.

REM Install dependencies
echo [4/5] Installing dependencies...
echo This may take a few minutes...
pip install -r requirements.txt
echo.

REM Check dataset
echo [5/5] Checking dataset...
if not exist "data\raw\asl_dataset\" (
    echo.
    echo ==============================================
    echo IMPORTANT: Dataset Not Found!
    echo ==============================================
    echo.
    echo Please download an ASL alphabet dataset and place it in:
    echo   data\raw\asl_dataset\
    echo.
    echo Recommended datasets:
    echo   1. Kaggle ASL Alphabet: https://www.kaggle.com/datasets/grassknoted/asl-alphabet
    echo   2. Sign Language MNIST: https://www.kaggle.com/datamunge/sign-language-mnist
    echo.
    echo Dataset structure should be:
    echo   data\raw\asl_dataset\
    echo     A\
    echo       image1.jpg
    echo       image2.jpg
    echo       ...
    echo     B\
    echo       ...
    echo     ...
    echo     Z\
    echo.
) else (
    echo Dataset found... OK
)
echo.

echo ================================================
echo Setup Complete!
echo ================================================
echo.
echo Next steps:
echo.
echo 1. Download dataset (if not done): Place in data\raw\asl_dataset\
echo 2. Train model: python src\training\train.py
echo 3. Run application: python main.py
echo.
echo For help, see README.md
echo ================================================
echo.

pause
