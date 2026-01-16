"""
Main Application Entry Point

Launch the ASL Recognition desktop application.

Usage:
    python main.py
"""

import sys
import os

# Add src to path
sys.path.append(os.path.dirname(__file__))

from src.ui.main_window import main

if __name__ == "__main__":
    main()
