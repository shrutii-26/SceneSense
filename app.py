"""
SceneSense — Root Entry Point
Run this file from the project root:
    python app.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from ui.gradio_app import demo

if __name__ == "__main__":
    demo.launch()
