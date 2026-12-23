"""Convert each trusted image archive in this directory into visualizations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from npz_visualization import convert_directory


if __name__ == "__main__":
    convert_directory(Path(__file__).resolve().parent, "image")
