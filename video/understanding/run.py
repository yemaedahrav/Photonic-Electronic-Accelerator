import sys
from pathlib import Path

import main

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from inference_data import run_inference

run_inference(main)
