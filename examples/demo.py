# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Abu Samet Ibna Haque
"""Synthetic occlusion demo: python3 examples/demo.py"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from northpose_tracker import run_demo

if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
