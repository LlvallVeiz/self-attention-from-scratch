"""Run the full demo: gradient check + retrieval training + heatmap.

Usage:  python3 examples/demo.py
The captured output of a real run lives in examples/output.txt.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from attention_lab.cli import cmd_demo

if __name__ == "__main__":
    cmd_demo()
