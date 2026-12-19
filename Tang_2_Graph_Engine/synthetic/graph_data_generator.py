"""Compatibility entry point; Task 2A owns synthetic graph generation."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Tang_2_Graph_Engine.Task_2A.synthetic.graph_data_generator import *  # noqa: F403
from Tang_2_Graph_Engine.Task_2A.synthetic.graph_data_generator import main

if __name__ == "__main__":
    main()
