#!/usr/bin/env python3
"""old name of tools/sim_batch.py (kept so running scripts and old notes keep working)"""
import os
import sys

os.execv(sys.executable, [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_batch.py"), *sys.argv[1:]])
