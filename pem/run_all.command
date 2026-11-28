#!/bin/bash
# macOS: double-click to run all the cases (caffeinate keeps the Mac awake)
cd "$(dirname "$0")"
caffeinate -i python3 run_all.py "$@"
read -p "Done. Press Enter to close"
