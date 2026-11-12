#!/usr/bin/env python3
"""Independent global-search entrypoint; reads the same config.yaml."""
try:
    from .run import main
except ImportError:  # direct execution: python tone_f0_optimizer/run_global.py
    from tone_f0_optimizer.run import main
if __name__ == "__main__":
    main("global")
