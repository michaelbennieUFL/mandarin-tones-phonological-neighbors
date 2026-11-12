#!/usr/bin/env python3
"""Independent Adam entrypoint; reads the same config.yaml."""
try:
    from .run import main
except ImportError:  # direct execution
    from tone_f0_optimizer.run import main
if __name__ == "__main__":
    main("adam")
