#!/usr/bin/env python3
"""Start the F9P turbine test logger: a window by default, or `--headless` from a terminal (see --help)."""
import sys

from turbine_gnss.headless import main

if __name__ == "__main__":
    sys.exit(main())
