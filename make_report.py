#!/usr/bin/env python3
"""Combine the footprint and reference logs into the test report.

With no arguments this opens a small window to pick the files. From a terminal:
    python make_report.py --footprint A.ubx --reference B.ubx --site site.json --out report
"""
from turbine_gnss.report_gui import main

if __name__ == "__main__":
    main()
