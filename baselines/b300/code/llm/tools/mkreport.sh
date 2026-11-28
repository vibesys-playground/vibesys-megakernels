#!/bin/sh
cd /root/bl/llm && { cat tools/report_header.md; python3 tools/report.py; } > REPORT.md
