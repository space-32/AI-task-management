@echo off
echo Running tests for report generation functionality...

python -m unittest tests/test_report.py

echo Tests complete.
pause
