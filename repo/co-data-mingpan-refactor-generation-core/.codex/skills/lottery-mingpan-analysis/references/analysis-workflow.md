# Analysis Workflow

1. Normalize rows chronologically by numeric `period`.
2. Split history and target:
   - prediction target is the last predict row when `numbers` is empty;
   - validation for any period uses only prior records.
3. Check repository readiness first:
   - `python scripts/doctor.py`
   - verify three-line archive freshness and codex Stage2 inputs.
4. Build or inspect current reports:
   - `python -m co_data_mingpan.cli daily --game keno8`
   - `python -m co_data_mingpan.cli backtest --game keno8 --window 40`
5. Compare primary three-line output against `archive_three_line_report`.
6. Treat residual as experimental unless full native 20-source parity has been implemented.
7. For theory changes, convert ideas to tags first and validate tail lift before changing scoring.

Do not include target issue outcomes in its own history. Do not silently skip missing archive, chart, or codex inputs.
