@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo Zero-shot-CoT v3 - C shard, 50 questions
echo ============================================
set "INPUT=%~dp0..\..\data\C_test_50.jsonl"
if not exist "%INPUT%" set "INPUT=%~dp0..\..\C_test_50.jsonl"
if not exist "%INPUT%" set "INPUT=%~dp0C_test_50.jsonl"
python "%~dp0run_c_experiment_v3.py" --input "%INPUT%" --output "%~dp0C_test_50_results_v3.jsonl" --shard C
if errorlevel 1 (
  echo.
  echo Run failed. Read the error above.
  pause
  exit /b 1
)
echo.
echo C shard run finished. Check the summary CSV and candidate cases Markdown.
pause
