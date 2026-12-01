@echo off
chcp 65001 >nul
set "INPUT=%~dp0..\..\data\pilot_train_20.jsonl"
if not exist "%INPUT%" set "INPUT=%~dp0..\..\pilot_train_20.jsonl"
if not exist "%INPUT%" set "INPUT=%~dp0pilot_train_20.jsonl"
python "%~dp0run_c_experiment_v3.py" --input "%INPUT%" --output "%~dp0pilot_20_results_v3.jsonl" --shard pilot
exit /b %errorlevel%
