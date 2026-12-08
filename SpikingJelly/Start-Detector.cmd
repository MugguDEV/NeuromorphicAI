@echo off
cd /d "%~dp0"
SpikingNeuralNetwork\.venv\Scripts\python.exe detector.py
if errorlevel 1 pause
