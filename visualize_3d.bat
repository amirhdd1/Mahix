@echo off
setlocal
cd /d "%~dp0"
python visualize_3d.py %*
