@echo off
REM Double-click this to start the Smart Inventory Scanner server.
REM It runs in the background -- this window will print the URLs to use, then close.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ml\scripts\run_server.ps1"
pause
