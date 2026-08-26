@echo off
REM Double-click this to stop the Smart Inventory Scanner server and free up the port.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0ml\scripts\stop_server.ps1"
pause
