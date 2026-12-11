@echo off
rem Build MountBoxViewer.exe (single file) next to this script
cd /d "%~dp0"
python -m PyInstaller --noconfirm --onefile --windowed --name MountBoxViewer --distpath . --workpath build --specpath build ^
  --exclude-module cv2 --exclude-module numpy --exclude-module pandas --exclude-module torch --exclude-module ultralytics ^
  --exclude-module matplotlib --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtQml --exclude-module PySide6.QtQuick ^
  mount_box_viewer.py
