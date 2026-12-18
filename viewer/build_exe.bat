@echo off
rem Build MountBoxViewer.exe (single file) next to this script.
rem Needs mounting_model.onnx in this folder (python export_onnx.py); it is bundled into the exe for the D (detect) button.
cd /d "%~dp0"
if not exist mounting_model.onnx (echo mounting_model.onnx not found - run: python export_onnx.py & exit /b 1)
python -m PyInstaller --noconfirm --onefile --windowed --name MountBoxViewer --distpath . --workpath build --specpath build ^
  --add-data "%~dp0mounting_model.onnx;." ^
  --exclude-module cv2 --exclude-module pandas --exclude-module torch --exclude-module ultralytics --exclude-module matplotlib ^
  --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtQml --exclude-module PySide6.QtQuick ^
  --exclude-module PySide6.Qt3DCore --exclude-module PySide6.QtMultimedia ^
  mount_box_viewer.py
