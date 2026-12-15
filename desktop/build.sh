#!/bin/bash
set -eu
export PYTHONPATH="$PWD/dist/build-tools"
export PYINSTALLER_CONFIG_DIR="$PWD/dist/cache"
.venv312/bin/python -m PyInstaller --workpath dist/work --noconfirm desktop/mac.spec
.venv312/bin/python desktop/package.py
