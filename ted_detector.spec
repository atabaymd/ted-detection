# -*- mode: python ; coding: utf-8 -*-
"""
TED Detector — PyInstaller spec file.

Usage:
    pyinstaller ted_detector.spec
"""

import os
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_submodules, collect_data_files, collect_dynamic_libs

block_cipher = None

# Collect all needed packages
torch_datas, torch_bins, torch_imports = collect_all('torch')
tv_datas, tv_bins, tv_imports = collect_all('torchvision')
fa_datas, fa_bins, fa_imports = collect_all('face_alignment')

# OpenCV — collect submodules to avoid recursive import
cv2_imports = collect_submodules('cv2')
cv2_datas = collect_data_files('cv2')
cv2_bins = collect_dynamic_libs('cv2')

# Explicitly find haarcascade XML files
import cv2 as _cv2
_cv2_dir = os.path.dirname(os.path.abspath(_cv2.__file__))
_haar_dir = os.path.join(_cv2_dir, 'data')
if os.path.isdir(_haar_dir):
    cv2_datas += [(os.path.join(_haar_dir, f), os.path.join('cv2', 'data'))
                  for f in os.listdir(_haar_dir) if f.endswith('.xml')]

a = Analysis(
    ['gui_app.py'],
    pathex=['.'],
    binaries=torch_bins + tv_bins + fa_bins + cv2_bins,
    datas=[
        ('ted_config.py', '.'),
        ('cv2_import.py', '.'),
        ('hooks', 'hooks'),
        ('models', 'models'),
        ('data', 'data'),
        ('training', 'training'),
        ('inference', 'inference'),
        ('utils', 'utils'),
        ('assets', 'assets'),
    ] + torch_datas + tv_datas + fa_datas + cv2_datas,
    hiddenimports=[
        'torch', 'torchvision', 'torchvision.models', 'torchvision.models.resnet',
        'torchvision.transforms', 'torchvision.transforms.functional',
        'sklearn', 'sklearn.model_selection', 'sklearn.metrics',
        'PIL', 'PIL.Image', 'PIL.ImageTk', 'PIL._tkinter_finder',
        'cv2',
        'cv2.cv2',
        'cv2_import',
        'scipy', 'scipy.stats', 'scipy.special',
        'tqdm', 'seaborn', 'numpy', 'numpy._core', 'numpy._core.multiarray',
        'face_alignment', 'face_alignment.detection', 'face_alignment.detection.sfd',
    ] + torch_imports + tv_imports + fa_imports + cv2_imports,
    hookspath=['hooks'],
    hooksconfig={},
    runtime_hooks=['hooks/runtime_hook_cv2.py'],
    excludes=[
        'matplotlib.backends.backend_pdf',
        'matplotlib.backends.backend_pgf',
        'matplotlib.backends.backend_ps',
        'matplotlib.backends.backend_svg',
        'matplotlib.backends.backend_webagg',
        'matplotlib.backends.backend_nbagg',
        'IPython', 'jupyter', 'notebook',
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='TED Detector',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=True,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='TED Detector',
)

# macOS .app bundle
app = BUNDLE(
    coll,
    name='TED Detector.app',
    icon='assets/icon.icns' if os.path.exists('assets/icon.icns') else None,
    bundle_identifier='com.ted-detector.app',
    info_plist={
        'CFBundleName': 'TED Detector',
        'CFBundleDisplayName': 'TED Detector',
        'CFBundleVersion': '2.3.0',
        'CFBundleShortVersionString': '2.3.0',
        'NSHighResolutionCapable': True,
        'LSMinimumSystemVersion': '10.15',
    },
)
