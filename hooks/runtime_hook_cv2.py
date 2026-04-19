# PyInstaller runtime hook — runs BEFORE any user code
# Fixes: "OpenCV loader: missing configuration file: ['config.py']"
# Also kills any accidentally spawned child processes.

import os
import sys
import multiprocessing

# CRITICAL: Must be first — kills child processes in frozen apps
multiprocessing.freeze_support()
if getattr(sys, 'frozen', False):
    if multiprocessing.current_process().name != 'MainProcess':
        sys.exit(0)
    # Suppress parallelism
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

import glob
import importlib
import importlib.util

if getattr(sys, 'frozen', False):
    bundle_dir = getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
    cv2_dir = os.path.join(bundle_dir, 'cv2')

    # Step 1: Try to create missing config files
    if os.path.isdir(cv2_dir):
        for cfg in ['config.py', 'config-3.py',
                     f'config-{sys.version_info[0]}.py',
                     f'config-{sys.version_info[0]}.{sys.version_info[1]}.py']:
            cfg_path = os.path.join(cv2_dir, cfg)
            if not os.path.exists(cfg_path):
                try:
                    with open(cfg_path, 'w') as f:
                        f.write('BINARIES_PATHS = []\n')
                except (PermissionError, OSError):
                    pass

    # Step 2: Find the actual .so/.dylib binary and pre-load it
    so_patterns = [
        os.path.join(cv2_dir, 'cv2.cpython-*.so'),
        os.path.join(cv2_dir, 'cv2.cpython-*.dylib'),
        os.path.join(cv2_dir, 'cv2*.so'),
        os.path.join(cv2_dir, 'cv2*.dylib'),
        os.path.join(cv2_dir, '**', 'cv2*.so'),
        os.path.join(cv2_dir, '**', 'cv2*.dylib'),
        os.path.join(bundle_dir, 'cv2.cpython-*.so'),
        os.path.join(bundle_dir, 'cv2.cpython-*.dylib'),
    ]

    _so_path = None
    for pat in so_patterns:
        matches = glob.glob(pat, recursive=True)
        if matches:
            _so_path = matches[0]
            break

    if _so_path:
        try:
            spec = importlib.util.spec_from_file_location('cv2', _so_path)
            if spec and spec.loader:
                _cv2 = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(_cv2)
                sys.modules['cv2'] = _cv2
        except Exception:
            pass
