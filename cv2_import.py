"""
cv2 import wrapper — handles PyInstaller's broken OpenCV bootstrap.

Usage: Replace `import cv2` with `from cv2_import import cv2` everywhere.

The problem: PyInstaller bundles cv2 but cv2's __init__.py bootstrap()
can't find its own config.py/config-3.py inside the frozen bundle.

The fix: Try normal import first. If bootstrap fails, import the binary
extension (cv2.cv2 or cv2.python-3.x) directly — this is what the
bootstrap was trying to do anyway.
"""

import sys
import importlib

try:
    import cv2
except ImportError:
    cv2 = None

    # Method 1: Import the binary extension directly
    _candidates = [
        'cv2.cv2',
        f'cv2.python-{sys.version_info[0]}.{sys.version_info[1]}',
        f'cv2.python-{sys.version_info[0]}',
    ]

    for mod_name in _candidates:
        try:
            cv2 = importlib.import_module(mod_name)
            # Patch it so it looks like normal cv2
            sys.modules['cv2'] = cv2
            break
        except ImportError:
            continue

    if cv2 is None:
        raise ImportError(
            "Could not import cv2 by any method. "
            "Try: pip install opencv-python-headless"
        )
