"""
Locate OpenCV haarcascade XML files.

Works in normal Python, PyInstaller bundles, and when cv2.data is unavailable.
"""

import os
import sys
import glob


def _find_haarcascade_dir():
    """Find the directory containing haarcascade XML files."""

    # Method 1: cv2.data.haarcascades (normal install)
    try:
        import cv2
        if hasattr(cv2, 'data') and hasattr(cv2.data, 'haarcascades'):
            path = cv2.data.haarcascades
            if os.path.isdir(path):
                return path
    except Exception:
        pass

    # Method 2: Search in PyInstaller bundle
    if getattr(sys, 'frozen', False):
        bundle_dir = getattr(sys, '_MEIPASS', os.path.dirname(sys.executable))
        for pattern in [
            os.path.join(bundle_dir, 'cv2', 'data'),
            os.path.join(bundle_dir, 'cv2', 'data', ''),
            os.path.join(bundle_dir, 'data'),
            os.path.join(bundle_dir, 'share', 'opencv4', 'haarcascades'),
            os.path.join(bundle_dir, 'share', 'OpenCV', 'haarcascades'),
        ]:
            if os.path.isdir(pattern):
                return pattern + ('' if pattern.endswith(os.sep) else os.sep)

        # Search recursively for the XML file
        matches = glob.glob(
            os.path.join(bundle_dir, '**', 'haarcascade_frontalface_default.xml'),
            recursive=True
        )
        if matches:
            return os.path.dirname(matches[0]) + os.sep

    # Method 3: Common system locations
    for candidate in [
        '/usr/local/share/opencv4/haarcascades/',
        '/usr/share/opencv4/haarcascades/',
        '/usr/local/share/OpenCV/haarcascades/',
        '/opt/homebrew/share/opencv4/haarcascades/',
    ]:
        if os.path.isdir(candidate):
            return candidate

    # Method 4: Find via cv2 package location
    try:
        import cv2
        cv2_dir = os.path.dirname(os.path.abspath(cv2.__file__))
        for sub in ['data', os.path.join('data', '')]:
            candidate = os.path.join(cv2_dir, sub)
            if os.path.isdir(candidate):
                return candidate + ('' if candidate.endswith(os.sep) else os.sep)
    except Exception:
        pass

    return ''


# Cache the result
_HAARCASCADE_DIR = None


def get_haarcascade_path(filename):
    """Get the full path to a haarcascade XML file.

    Args:
        filename: e.g. 'haarcascade_frontalface_default.xml'

    Returns:
        Full path string
    """
    global _HAARCASCADE_DIR
    if _HAARCASCADE_DIR is None:
        _HAARCASCADE_DIR = _find_haarcascade_dir()
    return os.path.join(_HAARCASCADE_DIR, filename)
