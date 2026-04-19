# PyInstaller hook for OpenCV
# Fixes: "recursion is detected during loading of cv2 binary extensions"

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

hiddenimports = collect_submodules('cv2')
datas = collect_data_files('cv2')
binaries = collect_dynamic_libs('cv2')
