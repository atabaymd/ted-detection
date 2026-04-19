#!/bin/bash
# ═══════════════════════════════════════════════════════════
#  Build TED Detector as a standalone macOS .app + .dmg
# ═══════════════════════════════════════════════════════════
#
#  Usage:
#    chmod +x build_app.sh
#    ./build_app.sh
#
#  Output:
#    dist/TED Detector.app     — the runnable application
#    dist/TED_Detector.dmg     — distributable disk image
#
# ═══════════════════════════════════════════════════════════

set -e

APP_NAME="TED Detector"
BUNDLE_ID="com.ted-detector.app"
VERSION="2.3.0"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║     Building $APP_NAME v$VERSION              ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# ─── Step 1: Check dependencies ──────────────────────────

echo "🔍 Checking dependencies..."

PYTHON=$(which python3 || which python)
if [ -z "$PYTHON" ]; then
    echo "❌ Python 3 not found."
    exit 1
fi
echo "   Python: $($PYTHON --version)"

# Install build tools
echo "📦 Installing build tools..."
pip3 install pyinstaller pillow --quiet --break-system-packages 2>/dev/null || \
pip3 install pyinstaller pillow --quiet

# Verify core dependencies are available
$PYTHON -c "import torch; print(f'   PyTorch: {torch.__version__}')"
$PYTHON -c "import torchvision; print(f'   Torchvision: {torchvision.__version__}')"
$PYTHON -c "import cv2; print(f'   OpenCV: {cv2.__version__}')"
$PYTHON -c "import sklearn; print(f'   Scikit-learn: {sklearn.__version__}')"
$PYTHON -c "import PIL; print(f'   Pillow: {PIL.__version__}')"

echo ""

# ─── Step 2: Create icon ─────────────────────────────────

echo "🎨 Creating app icon..."
mkdir -p assets

$PYTHON - <<'ICON_SCRIPT'
import os, sys
from pathlib import Path

try:
    from PIL import Image, ImageDraw

    size = 1024
    img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Background
    margin = 40
    draw.rounded_rectangle(
        [margin, margin, size-margin, size-margin],
        radius=200, fill=(15, 23, 42, 255)
    )

    cx, cy = size//2, size//2 - 30
    ew, eh = 300, 160

    # Sclera
    draw.ellipse([cx-ew, cy-eh, cx+ew, cy+eh], fill=(248, 249, 250, 240))

    # Iris
    ir = 130
    draw.ellipse([cx-ir, cy-ir, cx+ir, cy+ir], fill=(41, 128, 185, 255))

    # Pupil
    pr = 55
    draw.ellipse([cx-pr, cy-pr, cx+pr, cy+pr], fill=(11, 26, 46, 255))

    # Reflection
    rr = 18
    rx, ry = cx - 25, cy - 25
    draw.ellipse([rx-rr, ry-rr, rx+rr, ry+rr], fill=(255, 255, 255, 220))

    # Red scan lines
    lc = (231, 76, 60, 180)
    for yo in [-100, 100]:
        draw.line([(cx-ew-40, cy+yo), (cx-ew+80, cy+yo)], fill=lc, width=4)
        draw.line([(cx+ew-80, cy+yo), (cx+ew+40, cy+yo)], fill=lc, width=4)

    # Corners
    bw, bl = 4, 50
    for i, (bx, by) in enumerate([
        (cx-ew-20, cy-eh-20), (cx+ew+20, cy-eh-20),
        (cx-ew-20, cy+eh+20), (cx+ew+20, cy+eh+20)]):
        dx = 1 if i % 2 == 0 else -1
        dy = 1 if i < 2 else -1
        draw.line([(bx, by), (bx+dx*bl, by)], fill=lc, width=bw)
        draw.line([(bx, by), (bx, by+dy*bl)], fill=lc, width=bw)

    # Label bar
    ly = size - margin - 140
    draw.rounded_rectangle(
        [size//2-200, ly, size//2+200, ly+70],
        radius=35, fill=(231, 76, 60, 230)
    )

    # Save PNG
    img.save('assets/icon.png', 'PNG')
    print("   ✓ icon.png created")

    # Create .iconset for macOS
    iconset = Path('assets/TED_Detector.iconset')
    iconset.mkdir(parents=True, exist_ok=True)

    for s in [16, 32, 64, 128, 256, 512, 1024]:
        resized = img.resize((s, s), Image.LANCZOS)
        resized.save(str(iconset / f'icon_{s}x{s}.png'))
        if s <= 512:
            r2x = img.resize((s*2, s*2), Image.LANCZOS)
            r2x.save(str(iconset / f'icon_{s}x{s}@2x.png'))

    if os.system(f'iconutil -c icns {iconset} -o assets/icon.icns 2>/dev/null') == 0:
        print("   ✓ icon.icns created")
    else:
        print("   ⚠ iconutil unavailable, using PNG")

except Exception as e:
    print(f"   ⚠ Icon skipped: {e}")
ICON_SCRIPT

# Determine icon
ICON_ARG=""
if [ -f "assets/icon.icns" ]; then
    ICON_ARG="--icon=assets/icon.icns"
elif [ -f "assets/icon.png" ]; then
    ICON_ARG="--icon=assets/icon.png"
fi

echo ""

# ─── Step 3: Pre-download model weights ──────────────────

echo "📥 Pre-caching ResNet-50 weights..."
$PYTHON -c "
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import torchvision.models as models
m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
print('   ✓ ResNet-50 weights cached')
"

echo ""

# ─── Step 4: Build with PyInstaller ──────────────────────

echo "🔨 Building application..."
echo "   This may take 5-10 minutes..."
echo ""

# Clean previous builds
rm -rf build dist

# Fix: use opencv-python-headless to avoid bootstrap recursion
echo "   Fixing OpenCV for bundling..."
pip3 uninstall opencv-python opencv-contrib-python -y --break-system-packages 2>/dev/null || \
pip3 uninstall opencv-python opencv-contrib-python -y 2>/dev/null || true
pip3 install opencv-python-headless --quiet --force-reinstall --break-system-packages 2>/dev/null || \
pip3 install opencv-python-headless --quiet --force-reinstall 2>/dev/null || true

# Verify it's headless
echo "   Verifying OpenCV..."
$PYTHON -c "
import cv2, os
pkg_dir = os.path.dirname(cv2.__file__)
configs = [f for f in os.listdir(pkg_dir) if f.startswith('config')]
print(f'   cv2 version: {cv2.__version__}')
print(f'   cv2 path: {pkg_dir}')
print(f'   config files: {configs}')
"

# Build using spec file (more reliable than CLI args)
pyinstaller \
    --noconfirm \
    --clean \
    ted_detector.spec \
    2>&1 | tail -20

# ─── Step 4b: Post-build — inject cv2 config files ──────

echo ""
echo "🔧 Patching OpenCV in bundle..."

# Find the cv2 directory inside the built app
CV2_BUNDLE=""
for candidate in \
    "dist/TED Detector.app/Contents/Frameworks/cv2" \
    "dist/TED Detector.app/Contents/MacOS/cv2" \
    "dist/TED Detector.app/Contents/Resources/cv2" \
    "dist/TED Detector/cv2"; do
    if [ -d "$candidate" ]; then
        CV2_BUNDLE="$candidate"
        break
    fi
done

if [ -n "$CV2_BUNDLE" ]; then
    echo "   Found cv2 at: $CV2_BUNDLE"

    # Copy config files from system cv2 into bundle
    SYS_CV2=$($PYTHON -c "import cv2, os; print(os.path.dirname(cv2.__file__))")
    for cfg in config.py config-3.py config-3.*.py; do
        for src in "$SYS_CV2"/$cfg; do
            if [ -f "$src" ]; then
                cp "$src" "$CV2_BUNDLE/"
                echo "   ✓ Copied $(basename $src)"
            fi
        done
    done

    # If still no config.py, create a minimal stub
    if [ ! -f "$CV2_BUNDLE/config.py" ]; then
        echo "BINARIES_PATHS = []" > "$CV2_BUNDLE/config.py"
        echo "   ✓ Created stub config.py"
    fi
    if [ ! -f "$CV2_BUNDLE/config-3.py" ]; then
        echo "BINARIES_PATHS = []" > "$CV2_BUNDLE/config-3.py"
        echo "   ✓ Created stub config-3.py"
    fi
else
    echo "   ⚠ Could not find cv2 in bundle — searching..."
    find dist -name "cv2" -type d 2>/dev/null
fi

echo ""

# ─── Step 5: Verify build ────────────────────────────────

if [ ! -d "dist/TED Detector.app" ]; then
    # PyInstaller might create a folder instead of .app on some configs
    if [ -d "dist/TED Detector" ]; then
        echo "⚠ Built as folder, not .app. Creating launcher..."

        # Create a wrapper .app manually
        APP_DIR="dist/TED Detector.app/Contents/MacOS"
        mkdir -p "$APP_DIR"
        mkdir -p "dist/TED Detector.app/Contents/Resources"

        # Move built files into .app structure
        mv "dist/TED Detector"/* "$APP_DIR/" 2>/dev/null || true

        # Create Info.plist
        cat > "dist/TED Detector.app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>TED Detector</string>
    <key>CFBundleDisplayName</key>
    <string>TED Detector</string>
    <key>CFBundleIdentifier</key>
    <string>$BUNDLE_ID</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleExecutable</key>
    <string>TED Detector</string>
    <key>CFBundleIconFile</key>
    <string>icon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>LSMinimumSystemVersion</key>
    <string>10.15</string>
</dict>
</plist>
PLIST

        # Copy icon if available
        if [ -f "assets/icon.icns" ]; then
            cp assets/icon.icns "dist/TED Detector.app/Contents/Resources/icon.icns"
        fi

        rmdir "dist/TED Detector" 2>/dev/null || true
    fi
fi

# ─── Step 6: Check size ──────────────────────────────────

echo "📊 Build size:"
du -sh "dist/TED Detector.app" 2>/dev/null || du -sh dist/

echo ""

# ─── Step 7: Create DMG (optional) ───────────────────────

echo "💿 Creating distributable DMG..."

DMG_NAME="TED_Detector_v${VERSION}"
DMG_DIR="dist/dmg_staging"
DMG_PATH="dist/${DMG_NAME}.dmg"

rm -rf "$DMG_DIR" "$DMG_PATH"
mkdir -p "$DMG_DIR"

# Copy app
cp -R "dist/TED Detector.app" "$DMG_DIR/"

# Create a symlink to Applications for drag-install
ln -s /Applications "$DMG_DIR/Applications"

# Create README
cat > "$DMG_DIR/README.txt" <<'README'
TED Detector — Thyroid Eye Disease Detection & Severity Grading
═══════════════════════════════════════════════════════════════

INSTALLATION:
  Drag "TED Detector.app" into the Applications folder.

FIRST LAUNCH:
  macOS may block the app because it's unsigned.
  Right-click → Open → Click "Open" in the dialog.

  Or run in Terminal:
    xattr -cr /Applications/TED\ Detector.app

USAGE:
  1. Dataset Setup — Select Normal and TED photo folders
  2. Train Model  — Train with cross-validation
  3. Predict      — Analyze individual photos
  4. Batch        — Process entire folders

For research use only. Not a medical device.
README

# Create DMG
if command -v hdiutil &> /dev/null; then
    hdiutil create \
        -volname "$APP_NAME" \
        -srcfolder "$DMG_DIR" \
        -ov \
        -format UDZO \
        "$DMG_PATH" \
        2>/dev/null

    if [ -f "$DMG_PATH" ]; then
        echo "   ✓ DMG created: $DMG_PATH"
        echo "   Size: $(du -sh "$DMG_PATH" | cut -f1)"
    fi
else
    echo "   ⚠ hdiutil not available, skipping DMG"
fi

rm -rf "$DMG_DIR"

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║   ✅ BUILD COMPLETE                              ║"
echo "║                                                  ║"
echo "║   App: dist/TED Detector.app                     ║"
echo "║   DMG: dist/${DMG_NAME}.dmg          ║"
echo "║                                                  ║"
echo "║   To run:                                        ║"
echo "║     open \"dist/TED Detector.app\"                 ║"
echo "║                                                  ║"
echo "║   To install:                                    ║"
echo "║     cp -r \"dist/TED Detector.app\" /Applications/ ║"
echo "║                                                  ║"
echo "║   To share:                                      ║"
echo "║     Send dist/${DMG_NAME}.dmg        ║"
echo "║                                                  ║"
echo "║   ⚠ Note: Recipients need to right-click → Open  ║"
echo "║     on first launch (unsigned app).              ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

# Restore full opencv (headless was installed for bundling)
echo "🔄 Restoring opencv-python (full version)..."
pip3 install opencv-python --quiet --force-reinstall --break-system-packages 2>/dev/null || \
pip3 install opencv-python --quiet --force-reinstall 2>/dev/null || true
echo "   Done."
