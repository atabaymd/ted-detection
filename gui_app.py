#!/usr/bin/env python3
"""
TED Detector v2.3 — Standalone GUI Application.
Thyroid Eye Disease detection and severity grading from facial photographs.
"""

# ═══════════════════════════════════════════════════════════════
# BOOTSTRAP — must run before ANY other imports
# ═══════════════════════════════════════════════════════════════

import os, sys, multiprocessing

# ── Required for PyInstaller frozen builds ──
multiprocessing.freeze_support()

# ── CRITICAL: Kill child/worker processes IMMEDIATELY ──
# On macOS the default start method is 'spawn', which re-executes
# this entire script in child processes (e.g. when face_alignment/
# PyTorch DataLoader create workers).  Without this guard the child
# process falls through to main() and opens a duplicate GUI window.
# This must be UNCONDITIONAL — it protects both frozen and source runs.
if multiprocessing.current_process().name != 'MainProcess':
    sys.exit(0)

# ── Extra guard: environment variable singleton ──
# Catches edge cases where a subprocess is spawned via os.fork/subprocess
# rather than multiprocessing (process name would be 'MainProcess').
if os.environ.get('_TED_GUI_RUNNING') == '1':
    sys.exit(0)
os.environ['_TED_GUI_RUNNING'] = '1'

IS_FROZEN = getattr(sys, 'frozen', False)
BUNDLE_DIR = getattr(sys, '_MEIPASS', os.path.dirname(sys.executable)) if IS_FROZEN else None

# ── Suppress library-level parallelism (avoids thread contention) ──
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# ── Force 'spawn' start method on macOS for safety ──
try:
    multiprocessing.set_start_method('spawn', force=True)
except RuntimeError:
    pass

import ssl, importlib
ssl._create_default_https_context = ssl._create_unverified_context

if IS_FROZEN:
    # ── Fix OpenCV bootstrap in PyInstaller bundles ──
    _cv2_ok = False
    cv2_dir = os.path.join(BUNDLE_DIR, 'cv2')

    # Create missing config stubs
    if os.path.isdir(cv2_dir):
        for cfg in ('config.py', 'config-3.py',
                     f'config-{sys.version_info[0]}.{sys.version_info[1]}.py'):
            p = os.path.join(cv2_dir, cfg)
            if not os.path.exists(p):
                try:
                    open(p, 'w').write('BINARIES_PATHS = []\n')
                except OSError:
                    pass

    # Try normal import
    try:
        import cv2
        _cv2_ok = True
    except ImportError:
        for k in [k for k in sys.modules if k == 'cv2' or k.startswith('cv2.')]:
            del sys.modules[k]

    # Direct binary extension import
    if not _cv2_ok:
        for mod in ('cv2.cv2', f'cv2.python-{sys.version_info[0]}.{sys.version_info[1]}'):
            try:
                sys.modules['cv2'] = importlib.import_module(mod)
                _cv2_ok = True
                break
            except ImportError:
                for k in [k for k in sys.modules if k == 'cv2' or k.startswith('cv2.')]:
                    del sys.modules[k]

    # Find and load .so/.dylib directly
    if not _cv2_ok:
        import glob, importlib.util
        for pat in (os.path.join(cv2_dir, '**', 'cv2*.so'),
                    os.path.join(cv2_dir, '**', 'cv2*.dylib'),
                    os.path.join(BUNDLE_DIR, 'cv2*.so')):
            for so in glob.glob(pat, recursive=True):
                try:
                    spec = importlib.util.spec_from_file_location('cv2', so)
                    m = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(m)
                    sys.modules['cv2'] = m
                    _cv2_ok = True
                    break
                except Exception:
                    pass
            if _cv2_ok:
                break

# ═══════════════════════════════════════════════════════════════
# STANDARD IMPORTS
# ═══════════════════════════════════════════════════════════════

import json
import csv
import threading
import queue
import traceback
from pathlib import Path
from datetime import datetime

APP_DIR = Path(sys._MEIPASS).resolve() if IS_FROZEN else Path(__file__).parent.resolve()
sys.path.insert(0, str(APP_DIR))
os.chdir(APP_DIR)

USER_DATA_DIR = Path.home() / "Documents" / "TED_Detector"
USER_DATA_DIR.mkdir(parents=True, exist_ok=True)
PREFS_FILE = USER_DATA_DIR / ".prefs.json"

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

# ── CRITICAL: Import torch on the MAIN thread ──
# On macOS, the first `import torch` initializes Metal/MPS which interacts
# with the window server. If this happens on a background thread (e.g.
# the training worker), macOS can spawn a duplicate NSApplication / window.
# By importing here, we ensure Metal init attaches to the existing Tk app.
try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

VERSION = "2.3"

# ═══════════════════════════════════════════════════════════════
# THEME
# ═══════════════════════════════════════════════════════════════

C = {
    'bg':           '#0f172a',
    'sidebar':      '#1e293b',
    'card':         '#1e293b',
    'card_hover':   '#334155',
    'primary':      '#3b82f6',
    'primary_hover':'#2563eb',
    'success':      '#22c55e',
    'warning':      '#f59e0b',
    'danger':       '#ef4444',
    'text':         '#f1f5f9',
    'text_dim':     '#94a3b8',
    'text_muted':   '#64748b',
    'border':       '#334155',
    'input_bg':     '#0f172a',
    'healthy':      '#22c55e',
    'mild':         '#f59e0b',
    'moderate':     '#ef4444',
}

F = {
    'title':    ('Helvetica Neue', 28, 'bold'),
    'heading':  ('Helvetica Neue', 18, 'bold'),
    'subhead':  ('Helvetica Neue', 14, 'bold'),
    'body':     ('Helvetica Neue', 13),
    'body_bold':('Helvetica Neue', 13, 'bold'),
    'small':    ('Helvetica Neue', 11),
    'tiny':     ('Helvetica Neue', 10),
    'mono':     ('SF Mono', 12),
    'mono_sm':  ('SF Mono', 11),
    'icon':     ('Helvetica Neue', 20),
}

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}


def severity_color(text):
    t = text.lower()
    if 'moderate' in t or 'severe' in t:
        return C['moderate']
    if 'mild' in t:
        return C['mild']
    if 'healthy' in t or 'normal' in t:
        return C['healthy']
    return C['warning']


# ═══════════════════════════════════════════════════════════════
# PREFERENCES  (window geometry, last model path, last dataset)
# ═══════════════════════════════════════════════════════════════

def _load_prefs():
    try:
        return json.loads(PREFS_FILE.read_text())
    except Exception:
        return {}


def _save_prefs(prefs):
    try:
        PREFS_FILE.write_text(json.dumps(prefs, indent=2))
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════
# APPLICATION
# ═══════════════════════════════════════════════════════════════

class TEDDetectorApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title(f"TED Detector v{VERSION} — Thyroid Eye Disease")
        self.configure(bg=C['bg'])

        # Restore window geometry
        prefs = _load_prefs()
        geo = prefs.get('geometry', '1280x820')
        self.geometry(geo)
        self.minsize(1100, 700)

        # State
        self.model_path = tk.StringVar()
        self.data_dir = tk.StringVar(value=prefs.get('data_dir', ''))
        self.normal_dir = tk.StringVar(value=prefs.get('normal_dir', ''))
        self.ted_dir = tk.StringVar(value=prefs.get('ted_dir', ''))
        self.status_text = tk.StringVar(value="Ready")
        self.is_training = False
        self.is_training_cas = False
        self.is_training_hertel = False
        self.is_training_seg = False
        self.predictor = None
        self.msg_queue = queue.Queue()
        self._last_result = None
        self._batch_results = []  # for CSV export

        # Auto-detect last used model
        last_model = prefs.get('model_path', '')
        if last_model and Path(last_model).exists():
            self.model_path.set(last_model)
        else:
            self._auto_find_model()

        self._build_ui()
        self._poll_queue()
        self._bind_shortcuts()

        # Save prefs on close
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ──────────────────────────────────────────────────────────
    # LIFECYCLE
    # ──────────────────────────────────────────────────────────

    def _on_close(self):
        _save_prefs({
            'geometry': self.geometry(),
            'model_path': self.model_path.get(),
            'data_dir': self.data_dir.get(),
            'normal_dir': self.normal_dir.get(),
            'ted_dir': self.ted_dir.get(),
        })
        self.destroy()

    def _auto_find_model(self):
        """Look for the most recent .pth in the standard output dir."""
        model_dir = USER_DATA_DIR / "outputs" / "models"
        if model_dir.exists():
            pths = sorted(model_dir.glob("best_fold*.pth"),
                          key=lambda p: p.stat().st_mtime, reverse=True)
            if pths:
                self.model_path.set(str(pths[0]))
                self.status_text.set(f"Auto-loaded model: {pths[0].name}")

    def _bind_shortcuts(self):
        mod = 'Command' if sys.platform == 'darwin' else 'Control'
        self.bind(f'<{mod}-o>', lambda e: self._browse_model())
        self.bind(f'<{mod}-p>', lambda e: self._select_and_predict())
        self.bind(f'<{mod}-1>', lambda e: self.show_page('home'))
        self.bind(f'<{mod}-2>', lambda e: self.show_page('setup'))
        self.bind(f'<{mod}-3>', lambda e: self.show_page('train'))
        self.bind(f'<{mod}-4>', lambda e: self.show_page('train_cas'))
        self.bind(f'<{mod}-5>', lambda e: self.show_page('train_hrt'))
        self.bind(f'<{mod}-6>', lambda e: self.show_page('train_seg'))
        self.bind(f'<{mod}-7>', lambda e: self.show_page('predict'))
        self.bind(f'<{mod}-8>', lambda e: self.show_page('batch'))
        self.bind(f'<{mod}-9>', lambda e: self.show_page('sysinfo'))

    # ══════════════════════════════════════════════════════════
    # UI CONSTRUCTION
    # ══════════════════════════════════════════════════════════

    def _build_ui(self):
        self.sidebar = tk.Frame(self, bg=C['sidebar'], width=220)
        self.sidebar.pack(side='left', fill='y')
        self.sidebar.pack_propagate(False)

        self.main_frame = tk.Frame(self, bg=C['bg'])
        self.main_frame.pack(side='left', fill='both', expand=True)

        self._build_sidebar()
        self.pages = {}
        self._build_home_page()
        self._build_setup_page()
        self._build_train_page()
        self._build_train_cas_page()
        self._build_train_hertel_page()
        self._build_train_seg_page()
        self._build_predict_page()
        self._build_batch_page()
        self._build_sysinfo_page()
        self.show_page('home')

    def _build_sidebar(self):
        # Logo
        logo = tk.Frame(self.sidebar, bg=C['sidebar'])
        logo.pack(fill='x', pady=(20, 5))
        tk.Label(logo, text="👁", font=('Helvetica', 36),
                 bg=C['sidebar'], fg=C['primary']).pack()
        tk.Label(logo, text="TED Detector", font=F['heading'],
                 bg=C['sidebar'], fg=C['text']).pack()
        tk.Label(logo, text=f"v{VERSION} — Severity Grading", font=F['tiny'],
                 bg=C['sidebar'], fg=C['text_muted']).pack()

        ttk.Separator(self.sidebar, orient='horizontal').pack(fill='x', padx=15, pady=15)

        # Navigation
        self.nav_buttons = {}
        for page_id, icon, label in [
            ('home',      '🏠', 'Home'),
            ('setup',     '📁', 'Dataset Setup'),
            ('train',     '🧠', 'Train Model'),
            ('predict',   '🔍', 'Predict'),
            ('batch',     '📊', 'Batch Analysis'),
            ('train_cas', '🔬', 'CAS (Advanced)'),
            ('train_hrt', '📐', 'Hertel (Advanced)'),
            ('train_seg', '🎯', 'Segm. (Advanced)'),
            ('sysinfo',   'ℹ️', 'System Info'),
        ]:
            btn = tk.Frame(self.sidebar, bg=C['sidebar'], cursor='hand2')
            btn.pack(fill='x', padx=8, pady=2)
            inner = tk.Frame(btn, bg=C['sidebar'])
            inner.pack(fill='x', padx=8, pady=6)
            tk.Label(inner, text=icon, font=F['icon'],
                     bg=C['sidebar'], fg=C['text_dim']).pack(side='left')
            tk.Label(inner, text=f"  {label}", font=F['body'],
                     bg=C['sidebar'], fg=C['text_dim']).pack(side='left')
            for w in [btn, inner] + list(inner.winfo_children()):
                w.bind('<Button-1>', lambda e, p=page_id: self.show_page(p))
            self.nav_buttons[page_id] = (btn, inner)

        # Spacer + status
        tk.Frame(self.sidebar, bg=C['sidebar']).pack(fill='both', expand=True)
        status = tk.Frame(self.sidebar, bg=C['sidebar'])
        status.pack(fill='x', padx=15, pady=10)
        tk.Label(status, textvariable=self.status_text, font=F['tiny'],
                 bg=C['sidebar'], fg=C['text_muted'], wraplength=180).pack()

    def show_page(self, page_id):
        for pid, (btn, inner) in self.nav_buttons.items():
            active = pid == page_id
            bg = C['primary'] if active else C['sidebar']
            fg = '#ffffff' if active else C['text_dim']
            btn.configure(bg=bg)
            inner.configure(bg=bg)
            for child in inner.winfo_children():
                child.configure(bg=bg, fg=fg)

        for pid, frame in self.pages.items():
            if pid == page_id:
                frame.pack(fill='both', expand=True)
            else:
                frame.pack_forget()

    # ──────────────────────────────────────────────────────────
    # WIDGET HELPERS
    # ──────────────────────────────────────────────────────────

    def _make_page(self, page_id):
        page = tk.Frame(self.main_frame, bg=C['bg'])
        self.pages[page_id] = page
        content = tk.Frame(page, bg=C['bg'])
        content.pack(fill='both', expand=True, padx=40, pady=20)
        return page, content

    def _page_header(self, parent, title, subtitle):
        tk.Label(parent, text=title, font=F['title'],
                 bg=C['bg'], fg=C['text']).pack(anchor='w')
        tk.Label(parent, text=subtitle, font=F['body'],
                 bg=C['bg'], fg=C['text_dim']).pack(anchor='w', pady=(0, 20))

    def _card(self, parent, px=15, py=12):
        return tk.Frame(parent, bg=C['card'], padx=px, pady=py,
                        highlightbackground=C['border'], highlightthickness=1)

    def _action_button(self, parent, text, command, color=None, **kw):
        color = color or C['primary']
        return tk.Button(
            parent, text=text, font=F['body_bold'],
            bg=color, fg='white', activebackground=color, activeforeground='white',
            bd=0, padx=20, pady=10, cursor='hand2', command=command, **kw)

    def _folder_selector(self, parent, label, var, description, default=None):
        if default and not var.get():
            var.set(default)
        frame = self._card(parent)
        frame.pack(fill='x', pady=5)
        tk.Label(frame, text=label, font=F['body_bold'],
                 bg=C['card'], fg=C['text']).pack(anchor='w')
        tk.Label(frame, text=description, font=F['tiny'],
                 bg=C['card'], fg=C['text_muted']).pack(anchor='w', pady=(0, 5))
        row = tk.Frame(frame, bg=C['card'])
        row.pack(fill='x')
        tk.Entry(row, textvariable=var, font=F['mono_sm'],
                 bg=C['input_bg'], fg=C['text'], insertbackground=C['text'],
                 bd=0, highlightbackground=C['border'],
                 highlightthickness=1).pack(side='left', fill='x', expand=True, ipady=4)
        tk.Button(row, text=" Browse ", font=F['small'],
                  bg=C['border'], fg=C['text'], activebackground=C['card_hover'],
                  bd=0, padx=10, cursor='hand2',
                  command=lambda: self._browse_folder(var)).pack(side='left', padx=(8, 0))

    def _browse_folder(self, var):
        path = filedialog.askdirectory(title="Select Folder")
        if path:
            var.set(path)

    def _log_widget(self, parent, height=12):
        """Create a styled log Text widget with color tags."""
        log = tk.Text(parent, height=height, font=F['mono_sm'],
                      bg=C['input_bg'], fg=C['text'], insertbackground=C['text'],
                      bd=0, highlightbackground=C['border'], highlightthickness=1,
                      wrap='word')
        log.pack(fill='both', expand=True, pady=5)
        for tag, color in [('info', C['primary']), ('success', C['success']),
                           ('error', C['danger']), ('metric', C['warning'])]:
            log.tag_configure(tag, foreground=color)
        return log

    def _bind_click_recursive(self, widget, command):
        widget.bind('<Button-1>', lambda e: command())
        for child in widget.winfo_children():
            self._bind_click_recursive(child, command)

    # ══════════════════════════════════════════════════════════
    # HOME PAGE
    # ══════════════════════════════════════════════════════════

    def _build_home_page(self):
        _, content = self._make_page('home')

        # Scrollable canvas
        canvas = tk.Canvas(content, bg=C['bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(content, orient='vertical', command=canvas.yview)
        inner = tk.Frame(canvas, bg=C['bg'])

        inner.bind('<Configure>',
                   lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=inner, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')

        # Mouse wheel scroll
        def _on_mousewheel(event):
            delta = -1 if event.delta > 0 else 1
            canvas.yview_scroll(delta, "units")
        canvas.bind_all('<MouseWheel>', _on_mousewheel)

        # Header
        tk.Label(inner, text="Thyroid Eye Disease", font=F['title'],
                 bg=C['bg'], fg=C['text']).pack(anchor='w')
        tk.Label(inner, text="Detection & Severity Grading System", font=F['heading'],
                 bg=C['bg'], fg=C['primary']).pack(anchor='w', pady=(0, 20))

        desc = ("Automated screening tool for Graves' Orbitopathy using deep learning "
                "on facial photographs. Integrates GO detection, CAS inflammatory sign "
                "classification, Hertel exophthalmometry, and ocular segmentation.")
        tk.Label(inner, text=desc, font=F['body'], bg=C['bg'],
                 fg=C['text_dim'], wraplength=700, justify='left').pack(anchor='w', pady=(0, 20))

        # Quick-start cards
        tk.Label(inner, text="Quick Start", font=F['heading'],
                 bg=C['bg'], fg=C['text']).pack(anchor='w', pady=(0, 8))
        cards = tk.Frame(inner, bg=C['bg'])
        cards.pack(fill='x', pady=5)
        for num, title, desc, icon, target in [
            ("1", "Setup Dataset", "Select Normal and TED photo folders", "📁", 'setup'),
            ("2", "Train Model", "GO detection + bootstrap Hertel (unified)", "🧠", 'train'),
            ("3", "Predict", "Full analysis: DL + measurements + Hertel", "🔍", 'predict'),
        ]:
            card = tk.Frame(cards, bg=C['card'], padx=20, pady=15,
                            highlightbackground=C['border'], highlightthickness=1, cursor='hand2')
            card.pack(side='left', fill='both', expand=True, padx=(0, 10))
            h = tk.Frame(card, bg=C['card'])
            h.pack(fill='x')
            tk.Label(h, text=icon, font=('Helvetica', 28),
                     bg=C['card'], fg=C['primary']).pack(side='left')
            tk.Label(h, text=f"  Step {num}", font=F['tiny'],
                     bg=C['card'], fg=C['text_muted']).pack(side='left', anchor='s')
            tk.Label(card, text=title, font=F['subhead'],
                     bg=C['card'], fg=C['text']).pack(anchor='w', pady=(8, 2))
            tk.Label(card, text=desc, font=F['small'],
                     bg=C['card'], fg=C['text_dim'], wraplength=200).pack(anchor='w')
            self._bind_click_recursive(card, lambda t=target: self.show_page(t))

        # Advanced modules section
        tk.Label(inner, text="", bg=C['bg']).pack(pady=3)
        tk.Label(inner, text="Advanced Modules (require separate data)", font=F['heading'],
                 bg=C['bg'], fg=C['text']).pack(anchor='w', pady=(0, 8))
        adv_cards = tk.Frame(inner, bg=C['bg'])
        adv_cards.pack(fill='x', pady=5)
        for title, desc, icon, target in [
            ("CAS Detection", "TAOD-Net / TBRM-Net\nNeeds CAS-labelled data", "🔬", 'train_cas'),
            ("Hertel Fine-tune", "ZoeDepth dual-stream\nNeeds real Hertel readings", "📐", 'train_hrt'),
            ("Segmentation", "7-class ocular masks\nNeeds pixel annotations", "🎯", 'train_seg'),
            ("Batch Analysis", "Process many photos\nwith CSV export", "📊", 'batch'),
        ]:
            card = tk.Frame(adv_cards, bg=C['card'], padx=15, pady=12,
                            highlightbackground=C['border'], highlightthickness=1, cursor='hand2')
            card.pack(side='left', fill='both', expand=True, padx=(0, 8))
            tk.Label(card, text=icon, font=('Helvetica', 22),
                     bg=C['card'], fg=C['warning']).pack(anchor='w')
            tk.Label(card, text=title, font=F['body_bold'],
                     bg=C['card'], fg=C['text']).pack(anchor='w', pady=(5, 2))
            tk.Label(card, text=desc, font=F['tiny'],
                     bg=C['card'], fg=C['text_dim'], justify='left').pack(anchor='w')
            self._bind_click_recursive(card, lambda t=target: self.show_page(t))

        # Severity criteria info
        tk.Label(inner, text="", bg=C['bg']).pack(pady=5)
        info = self._card(inner, px=20, py=15)
        info.pack(fill='x', pady=10)
        tk.Label(info, text="Severity Grading Criteria (EUGOGO)", font=F['subhead'],
                 bg=C['card'], fg=C['text']).pack(anchor='w', pady=(0, 10))
        for label, desc, color in [
            ("🟢  Healthy", "No TED features detected", C['healthy']),
            ("🟡  Mild GO", "Lid retraction < 2mm  •  Exophthalmos < 3mm above normal", C['mild']),
            ("🔴  Moderate-Severe GO", "Lid retraction ≥ 2mm  OR  Exophthalmos ≥ 3mm  OR  Significant soft tissue", C['moderate']),
        ]:
            row = tk.Frame(info, bg=C['card'])
            row.pack(fill='x', pady=3)
            tk.Label(row, text=label, font=F['body_bold'],
                     bg=C['card'], fg=color).pack(side='left')
            tk.Label(row, text=f"    {desc}", font=F['small'],
                     bg=C['card'], fg=C['text_dim']).pack(side='left')

        # Keyboard shortcuts hint
        tk.Label(inner, text="", bg=C['bg']).pack(pady=3)
        mod = "⌘" if sys.platform == 'darwin' else "Ctrl"
        shortcut_text = (f"Shortcuts:  {mod}+1‥9 switch tabs  •  "
                         f"{mod}+O open model  •  {mod}+P predict")
        tk.Label(inner, text=shortcut_text, font=F['tiny'],
                 bg=C['bg'], fg=C['text_muted']).pack(anchor='w')

    # ══════════════════════════════════════════════════════════
    # SETUP PAGE
    # ══════════════════════════════════════════════════════════

    def _build_setup_page(self):
        _, content = self._make_page('setup')
        self._page_header(content, "Dataset Setup",
                         "Select your image folders to prepare the training dataset")

        self._folder_selector(content, "Normal / Healthy Photos", self.normal_dir,
                             "Folder containing facial photos of healthy controls")
        self._folder_selector(content, "TED / GO Patient Photos", self.ted_dir,
                             "Folder containing facial photos of TED patients")
        self._folder_selector(content, "Dataset Output Directory", self.data_dir,
                             "Where to create the organized dataset",
                             default=str(USER_DATA_DIR / "dataset"))

        btn = tk.Frame(content, bg=C['bg'])
        btn.pack(fill='x', pady=20)
        self._action_button(btn, "  ✓  Set Up Dataset  ",
                            self._run_setup).pack(side='left')

        self.setup_log = self._log_widget(content, height=10)

    def _run_setup(self):
        import shutil
        try:
            normal = self.normal_dir.get()
            ted = self.ted_dir.get()
            target = self.data_dir.get() or str(USER_DATA_DIR / "dataset")
            self.setup_log.delete('1.0', 'end')

            def log(t, tag=None):
                if tag:
                    self.setup_log.insert('end', t, tag)
                else:
                    self.setup_log.insert('end', t)
                self.setup_log.see('end')

            for label, path in [("Normal folder", normal), ("TED folder", ted)]:
                if not path or not Path(path).exists():
                    log(f"❌ {label} not found. Please select a valid folder.\n", 'error')
                    return

            log(f"Setting up dataset at: {target}\n\n", 'info')
            total = 0
            for src_dir, cls in [(normal, "Normal"), (ted, "TED")]:
                dst = Path(target) / cls
                dst.mkdir(parents=True, exist_ok=True)
                count = 0
                for f in sorted(Path(src_dir).iterdir()):
                    if f.suffix.lower() in IMAGE_EXTS:
                        shutil.copy2(str(f), str(dst / f.name))
                        count += 1
                total += count
                log(f"  ✓ {cls}: {count} images → {dst}\n", 'success')

            self.data_dir.set(target)
            log(f"\n✅ Dataset ready! Total: {total} images\n"
                f"→ Next: Go to 'Train Model' tab\n", 'success')
            self.status_text.set(f"Dataset ready: {total} images")
        except Exception as e:
            self.setup_log.insert('end', f"\n❌ Error: {e}\n{traceback.format_exc()}")

    # ══════════════════════════════════════════════════════════
    # TRAIN PAGE
    # ══════════════════════════════════════════════════════════

    def _build_train_page(self):
        _, content = self._make_page('train')
        self._page_header(content, "Train Model",
                         "Train GO detection + bootstrap Hertel exophthalmometry")

        # Parameters card
        params = self._card(content, px=20, py=15)
        params.pack(fill='x', pady=5)
        tk.Label(params, text="Training Parameters", font=F['subhead'],
                 bg=C['card'], fg=C['text']).pack(anchor='w', pady=(0, 10))

        grid = tk.Frame(params, bg=C['card'])
        grid.pack(fill='x')
        self.train_params = {}
        for key, label, default, col in [
            ('epochs', 'Epochs', '50', 0), ('batch_size', 'Batch Size', '8', 1),
            ('lr', 'Learning Rate', '1e-5', 2), ('folds', 'CV Folds', '3', 3),
        ]:
            f = tk.Frame(grid, bg=C['card'])
            f.grid(row=0, column=col, padx=10, pady=5, sticky='w')
            tk.Label(f, text=label, font=F['tiny'],
                     bg=C['card'], fg=C['text_muted']).pack(anchor='w')
            var = tk.StringVar(value=default)
            self.train_params[key] = var
            tk.Entry(f, textvariable=var, font=F['mono_sm'], width=12,
                     bg=C['input_bg'], fg=C['text'], insertbackground=C['text'],
                     bd=0, highlightbackground=C['border'], highlightthickness=1).pack(ipady=3)

        # Dataset display
        dr = tk.Frame(content, bg=C['bg'])
        dr.pack(fill='x', pady=10)
        tk.Label(dr, text="Dataset: ", font=F['body_bold'],
                 bg=C['bg'], fg=C['text']).pack(side='left')
        tk.Label(dr, textvariable=self.data_dir, font=F['mono_sm'],
                 bg=C['bg'], fg=C['primary']).pack(side='left')

        # Unified pipeline info card
        info = self._card(content, px=15, py=10)
        info.pack(fill='x', pady=(0, 10))
        tk.Label(info, text="Unified Training Pipeline", font=F['body_bold'],
                 bg=C['card'], fg=C['text']).pack(anchor='w')
        tk.Label(info,
                 text="Phase 1: GO Detection Model (ResNet-50, K-fold CV)\n"
                      "Phase 2: Bootstrap Hertel Exophthalmometry (auto, same photos)\n"
                      "\n"
                      "After training, prediction automatically runs:\n"
                      "  ✅ DL classification    ✅ Periocular measurements\n"
                      "  ✅ 2D Hertel estimation  ✅ Lid retraction grading\n"
                      "  ✅ Bootstrap Hertel DL   ✅ Safety-net overrides\n"
                      "\n"
                      "CAS and Segmentation require separate annotated data\n"
                      "(see Advanced Modules tabs).",
                 font=F['mono_sm'], bg=C['card'], fg=C['text_dim'],
                 justify='left', anchor='w').pack(anchor='w', pady=(4, 0))

        # Buttons
        btns = tk.Frame(content, bg=C['bg'])
        btns.pack(fill='x', pady=5)
        self.train_btn = self._action_button(
            btns, "  🚀  Start Training  ", self._start_training, C['success'])
        self.train_btn.pack(side='left')
        self.stop_btn = self._action_button(
            btns, "  ⏹  Stop  ", self._stop_training, C['danger'])
        self.stop_btn.configure(state='disabled')
        self.stop_btn.pack(side='left', padx=10)

        self.train_progress = ttk.Progressbar(content, mode='determinate', length=400)
        self.train_progress.pack(fill='x', pady=5)

        self.train_log = self._log_widget(content, height=15)

    def _start_training(self):
        data_dir = self.data_dir.get()
        if not data_dir or not Path(data_dir).exists():
            messagebox.showerror("Error",
                                 "Please set up a dataset first (Dataset Setup tab).")
            return

        # Validate parameters
        try:
            epochs = int(self.train_params['epochs'].get())
            bs = int(self.train_params['batch_size'].get())
            lr = float(self.train_params['lr'].get())
            folds = int(self.train_params['folds'].get())
            if epochs < 1 or bs < 1 or folds < 2 or lr <= 0:
                raise ValueError
        except (ValueError, TypeError):
            messagebox.showerror("Error", "Invalid training parameters.")
            return

        # Check for existing trained models
        model_dir = USER_DATA_DIR / "outputs" / "models"
        existing_go = sorted(model_dir.glob("best_fold*.pth"),
                             key=lambda p: p.stat().st_mtime,
                             reverse=True) if model_dir.exists() else []

        hertel_dir = USER_DATA_DIR / "outputs" / "hertel_models"
        existing_hertel = (list(hertel_dir.glob("*.pt")) +
                           list(hertel_dir.glob("*.pth"))) \
                          if hertel_dir.is_dir() else []

        if existing_go:
            best = existing_go[0]
            age_hours = (datetime.now().timestamp() - best.stat().st_mtime) / 3600
            age_str = (f"{age_hours:.0f} hours ago" if age_hours < 48
                       else f"{age_hours / 24:.0f} days ago")

            msg = (f"Found existing GO model:\n"
                   f"  {best.name}  (trained {age_str})\n"
                   f"  {len(existing_go)} fold model(s) total\n")
            if existing_hertel:
                msg += f"  + {len(existing_hertel)} Hertel model(s)\n"
            msg += (f"\nChoose an option:\n\n"
                    f"  Yes  →  Use existing models (skip training)\n"
                    f"  No   →  Retrain from scratch (overwrites)\n"
                    f"  Cancel  →  Do nothing")

            choice = messagebox.askyesnocancel("Existing Models Found", msg)

            if choice is None:
                # Cancel — do nothing
                return
            elif choice:
                # Yes — use existing model, skip training
                self.model_path.set(str(best))
                self.predictor = None  # force reload with latest models
                self.status_text.set(f"Using existing model: {best.name}")
                self.train_log.delete('1.0', 'end')
                self._log(f"Using existing trained models:\n", 'info')
                self._log(f"  GO model:  {best.name}  ({age_str})\n", 'success')
                for m in existing_go:
                    self._log(f"    {m.name}\n")
                if existing_hertel:
                    self._log(f"  Hertel models: {len(existing_hertel)}\n", 'success')
                    for m in existing_hertel:
                        self._log(f"    {m.name}\n")
                self._log(f"\n→ Ready for prediction (Predict tab).\n"
                          f"  To retrain, click Start Training again and choose 'No'.\n",
                          'info')
                self.msg_queue.put(('model_ready', str(best), None))
                return
            # else: No — fall through to retrain

        self.is_training = True
        self.train_btn.configure(state='disabled')
        self.stop_btn.configure(state='normal')
        self.train_log.delete('1.0', 'end')
        self.train_progress['value'] = 0
        threading.Thread(target=self._training_worker, daemon=True).start()

    def _stop_training(self):
        self.is_training = False
        self.status_text.set("Stopping... (finishes current epoch)")

    def _log(self, text, tag=None):
        self.msg_queue.put(('train_log', text, tag))

    def _training_worker(self):
        try:
            self._log("Initializing training pipeline...\n\n", 'info')

            if not _TORCH_AVAILABLE:
                self._log("❌ PyTorch is not installed.\n", 'error')
                self.msg_queue.put(('train_done', None, None))
                return

            from ted_config import Config
            from data.dataset import TEDDataset, create_kfold_dataloaders
            from models.tdn import build_tdn
            from training.evaluate import evaluate_model
            from utils.device import get_device
            import torch.nn as nn
            from torch.optim import Adam
            from torch.optim.lr_scheduler import CosineAnnealingLR
            import numpy as np

            config = Config()
            config.paths.data_dir = Path(self.data_dir.get())
            config.paths.output_dir = USER_DATA_DIR / "outputs"
            config.paths.model_dir = USER_DATA_DIR / "outputs" / "models"
            config.paths.heatmap_dir = USER_DATA_DIR / "outputs" / "heatmaps"
            config.paths.log_dir = USER_DATA_DIR / "outputs" / "logs"
            config.paths.report_dir = USER_DATA_DIR / "outputs" / "reports"
            config.paths.create_dirs()

            config.train.epochs = int(self.train_params['epochs'].get())
            config.train.batch_size = int(self.train_params['batch_size'].get())
            config.train.learning_rate = float(self.train_params['lr'].get())
            config.train.num_folds = int(self.train_params['folds'].get())

            device = get_device()
            self._log(f"Device: {device}\n", 'info')

            # Dataset — PLN landmark detection always uses CPU
            # (face_alignment doesn't support MPS; this also avoids
            #  Metal/thread issues on macOS)
            self._log("Loading dataset (preprocessing on CPU)...\n")
            dataset = TEDDataset(
                data_dir=self.data_dir.get(),
                train_config=config.train,
                crop_config=config.crop,
                precompute=True,
                pln_device="cpu",          # ← force CPU for face_alignment
            )
            if len(dataset) == 0:
                self._log("❌ No images found in dataset.\n", 'error')
                self.msg_queue.put(('train_done', None, None))
                return

            config.model.num_classes = dataset.num_classes
            self._log(f"✓ Dataset: {len(dataset)} images, "
                      f"{dataset.num_classes} classes\n", 'success')
            for i, name in enumerate(dataset.class_names):
                count = sum(1 for _, l in dataset.samples if l == i)
                self._log(f"  Class {i} ({name}): {count}\n")

            fold_loaders = create_kfold_dataloaders(
                dataset, config.train.num_folds,
                config.train.batch_size, config.train.seed)
            class_weights = (dataset.get_class_weights()
                             if config.train.use_class_weights else None)

            n_folds = config.train.num_folds
            n_epochs = config.train.epochs
            self._log(f"\nStarting {n_folds}-fold CV, {n_epochs} epochs\n"
                      f"{'='*50}\n\n", 'info')

            total_steps = n_folds * n_epochs
            current_step = 0
            best_metrics = []

            for fold_idx, (train_loader, val_loader) in enumerate(fold_loaders):
                if not self.is_training:
                    break

                self._log(f"━━━ FOLD {fold_idx+1}/{n_folds} ━━━\n", 'info')

                model = build_tdn(
                    pretrained=config.model.pretrained,
                    fusion_method=config.model.fusion_method,
                    hidden_dims=config.model.mlp_hidden_dims,
                    dropout_rate=config.model.dropout_rate,
                    num_classes=config.model.num_classes,
                    device=device,
                )
                optimizer = Adam(model.parameters(),
                                 lr=config.train.learning_rate,
                                 weight_decay=config.train.weight_decay)
                scheduler = CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, n_epochs - config.train.warmup_epochs),
                    eta_min=1e-7)

                w = class_weights.to(next(model.parameters()).device) if class_weights is not None else None
                criterion = nn.CrossEntropyLoss(weight=w)

                best_metric = 0.0
                patience = 0

                for epoch in range(n_epochs):
                    if not self.is_training:
                        break

                    # ── Train step ──
                    model.train()
                    # Get device from model weights (reliable on MPS threads)
                    _dev = next(model.parameters()).device
                    train_loss, n_batches = 0.0, 0
                    for batch in train_loader:
                        left = batch['left_eye'].to(_dev)
                        right = batch['pseudo_right_eye'].to(_dev)
                        labels = batch['label'].to(_dev)

                        optimizer.zero_grad()
                        _, logits = model(left, right)
                        loss = criterion(logits, labels)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        train_loss += loss.item()
                        n_batches += 1

                    avg_loss = train_loss / max(n_batches, 1)

                    # ── Validation ──
                    val_metrics = evaluate_model(
                        model, val_loader, device, config.model.num_classes)

                    if epoch >= config.train.warmup_epochs:
                        scheduler.step()

                    primary = val_metrics.get('macro_auc',
                                              val_metrics.get('auc', 0))
                    current_step += 1
                    pct = (current_step / total_steps) * 100
                    self.msg_queue.put(('progress', pct, None))

                    # Log every 5 epochs + first + last
                    if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == n_epochs - 1:
                        self._log(
                            f"  E{epoch+1:3d} | Loss: {avg_loss:.4f} | "
                            f"Val: {val_metrics['loss']:.4f} | "
                            f"AUC: {primary:.4f}\n", 'metric')

                    # ── Checkpointing ──
                    if primary > best_metric:
                        best_metric = primary
                        patience = 0
                        torch.save({
                            'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'num_classes': config.model.num_classes,
                            'best_metric': best_metric,
                        }, config.paths.model_dir / f"best_fold{fold_idx+1}.pth")
                    else:
                        patience += 1
                        if patience >= config.train.early_stopping_patience:
                            self._log(f"  Early stopping at epoch {epoch+1}\n")
                            current_step += (n_epochs - epoch - 1)
                            break

                best_metrics.append(best_metric)
                self._log(f"  ✓ Best AUC: {best_metric:.4f}\n\n", 'success')

                # Cleanup GPU memory between folds
                del model, optimizer, scheduler, criterion
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                    # MPS doesn't have empty_cache yet; just gc
                    import gc; gc.collect()

            # ── Summary ──
            if best_metrics:
                avg, std = np.mean(best_metrics), np.std(best_metrics)
                best_fold = int(np.argmax(best_metrics)) + 1
                model_file = str(
                    config.paths.model_dir / f"best_fold{best_fold}.pth")
                self._log(
                    f"{'='*50}\n✅ GO MODEL TRAINING COMPLETE\n"
                    f"   CV Score: {avg:.4f} ± {std:.4f}\n"
                    f"   Best fold: {best_fold}\n"
                    f"   Model: {model_file}\n{'='*50}\n", 'success')
                self.msg_queue.put(('model_ready', model_file, None))

            # ── Phase 2: Automatic bootstrap Hertel training ──
            if best_metrics and self.is_training:
                hertel_output = str(USER_DATA_DIR / "outputs" / "hertel_models")
                existing = list(Path(hertel_output).glob("*.pt")) + \
                           list(Path(hertel_output).glob("*.pth")) \
                           if Path(hertel_output).is_dir() else []

                if existing:
                    self._log(
                        f"\n{'─'*50}\n"
                        f"  PHASE 2: Bootstrap Hertel — SKIPPED\n"
                        f"{'─'*50}\n"
                        f"  Found {len(existing)} existing Hertel model(s) in:\n"
                        f"  {hertel_output}\n"
                        f"  Reusing existing models (delete them to retrain).\n\n",
                        'info')
                else:
                    self._log(
                        f"\n{'─'*50}\n"
                        f"  PHASE 2: Bootstrap Hertel Exophthalmometry\n"
                        f"{'─'*50}\n"
                        f"  Using same dataset images as teacher input\n"
                        f"  ProptosisEstimator2D generates pseudo-labels\n\n",
                        'info')
                    self.msg_queue.put(('progress', 92, None))

                    try:
                        from models.proptosis_zoedepth import HertelTrainer
                        os.makedirs(hertel_output, exist_ok=True)

                        hertel_trainer = HertelTrainer(
                            data_dir=self.data_dir.get(),
                            output_dir=hertel_output,
                            use_depth=False,   # RGB-only for speed
                            n_folds=3,         # fewer folds for bootstrap
                            epochs=30,         # fewer epochs (pseudo-labels)
                            batch_size=16,
                            lr=1e-4,
                            bootstrap=True,
                        )
                        hertel_trainer.train()
                        self._log(
                            f"\n✅ Bootstrap Hertel training complete\n"
                            f"   Models saved to: {hertel_output}\n"
                            f"   Note: RGB-only bootstrap (±2.5mm accuracy)\n"
                            f"   Fine-tune with real Hertel readings for best results\n\n",
                            'success')
                    except ImportError:
                        self._log("ℹ  Hertel bootstrap skipped (timm not installed)\n")
                    except Exception as e:
                        self._log(f"⚠  Hertel bootstrap failed: {e}\n"
                                  f"   (GO model was saved successfully)\n", 'error')

                self.msg_queue.put(('progress', 100, None))

        except Exception as e:
            self._log(f"\n❌ Error: {e}\n{traceback.format_exc()}", 'error')

        self.msg_queue.put(('train_done', None, None))

    # ══════════════════════════════════════════════════════════
    # PREDICT PAGE
    # ══════════════════════════════════════════════════════════

    def _build_predict_page(self):
        _, content = self._make_page('predict')
        self._page_header(content, "Predict & Diagnose",
                         "Analyze a facial photo for TED detection and severity grading")

        # Model selector
        mr = tk.Frame(content, bg=C['bg'])
        mr.pack(fill='x', pady=5)
        tk.Label(mr, text="Model:", font=F['body_bold'],
                 bg=C['bg'], fg=C['text']).pack(side='left')
        tk.Entry(mr, textvariable=self.model_path, font=F['mono_sm'],
                 bg=C['input_bg'], fg=C['text'], insertbackground=C['text'],
                 bd=0, width=60, highlightbackground=C['border'],
                 highlightthickness=1).pack(side='left', padx=5, ipady=3)
        tk.Button(mr, text="Browse", font=F['small'],
                  bg=C['border'], fg=C['text'], bd=0, padx=10,
                  cursor='hand2', command=self._browse_model).pack(side='left')

        # Buttons row
        br = tk.Frame(content, bg=C['bg'])
        br.pack(fill='x', pady=10)
        self._action_button(br, "  📷  Select Photo  ",
                            self._select_and_predict).pack(side='left')

        # Heatmap toggle
        self.show_heatmap = tk.BooleanVar(value=True)
        tk.Checkbutton(br, text="Generate Heatmap", variable=self.show_heatmap,
                       font=F['small'], bg=C['bg'], fg=C['text_dim'],
                       selectcolor=C['input_bg'], activebackground=C['bg'],
                       activeforeground=C['text_dim']).pack(side='left', padx=15)

        # Results layout
        results = tk.Frame(content, bg=C['bg'])
        results.pack(fill='both', expand=True, pady=10)

        # Left: image display
        self.image_frame = tk.Frame(results, bg=C['card'],
                                     highlightbackground=C['border'],
                                     highlightthickness=1)
        self.image_frame.pack(side='left', fill='both', expand=True, padx=(0, 10))
        self.image_label = tk.Label(self.image_frame, text="No image loaded",
                                     font=F['body'], bg=C['card'],
                                     fg=C['text_muted'])
        self.image_label.pack(fill='both', expand=True, padx=10, pady=10)

        # Tab bar for original / heatmap
        self._img_tabs = tk.Frame(self.image_frame, bg=C['card'])
        self._img_tabs.pack(fill='x', side='bottom')
        self._img_mode = tk.StringVar(value='original')
        self._heatmap_photo = None
        self._original_photo = None

        for val, label in [('original', 'Original'), ('heatmap', 'Heatmap')]:
            tk.Radiobutton(self._img_tabs, text=label, variable=self._img_mode,
                           value=val, command=self._switch_image_tab,
                           font=F['tiny'], bg=C['card'], fg=C['text_dim'],
                           selectcolor=C['card'], activebackground=C['card'],
                           activeforeground=C['text'],
                           indicatoron=0, bd=0, padx=12, pady=4
                           ).pack(side='left', padx=2)
        self._img_tabs.pack_forget()  # hidden until first prediction

        # Right: results panel (scrollable)
        right = tk.Frame(results, bg=C['bg'], width=400)
        right.pack(side='right', fill='both')
        right.pack_propagate(False)

        # Create scrollable canvas for results
        r_canvas = tk.Canvas(right, bg=C['bg'], bd=0, highlightthickness=0)
        r_scroll = ttk.Scrollbar(right, orient='vertical', command=r_canvas.yview)
        self._results_inner = tk.Frame(r_canvas, bg=C['bg'])
        self._results_inner.bind(
            '<Configure>',
            lambda e: r_canvas.configure(scrollregion=r_canvas.bbox('all')))
        r_canvas.create_window((0, 0), window=self._results_inner, anchor='nw',
                               width=380)
        r_canvas.configure(yscrollcommand=r_scroll.set)
        r_scroll.pack(side='right', fill='y')
        r_canvas.pack(side='left', fill='both', expand=True)

        ri = self._results_inner  # shorthand

        # Pipeline status card
        psc = self._card(ri, px=15, py=10)
        psc.pack(fill='x', pady=(0, 8))
        tk.Label(psc, text="Active Analyses", font=F['tiny'],
                 bg=C['card'], fg=C['text_muted']).pack(anchor='w', pady=(0, 4))
        self.pipeline_status = tk.Label(
            psc, text="Load a model to see active modules",
            font=F['mono_sm'], bg=C['card'], fg=C['text_dim'],
            justify='left', anchor='w')
        self.pipeline_status.pack(anchor='w')

        # Diagnosis card
        dc = self._card(ri, px=15, py=15)
        dc.pack(fill='x', pady=(0, 8))
        self.diag_title = tk.Label(dc, text="Diagnosis", font=F['subhead'],
                                    bg=C['card'], fg=C['text_muted'])
        self.diag_title.pack(anchor='w')
        self.diag_result = tk.Label(dc, text="—", font=F['heading'],
                                     bg=C['card'], fg=C['text_dim'])
        self.diag_result.pack(anchor='w', pady=5)
        self.diag_confidence = tk.Label(dc, text="", font=F['small'],
                                         bg=C['card'], fg=C['text_muted'])
        self.diag_confidence.pack(anchor='w')

        # Probability bars card
        pc = self._card(ri)
        pc.pack(fill='x', pady=(0, 8))
        tk.Label(pc, text="Class Probabilities", font=F['tiny'],
                 bg=C['card'], fg=C['text_muted']).pack(anchor='w', pady=(0, 5))
        self.prob_bars_frame = tk.Frame(pc, bg=C['card'])
        self.prob_bars_frame.pack(fill='x')

        # Comprehensive assessment card (measurements + Hertel + retraction)
        mc = self._card(ri)
        mc.pack(fill='x', pady=(0, 8))
        tk.Label(mc, text="Comprehensive Assessment", font=F['tiny'],
                 bg=C['card'], fg=C['text_muted']).pack(anchor='w', pady=(0, 5))
        self.meas_text = tk.Label(mc, text="", font=F['mono_sm'],
                                   bg=C['card'], fg=C['text_dim'],
                                   justify='left', anchor='w')
        self.meas_text.pack(anchor='w')

        # Save report button
        self.save_report_btn = tk.Button(
            ri, text="  💾  Save Full Report  ", font=F['body'],
            bg=C['border'], fg=C['text'], bd=0, padx=15, pady=8,
            cursor='hand2', state='disabled', command=self._save_report)
        self.save_report_btn.pack(fill='x', pady=5)

    def _browse_model(self):
        path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("PyTorch Model", "*.pth"), ("All", "*.*")])
        if path:
            self.model_path.set(path)
            self.predictor = None  # force reload

    def _select_and_predict(self):
        model_path = self.model_path.get()
        if not model_path or not Path(model_path).exists():
            messagebox.showerror("Error",
                                 "Please select a trained model file (.pth)")
            return
        image_path = filedialog.askopenfilename(
            title="Select Patient Photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All", "*.*")])
        if not image_path:
            return
        self._run_predict(image_path, model_path)

    def _run_predict(self, image_path, model_path):
        self.status_text.set("Analyzing image...")
        self.diag_result.configure(text="Analyzing...", fg=C['text_dim'])
        threading.Thread(target=self._predict_worker,
                         args=(image_path, model_path), daemon=True).start()

    def _find_optional_models(self):
        """Auto-discover optional trained models (seg, CAS, Hertel)."""
        seg_model = None
        cas_dir = None
        hertel_model = None

        seg_dir = USER_DATA_DIR / "outputs" / "seg_models"
        if seg_dir.is_dir():
            pths = sorted(seg_dir.glob("*.pth")) + sorted(seg_dir.glob("*.pt"))
            if pths:
                seg_model = str(pths[-1])  # latest

        cas_dir_path = USER_DATA_DIR / "outputs" / "cas_models"
        if cas_dir_path.is_dir() and any(cas_dir_path.glob("cas_*_best.pt")):
            cas_dir = str(cas_dir_path)

        hertel_dir = USER_DATA_DIR / "outputs" / "hertel_models"
        if hertel_dir.is_dir():
            pths = sorted(hertel_dir.glob("*.pth")) + sorted(hertel_dir.glob("*.pt"))
            if pths:
                hertel_model = str(pths[-1])

        return seg_model, cas_dir, hertel_model

    def _predict_worker(self, image_path, model_path):
        try:
            os.chdir(str(USER_DATA_DIR))
            if self.predictor is None or self.predictor.model_path != model_path:
                from ted_config import Config
                seg_model, cas_dir, hertel_model = self._find_optional_models()
                self.predictor = _CachedPredictor(
                    model_path, Config(),
                    hertel_model_path=hertel_model,
                    cas_model_dir=cas_dir,
                    seg_model_path=seg_model,
                )
                # Report which modules are active
                p = self.predictor.predictor
                status_lines = []
                status_lines.append("✅ GO Detection (trained model)")
                status_lines.append("✅ Periocular Measurements")
                status_lines.append("✅ 2D Hertel Estimation")
                status_lines.append("✅ Lid Retraction Grading")
                if p.proptosis_zoedepth:
                    bs = getattr(p.proptosis_zoedepth, 'is_bootstrap', False)
                    tag = " (bootstrap)" if bs else ""
                    status_lines.append(f"✅ ZoeDepth Hertel DL{tag}")
                else:
                    status_lines.append("—  ZoeDepth Hertel DL")
                if p.seg_estimator:
                    status_lines.append("✅ Ocular Segmentation")
                else:
                    status_lines.append("—  Ocular Segmentation")
                if p.cas_estimator:
                    status_lines.append("✅ CAS Sign Detection")
                else:
                    status_lines.append("—  CAS Sign Detection")
                self.msg_queue.put(('pipeline_status', "\n".join(status_lines), None))

            heatmap = self.show_heatmap.get()
            result = self.predictor.predict(image_path, generate_heatmap=heatmap)
            self.msg_queue.put(('predict_result', result, image_path))
        except Exception as e:
            self.msg_queue.put(('predict_error', str(e), None))

    def _switch_image_tab(self):
        mode = self._img_mode.get()
        if mode == 'heatmap' and self._heatmap_photo:
            self.image_label.configure(image=self._heatmap_photo, text="")
        elif self._original_photo:
            self.image_label.configure(image=self._original_photo, text="")

    def _display_prediction(self, result, image_path):
        if 'error' in result:
            self.diag_result.configure(
                text=f"Error: {result['error']}", fg=C['danger'])
            return

        self._last_result = result

        # Original image thumbnail
        try:
            img = Image.open(image_path)
            img.thumbnail((450, 400))
            self._original_photo = ImageTk.PhotoImage(img)
            self.image_label.configure(image=self._original_photo, text="")
            self.image_label._photo_orig = self._original_photo
        except Exception:
            self.image_label.configure(text=Path(image_path).name)

        # Heatmap image (if available)
        heatmap_path = result.get('heatmap_path')
        if heatmap_path and Path(heatmap_path).exists():
            try:
                hm = Image.open(heatmap_path)
                hm.thumbnail((450, 400))
                self._heatmap_photo = ImageTk.PhotoImage(hm)
                self.image_label._photo_hm = self._heatmap_photo
                self._img_tabs.pack(fill='x', side='bottom')
            except Exception:
                self._heatmap_photo = None
                self._img_tabs.pack_forget()
        else:
            self._heatmap_photo = None
            self._img_tabs.pack_forget()

        self._img_mode.set('original')

        # Diagnosis text
        ca = result['combined_assessment']
        assessment = ca['final_assessment']
        self.diag_result.configure(text=assessment, fg=severity_color(assessment))
        self.diag_confidence.configure(
            text=f"Confidence: {ca['confidence_level']}  •  "
                 f"DL: {ca['dl_confidence']:.1%}  •  "
                 f"Meas: {ca['measurement_severity']}")

        # Probability bars
        for w in self.prob_bars_frame.winfo_children():
            w.destroy()
        probs = result['dl_classification'].get('probs', {})
        if isinstance(probs, dict):
            bar_colors = {'Healthy': C['healthy'], 'Mild GO': C['mild'],
                          'Moderate-Severe GO': C['moderate'], 'TED': C['moderate']}
            for cls, prob in probs.items():
                row = tk.Frame(self.prob_bars_frame, bg=C['card'])
                row.pack(fill='x', pady=2)
                tk.Label(row, text=cls, font=F['tiny'], width=18, anchor='w',
                         bg=C['card'], fg=C['text_dim']).pack(side='left')
                bar_bg = tk.Frame(row, bg=C['input_bg'], height=12)
                bar_bg.pack(side='left', fill='x', expand=True, padx=5)
                bar_fg = tk.Frame(bar_bg, bg=bar_colors.get(cls, C['primary']),
                                  width=max(2, int(prob * 150)), height=12)
                bar_fg.place(x=0, y=0)
                tk.Label(row, text=f"{prob:.1%}", font=F['tiny'], width=6,
                         bg=C['card'], fg=C['text_dim']).pack(side='right')

        # Comprehensive Assessment
        m = result.get('measurements', {})
        if m.get('success'):
            re = m['right_eye']
            le = m['left_eye']
            lines = [
                f"── Periocular ──────────",
                f"        Right    Left",
                f"MRD1    {re['mrd1_mm']:5.1f}mm  {le['mrd1_mm']:5.1f}mm",
                f"MRD2    {re['mrd2_mm']:5.1f}mm  {le['mrd2_mm']:5.1f}mm",
                f"PF(H)   {re['pf_height_mm']:5.1f}mm  {le['pf_height_mm']:5.1f}mm",
                f"Retract {m['right_lid_retraction_mm']:5.1f}mm  "
                f"{m['left_lid_retraction_mm']:5.1f}mm",
            ]

            # Scleral show (always available)
            r_sup = re.get('sup_scleral_show_mm', 0)
            l_sup = le.get('sup_scleral_show_mm', 0)
            r_inf = re.get('inf_scleral_show_mm', 0)
            l_inf = le.get('inf_scleral_show_mm', 0)
            if r_sup > 0 or l_sup > 0 or r_inf > 0 or l_inf > 0:
                lines.append(f"Sup SS  {r_sup:5.1f}mm  {l_sup:5.1f}mm")
                lines.append(f"Inf SS  {r_inf:5.1f}mm  {l_inf:5.1f}mm")

            lines.append(f"")
            lines.append(
                f"Exo idx: {m['max_exophthalmos_index']:.1f}mm  "
                f"Soft: {m['soft_tissue_score']:.1f}/3")

            # Safety flags (always available)
            flags = []
            if m.get('has_inf_scleral_show'):
                flags.append(f"Inf scleral show {m.get('max_inf_scleral_show_mm',0):.1f}mm")
            if m.get('has_asymmetric_retraction'):
                flags.append(f"Asymmetric retraction")
            if m.get('mrd2_asymmetry_mm', 0) >= 1.5:
                flags.append(f"MRD2 asym {m.get('mrd2_asymmetry_mm',0):.1f}mm")
            if flags:
                lines.append("")
                for f in flags:
                    lines.append(f"⚠ {f}")

            # 2D Hertel estimation (always available)
            prop = result.get('proptosis_2d', {})
            if prop and prop.get('success'):
                lines.append("")
                r_h = prop.get('right_hertel_estimated_mm', 0)
                l_h = prop.get('left_hertel_estimated_mm', 0)
                lines.append(f"── Hertel (2D geometric) ──")
                lines.append(f"Est.    {r_h:5.1f}mm  {l_h:5.1f}mm")
                asym = prop.get('hertel_asymmetry_mm', 0)
                r_cls = prop.get('right_classification', '')
                l_cls = prop.get('left_classification', '')
                lines.append(f"Class.  {r_cls:>7s}  {l_cls}")
                if asym >= 2.0:
                    lines.append(f"Asym: {asym:.1f}mm ⚠")
                lines.append(f"(±{prop.get('confidence_range_mm', 2.5):.1f}mm)")

            # ZoeDepth Hertel (if bootstrap/trained model available)
            prop_dl = result.get('proptosis_dl', {})
            if prop_dl and prop_dl.get('success'):
                r_dl = prop_dl.get('right_hertel_mm', 0)
                l_dl = prop_dl.get('left_hertel_mm', 0)
                tag = " bootstrap" if prop_dl.get('bootstrap_trained') else ""
                lines.append("")
                lines.append(f"── Hertel (DL{tag}) ──")
                lines.append(f"Est.    {r_dl:5.1f}mm  {l_dl:5.1f}mm")
                dl_asym = prop_dl.get('hertel_asymmetry_mm', 0)
                if dl_asym >= 2.0:
                    lines.append(f"Asym: {dl_asym:.1f}mm ⚠")

            # Segmentation retraction (if seg model available)
            seg_r = result.get('seg_retraction', {})
            if seg_r and seg_r.get('available'):
                lines.append("")
                lines.append(f"── Seg Retraction ──────")
                grade = seg_r.get('overall_grade', '').replace('_', ' ')
                lines.append(f"Grade: {grade}")
                if seg_r.get('any_retraction'):
                    lines.append(f"⚠ LID RETRACTION DETECTED")

            # CAS results (if available)
            cas = result.get('cas_estimation', {})
            if cas and cas.get('signs'):
                lines.append("")
                roi_src = cas.get('roi_source', 'landmark')
                lines.append(f"── CAS Signs ({roi_src}) ──")
                total = 0
                for sign, info in cas['signs'].items():
                    prob = info.get('probability', 0)
                    pos = info.get('positive', False)
                    mark = "+" if pos else "-"
                    lines.append(f"  {sign}: {prob:.0%} [{mark}]")
                    if pos:
                        total += 1
                lines.append(f"  CAS Score: {total}/7")

            # Combined override notes
            ca_notes = ca.get('notes', []) if isinstance(ca.get('notes'), list) else []
            override = ca.get('override_reason', '')
            if override:
                lines.append("")
                lines.append(f"ℹ {override}")

            self.meas_text.configure(text="\n".join(lines))

        self.save_report_btn.configure(state='normal')
        self.status_text.set(f"Done: {assessment}")

    def _save_report(self):
        if not self._last_result or 'report' not in self._last_result:
            return
        path = filedialog.asksaveasfilename(
            title="Save Report", defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("All", "*.*")],
            initialfile=f"GO_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt")
        if path:
            with open(path, 'w') as f:
                f.write(self._last_result['report'])
            self.status_text.set(f"Report saved: {Path(path).name}")

    # ══════════════════════════════════════════════════════════
    # TRAIN CAS PAGE
    # ══════════════════════════════════════════════════════════

    def _build_train_cas_page(self):
        _, content = self._make_page('train_cas')
        self._page_header(content, "Train CAS Detectors",
                         "Train inflammatory sign classifiers (TAOD-Net / TBRM-Net)")

        # Parameters card
        params = self._card(content, px=20, py=15)
        params.pack(fill='x', pady=5)
        tk.Label(params, text="CAS Training Parameters", font=F['subhead'],
                 bg=C['card'], fg=C['text']).pack(anchor='w', pady=(0, 10))

        grid = tk.Frame(params, bg=C['card'])
        grid.pack(fill='x')
        self.cas_params = {}
        for key, label, default, col in [
            ('epochs_s1', 'Stage 1 Epochs', '100', 0),
            ('epochs_s2', 'Stage 2 Epochs', '100', 1),
            ('batch_size', 'Batch Size', '64', 2),
        ]:
            f = tk.Frame(grid, bg=C['card'])
            f.grid(row=0, column=col, padx=10, pady=5, sticky='w')
            tk.Label(f, text=label, font=F['tiny'],
                     bg=C['card'], fg=C['text_muted']).pack(anchor='w')
            var = tk.StringVar(value=default)
            self.cas_params[key] = var
            tk.Entry(f, textvariable=var, font=F['mono_sm'], width=12,
                     bg=C['input_bg'], fg=C['text'], insertbackground=C['text'],
                     bd=0, highlightbackground=C['border'], highlightthickness=1).pack(ipady=3)

        # Options row
        opts = tk.Frame(params, bg=C['card'])
        opts.pack(fill='x', pady=(10, 0))

        tk.Label(opts, text="Loss:", font=F['body_bold'],
                 bg=C['card'], fg=C['text']).pack(side='left', padx=(0, 5))
        self.cas_loss_var = tk.StringVar(value='cauc')
        for val, label in [('cauc', 'Comp. AUC'), ('ce', 'CrossEntropy'), ('focal', 'Focal')]:
            tk.Radiobutton(opts, text=label, variable=self.cas_loss_var, value=val,
                           font=F['small'], bg=C['card'], fg=C['text_dim'],
                           selectcolor=C['card'], activebackground=C['card'],
                           activeforeground=C['text']).pack(side='left', padx=5)

        tk.Label(opts, text="    Arch:", font=F['body_bold'],
                 bg=C['card'], fg=C['text']).pack(side='left', padx=(15, 5))
        self.cas_arch_var = tk.StringVar(value='single')
        for val, label in [('single', 'TAOD-Net (ViT)'), ('dual', 'TBRM-Net (ViT+CNN)')]:
            tk.Radiobutton(opts, text=label, variable=self.cas_arch_var, value=val,
                           font=F['small'], bg=C['card'], fg=C['text_dim'],
                           selectcolor=C['card'], activebackground=C['card'],
                           activeforeground=C['text']).pack(side='left', padx=5)

        # Data directory
        self.cas_data_dir = tk.StringVar()
        self._folder_selector(content, "CAS Dataset", self.cas_data_dir,
                             "Folder with images/ + labels.csv (RE, RC, SE, IC, CE columns)")

        # Lambda info
        info_card = self._card(content, px=15, py=10)
        info_card.pack(fill='x', pady=5)
        tk.Label(info_card, text="Two-stage training (Oh et al. TAOD-Net):", font=F['tiny'],
                 bg=C['card'], fg=C['text_muted']).pack(anchor='w')
        tk.Label(info_card,
                 text="  Stage 1: Multi-label pretraining (CrossEntropy)\n"
                      "  Stage 2: Per-sign fine-tuning with combined L(C) loss\n"
                      "  Lambda per sign: RE=0.0  RC=0.3  SE=1.0  IC=0.7  CE=1.0",
                 font=F['mono_sm'], bg=C['card'], fg=C['text_dim'],
                 justify='left').pack(anchor='w')

        # Buttons
        btns = tk.Frame(content, bg=C['bg'])
        btns.pack(fill='x', pady=5)
        self.cas_train_btn = self._action_button(
            btns, "  🚀  Start CAS Training  ", self._start_cas_training, C['success'])
        self.cas_train_btn.pack(side='left')
        self.cas_stop_btn = self._action_button(
            btns, "  ⏹  Stop  ", self._stop_cas_training, C['danger'])
        self.cas_stop_btn.configure(state='disabled')
        self.cas_stop_btn.pack(side='left', padx=10)

        self.cas_progress = ttk.Progressbar(content, mode='determinate', length=400)
        self.cas_progress.pack(fill='x', pady=5)
        self.cas_log = self._log_widget(content, height=12)

    def _start_cas_training(self):
        data_dir = self.cas_data_dir.get()
        if not data_dir or not Path(data_dir).exists():
            messagebox.showerror("Error",
                "Please select a CAS dataset directory (images/ + labels.csv).")
            return
        try:
            s1 = int(self.cas_params['epochs_s1'].get())
            s2 = int(self.cas_params['epochs_s2'].get())
            bs = int(self.cas_params['batch_size'].get())
            if s1 < 1 or s2 < 1 or bs < 1:
                raise ValueError
        except (ValueError, TypeError):
            messagebox.showerror("Error", "Invalid training parameters.")
            return
        self.is_training_cas = True
        self.cas_train_btn.configure(state='disabled')
        self.cas_stop_btn.configure(state='normal')
        self.cas_log.delete('1.0', 'end')
        self.cas_progress['value'] = 0
        threading.Thread(target=self._cas_training_worker, daemon=True).start()

    def _stop_cas_training(self):
        self.is_training_cas = False
        self.status_text.set("Stopping CAS training...")

    def _cas_log(self, text, tag=None):
        self.msg_queue.put(('cas_log', text, tag))

    def _cas_training_worker(self):
        try:
            self._cas_log("Initializing CAS training pipeline...\n\n", 'info')

            if not _TORCH_AVAILABLE:
                self._cas_log("❌ PyTorch is not installed.\n", 'error')
                self.msg_queue.put(('cas_done', None, None))
                return

            from models.cas_detector import CAS_SIGNS, CAS_SIGN_NAMES
            from utils.device import get_device

            device = get_device()
            data_dir = self.cas_data_dir.get()
            loss_type = self.cas_loss_var.get()
            arch = self.cas_arch_var.get()
            s1 = int(self.cas_params['epochs_s1'].get())
            s2 = int(self.cas_params['epochs_s2'].get())
            bs = int(self.cas_params['batch_size'].get())

            self._cas_log(f"Device: {device}\n", 'info')
            self._cas_log(f"Data:   {data_dir}\n")
            self._cas_log(f"Loss:   {loss_type}\n")
            self._cas_log(f"Arch:   {'TBRM-Net (dual-branch)' if arch == 'dual' else 'TAOD-Net (ViT)'}\n")
            self._cas_log(f"Epochs: S1={s1} + S2={s2}\n\n")

            output_dir = str(USER_DATA_DIR / "outputs" / "cas_models")
            os.makedirs(output_dir, exist_ok=True)

            from models.cas_detector import CASTrainer
            trainer = CASTrainer(
                data_dir=data_dir,
                output_dir=output_dir,
                device=str(device),
                signs=CAS_SIGNS,
                loss_type=loss_type,
                stage1_epochs=s1,
                stage2_epochs=s2,
                batch_size=bs,
            )

            self._cas_log("Starting Stage 1: Multi-label pretraining...\n", 'info')
            self.msg_queue.put(('cas_progress', 10, None))

            trainer.train()

            self._cas_log(f"\n{'='*50}\n✅ CAS TRAINING COMPLETE\n"
                         f"   Models saved to: {output_dir}\n{'='*50}\n", 'success')
            self.msg_queue.put(('cas_progress', 100, None))

        except Exception as e:
            self._cas_log(f"\n❌ Error: {e}\n{traceback.format_exc()}", 'error')

        self.msg_queue.put(('cas_done', None, None))

    # ══════════════════════════════════════════════════════════
    # TRAIN HERTEL PAGE
    # ══════════════════════════════════════════════════════════

    def _build_train_hertel_page(self):
        _, content = self._make_page('train_hrt')
        self._page_header(content, "Train Hertel Estimator (Advanced)",
                         "Optional — bootstrap auto-runs with GO training. Use this for fine-tuning with real Hertel readings.")

        # Parameters card
        params = self._card(content, px=20, py=15)
        params.pack(fill='x', pady=5)
        tk.Label(params, text="Hertel Training Parameters", font=F['subhead'],
                 bg=C['card'], fg=C['text']).pack(anchor='w', pady=(0, 10))

        grid = tk.Frame(params, bg=C['card'])
        grid.pack(fill='x')
        self.hertel_params = {}
        for key, label, default, col in [
            ('epochs', 'Epochs', '100', 0), ('batch_size', 'Batch Size', '16', 1),
            ('lr', 'Learning Rate', '1e-4', 2), ('folds', 'CV Folds', '5', 3),
        ]:
            f = tk.Frame(grid, bg=C['card'])
            f.grid(row=0, column=col, padx=10, pady=5, sticky='w')
            tk.Label(f, text=label, font=F['tiny'],
                     bg=C['card'], fg=C['text_muted']).pack(anchor='w')
            var = tk.StringVar(value=default)
            self.hertel_params[key] = var
            tk.Entry(f, textvariable=var, font=F['mono_sm'], width=12,
                     bg=C['input_bg'], fg=C['text'], insertbackground=C['text'],
                     bd=0, highlightbackground=C['border'], highlightthickness=1).pack(ipady=3)

        # Depth toggle
        opts = tk.Frame(params, bg=C['card'])
        opts.pack(fill='x', pady=(10, 0))
        self.hertel_use_depth = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Use ZoeDepth depth maps (dual-stream, recommended)",
                       variable=self.hertel_use_depth, font=F['small'],
                       bg=C['card'], fg=C['text_dim'], selectcolor=C['input_bg'],
                       activebackground=C['card'], activeforeground=C['text_dim']).pack(anchor='w')

        # Bootstrap toggle
        self.hertel_bootstrap = tk.BooleanVar(value=True)
        tk.Checkbutton(opts, text="Bootstrap mode — no real Hertel measurements needed "
                       "(uses 2D estimator as teacher)",
                       variable=self.hertel_bootstrap, font=F['small'],
                       bg=C['card'], fg=C['warning'], selectcolor=C['input_bg'],
                       activebackground=C['card'], activeforeground=C['warning']).pack(anchor='w', pady=(4, 0))

        # Data directory
        self.hertel_data_dir = tk.StringVar()
        self._folder_selector(content, "Image Directory", self.hertel_data_dir,
                             "Folder with images/ subfolder (bootstrap: no labels.csv needed)")

        # Info card
        info_card = self._card(content, px=15, py=10)
        info_card.pack(fill='x', pady=5)
        tk.Label(info_card, text="Architecture (Park et al. 2025):", font=F['tiny'],
                 bg=C['card'], fg=C['text_muted']).pack(anchor='w')
        tk.Label(info_card,
                 text="  RGB photo → [ResNet-18] ──┐\n"
                      "                             ├→ Concat(1024d) → FC → Hertel (mm)\n"
                      "  RGB → ZoeDepth → Depth → [ResNet-18] ──┘\n\n"
                      "  Bootstrap: ProptosisEstimator2D generates pseudo-labels (±2.5mm)\n"
                      "  from any facial photos.  The depth-aware model learns cues the\n"
                      "  2D teacher cannot capture.  Fine-tune later with real readings.\n"
                      "  Supervised: With labels.csv, expected MAE: 1.24–1.27mm",
                 font=F['mono_sm'], bg=C['card'], fg=C['text_dim'],
                 justify='left').pack(anchor='w')

        # Buttons
        btns = tk.Frame(content, bg=C['bg'])
        btns.pack(fill='x', pady=5)
        self.hertel_train_btn = self._action_button(
            btns, "  🚀  Start Hertel Training  ", self._start_hertel_training, C['success'])
        self.hertel_train_btn.pack(side='left')
        self.hertel_stop_btn = self._action_button(
            btns, "  ⏹  Stop  ", self._stop_hertel_training, C['danger'])
        self.hertel_stop_btn.configure(state='disabled')
        self.hertel_stop_btn.pack(side='left', padx=10)

        self.hertel_progress = ttk.Progressbar(content, mode='determinate', length=400)
        self.hertel_progress.pack(fill='x', pady=5)
        self.hertel_log = self._log_widget(content, height=12)

    def _start_hertel_training(self):
        data_dir = self.hertel_data_dir.get()
        bootstrap = self.hertel_bootstrap.get()
        if not data_dir or not Path(data_dir).exists():
            if bootstrap:
                messagebox.showerror("Error",
                    "Please select a directory containing facial photographs.")
            else:
                messagebox.showerror("Error",
                    "Please select a Hertel dataset directory (images/ + labels.csv).")
            return
        # In supervised mode, check for labels.csv
        if not bootstrap:
            labels_path = Path(data_dir) / "labels.csv"
            if not labels_path.exists():
                messagebox.showerror("Error",
                    "labels.csv not found in dataset directory.\n\n"
                    "Either provide labels.csv with columns:\n"
                    "  filename, right_hertel_mm, left_hertel_mm\n\n"
                    "Or enable 'Bootstrap mode' to train without\n"
                    "real Hertel measurements.")
                return
        try:
            ep = int(self.hertel_params['epochs'].get())
            bs = int(self.hertel_params['batch_size'].get())
            lr = float(self.hertel_params['lr'].get())
            folds = int(self.hertel_params['folds'].get())
            if ep < 1 or bs < 1 or lr <= 0 or folds < 2:
                raise ValueError
        except (ValueError, TypeError):
            messagebox.showerror("Error", "Invalid training parameters.")
            return

        # Check for existing Hertel models
        hertel_dir = USER_DATA_DIR / "outputs" / "hertel_models"
        existing = (list(hertel_dir.glob("*.pt")) +
                    list(hertel_dir.glob("*.pth"))) \
                   if hertel_dir.is_dir() else []
        if existing:
            mode = "bootstrap" if bootstrap else "supervised"
            msg = (f"Found {len(existing)} existing Hertel model(s) in:\n"
                   f"  {hertel_dir}\n\n"
                   f"Yes → Use existing (skip {mode} training)\n"
                   f"No  → Retrain from scratch (overwrites)")
            choice = messagebox.askyesnocancel("Existing Hertel Models", msg)
            if choice is None:
                return
            elif choice:
                self.hertel_log.delete('1.0', 'end')
                self._hertel_log(f"Using {len(existing)} existing Hertel model(s).\n"
                                 f"Delete files in {hertel_dir} to retrain.\n", 'success')
                self.predictor = None
                return

        self.is_training_hertel = True
        self.hertel_train_btn.configure(state='disabled')
        self.hertel_stop_btn.configure(state='normal')
        self.hertel_log.delete('1.0', 'end')
        self.hertel_progress['value'] = 0
        threading.Thread(target=self._hertel_training_worker, daemon=True).start()

    def _stop_hertel_training(self):
        self.is_training_hertel = False
        self.status_text.set("Stopping Hertel training...")

    def _hertel_log(self, text, tag=None):
        self.msg_queue.put(('hertel_log', text, tag))

    def _hertel_training_worker(self):
        try:
            self._hertel_log("Initializing Hertel training pipeline...\n\n", 'info')

            if not _TORCH_AVAILABLE:
                self._hertel_log("❌ PyTorch is not installed.\n", 'error')
                self.msg_queue.put(('hertel_done', None, None))
                return

            from models.proptosis_zoedepth import HertelTrainer
            from utils.device import get_device

            device = get_device()
            data_dir = self.hertel_data_dir.get()
            use_depth = self.hertel_use_depth.get()
            bootstrap = self.hertel_bootstrap.get()
            ep = int(self.hertel_params['epochs'].get())
            bs = int(self.hertel_params['batch_size'].get())
            lr = float(self.hertel_params['lr'].get())
            folds = int(self.hertel_params['folds'].get())

            output_dir = str(USER_DATA_DIR / "outputs" / "hertel_models")
            os.makedirs(output_dir, exist_ok=True)

            mode_label = "BOOTSTRAP (pseudo-labels)" if bootstrap else "SUPERVISED (real readings)"
            self._hertel_log(f"Device:  {device}\n", 'info')
            self._hertel_log(f"Mode:    {mode_label}\n", 'info')
            self._hertel_log(f"Data:    {data_dir}\n")
            self._hertel_log(f"Depth:   {'Dual-stream (ZoeDepth)' if use_depth else 'RGB-only'}\n")
            self._hertel_log(f"Folds:   {folds}\n")
            self._hertel_log(f"Epochs:  {ep}\n")
            self._hertel_log(f"LR:      {lr}\n\n")
            if bootstrap:
                self._hertel_log("ℹ  2D estimator will generate pseudo-labels from photos.\n", 'info')
                self._hertel_log("   The depth model learns cues beyond the 2D teacher.\n\n")

            trainer = HertelTrainer(
                data_dir=data_dir,
                output_dir=output_dir,
                use_depth=use_depth,
                n_folds=folds,
                epochs=ep,
                batch_size=bs,
                lr=lr,
                bootstrap=bootstrap,
            )

            self._hertel_log("Starting cross-validation training...\n", 'info')
            self.msg_queue.put(('hertel_progress', 5, None))

            trainer.train()

            self._hertel_log(f"\n{'='*50}\n✅ HERTEL TRAINING COMPLETE\n"
                            f"   Models saved to: {output_dir}\n{'='*50}\n", 'success')
            self.msg_queue.put(('hertel_progress', 100, None))

        except Exception as e:
            self._hertel_log(f"\n❌ Error: {e}\n{traceback.format_exc()}", 'error')

        self.msg_queue.put(('hertel_done', None, None))

    # ══════════════════════════════════════════════════════════
    # TRAIN SEGMENTATION PAGE
    # ══════════════════════════════════════════════════════════

    def _build_train_seg_page(self):
        _, content = self._make_page('train_seg')
        self._page_header(content, "Train Segmentation",
                         "Train ocular structure segmentation model (DSR-Net inspired)")

        # Parameters card
        params = self._card(content, px=20, py=15)
        params.pack(fill='x', pady=5)
        tk.Label(params, text="Segmentation Parameters", font=F['subhead'],
                 bg=C['card'], fg=C['text']).pack(anchor='w', pady=(0, 10))

        grid = tk.Frame(params, bg=C['card'])
        grid.pack(fill='x')
        self.seg_params = {}
        for key, label, default, col in [
            ('epochs', 'Epochs', '200', 0), ('batch_size', 'Batch Size', '8', 1),
            ('lr', 'Learning Rate', '5e-4', 2),
        ]:
            f = tk.Frame(grid, bg=C['card'])
            f.grid(row=0, column=col, padx=10, pady=5, sticky='w')
            tk.Label(f, text=label, font=F['tiny'],
                     bg=C['card'], fg=C['text_muted']).pack(anchor='w')
            var = tk.StringVar(value=default)
            self.seg_params[key] = var
            tk.Entry(f, textvariable=var, font=F['mono_sm'], width=12,
                     bg=C['input_bg'], fg=C['text'], insertbackground=C['text'],
                     bd=0, highlightbackground=C['border'], highlightthickness=1).pack(ipady=3)

        # Data directory
        self.seg_data_dir = tk.StringVar()
        self._folder_selector(content, "Segmentation Dataset", self.seg_data_dir,
                             "LabelMe project (JSON annotations) or pre-converted (images/ + masks/)")

        # Info card — segmentation classes + LabelMe workflow
        info_card = self._card(content, px=15, py=10)
        info_card.pack(fill='x', pady=5)
        tk.Label(info_card, text="7-Class Ocular Segmentation (Han et al.):", font=F['tiny'],
                 bg=C['card'], fg=C['text_muted']).pack(anchor='w')
        tk.Label(info_card,
                 text="  0: Background (w=1)    3: Pupil (w=4)       6: Caruncle (w=8)\n"
                      "  1: Sclera (w=1)        4: Upper lid (w=6)\n"
                      "  2: Iris (w=4)          5: Lower lid (w=6)\n\n"
                      "  Annotation tool:  pip install labelme\n"
                      "  Launch:  labelme /path/to/crops/ --labels labelme_labels.txt\n"
                      "  → Draw polygons for each structure, save JSON\n"
                      "  → Point this page to the LabelMe project folder\n"
                      "  → Auto-converts JSON → masks → trains OcularSegNet",
                 font=F['mono_sm'], bg=C['card'], fg=C['text_dim'],
                 justify='left').pack(anchor='w')

        # Buttons
        btns = tk.Frame(content, bg=C['bg'])
        btns.pack(fill='x', pady=5)
        self.seg_train_btn = self._action_button(
            btns, "  🚀  Start Segmentation Training  ", self._start_seg_training, C['success'])
        self.seg_train_btn.pack(side='left')
        self.seg_stop_btn = self._action_button(
            btns, "  ⏹  Stop  ", self._stop_seg_training, C['danger'])
        self.seg_stop_btn.configure(state='disabled')
        self.seg_stop_btn.pack(side='left', padx=10)

        self.seg_progress = ttk.Progressbar(content, mode='determinate', length=400)
        self.seg_progress.pack(fill='x', pady=5)
        self.seg_log = self._log_widget(content, height=12)

    def _start_seg_training(self):
        data_dir = self.seg_data_dir.get()
        if not data_dir or not Path(data_dir).exists():
            messagebox.showerror("Error",
                "Please select a segmentation dataset directory.\n\n"
                "Accepted formats:\n"
                "  • LabelMe project (images + .json annotations)\n"
                "  • Pre-converted (images/ + masks/ subdirs)")
            return

        # Auto-detect format: LabelMe project vs pre-converted
        data_path = Path(data_dir)
        has_json = list(data_path.glob("*.json"))
        has_masks = (data_path / "masks").is_dir()

        if has_json and not has_masks:
            # LabelMe project → need conversion first
            msg = (f"Detected LabelMe project ({len(has_json)} annotations).\n\n"
                   f"Convert to training masks automatically?\n"
                   f"This will create images/ + masks/ subdirectories.")
            if not messagebox.askyesno("LabelMe Project Detected", msg):
                return

        try:
            ep = int(self.seg_params['epochs'].get())
            bs = int(self.seg_params['batch_size'].get())
            lr = float(self.seg_params['lr'].get())
            if ep < 1 or bs < 1 or lr <= 0:
                raise ValueError
        except (ValueError, TypeError):
            messagebox.showerror("Error", "Invalid training parameters.")
            return

        # Check for existing seg models
        seg_dir = USER_DATA_DIR / "outputs" / "seg_models"
        existing = (list(seg_dir.glob("*.pt")) +
                    list(seg_dir.glob("*.pth"))) \
                   if seg_dir.is_dir() else []
        if existing:
            msg = (f"Found {len(existing)} existing segmentation model(s).\n\n"
                   f"Yes → Use existing (skip training)\n"
                   f"No  → Retrain from scratch")
            choice = messagebox.askyesnocancel("Existing Seg Models", msg)
            if choice is None:
                return
            elif choice:
                self.seg_log.delete('1.0', 'end')
                self._seg_log(f"Using {len(existing)} existing segmentation model(s).\n",
                              'success')
                self.predictor = None
                return

        self.is_training_seg = True
        self.seg_train_btn.configure(state='disabled')
        self.seg_stop_btn.configure(state='normal')
        self.seg_log.delete('1.0', 'end')
        self.seg_progress['value'] = 0
        threading.Thread(target=self._seg_training_worker, daemon=True).start()

    def _stop_seg_training(self):
        self.is_training_seg = False
        self.status_text.set("Stopping segmentation training...")

    def _seg_log(self, text, tag=None):
        self.msg_queue.put(('seg_log', text, tag))

    def _seg_training_worker(self):
        try:
            self._seg_log("Initializing segmentation training...\n\n", 'info')

            if not _TORCH_AVAILABLE:
                self._seg_log("❌ PyTorch is not installed.\n", 'error')
                self.msg_queue.put(('seg_done', None, None))
                return

            data_dir = self.seg_data_dir.get()
            data_path = Path(data_dir)

            # ── Auto-convert LabelMe project if needed ──
            has_json = list(data_path.glob("*.json"))
            has_masks = (data_path / "masks").is_dir()

            if has_json and not has_masks:
                self._seg_log(
                    f"{'─'*50}\n"
                    f"  STEP 1: Converting LabelMe annotations → masks\n"
                    f"{'─'*50}\n"
                    f"  Found {len(has_json)} LabelMe JSON files\n\n", 'info')
                self.msg_queue.put(('seg_progress', 5, None))

                try:
                    from tools.prepare_seg_data import convert_labelme_project
                    output_dir_conv = str(data_path / "seg_training")
                    stats = convert_labelme_project(
                        str(data_dir), output_dir_conv,
                        target_size=224, copy_images=True,
                    )

                    if stats['success'] == 0:
                        self._seg_log("❌ No masks generated from annotations.\n", 'error')
                        self.msg_queue.put(('seg_done', None, None))
                        return

                    self._seg_log(
                        f"\n✅ Converted {stats['success']}/{stats['total']} annotations\n"
                        f"   Output: {output_dir_conv}\n\n", 'success')

                    # Use converted data directory for training
                    data_dir = output_dir_conv

                except ImportError:
                    self._seg_log(
                        "❌ Cannot import prepare_seg_data tool.\n"
                        "   Ensure tools/prepare_seg_data.py exists.\n", 'error')
                    self.msg_queue.put(('seg_done', None, None))
                    return
                except Exception as e:
                    self._seg_log(f"❌ LabelMe conversion failed: {e}\n", 'error')
                    self.msg_queue.put(('seg_done', None, None))
                    return

                self._seg_log(
                    f"{'─'*50}\n"
                    f"  STEP 2: Training OcularSegNet\n"
                    f"{'─'*50}\n\n", 'info')
            else:
                self._seg_log("Using pre-converted masks from masks/ directory.\n\n", 'info')

            from models.ocular_seg import OcularSegTrainer, SEG_CLASSES, CLASS_WEIGHTS
            from utils.device import get_device

            device = get_device()
            ep = int(self.seg_params['epochs'].get())
            bs = int(self.seg_params['batch_size'].get())
            lr = float(self.seg_params['lr'].get())

            output_dir = str(USER_DATA_DIR / "outputs" / "seg_models")
            os.makedirs(output_dir, exist_ok=True)

            self._seg_log(f"Device:  {device}\n", 'info')
            self._seg_log(f"Data:    {data_dir}\n")
            self._seg_log(f"Epochs:  {ep}\n")
            self._seg_log(f"Batch:   {bs}\n")
            self._seg_log(f"LR:      {lr}\n")
            self._seg_log(f"Classes: {len(SEG_CLASSES)}\n")
            self._seg_log(f"Weights: {CLASS_WEIGHTS}\n\n")

            trainer = OcularSegTrainer(
                data_dir=data_dir,
                output_dir=output_dir,
                epochs=ep,
                batch_size=bs,
                lr=lr,
            )

            self._seg_log("Starting segmentation training...\n", 'info')
            self.msg_queue.put(('seg_progress', 5, None))

            trainer.train()

            self._seg_log(f"\n{'='*50}\n✅ SEGMENTATION TRAINING COMPLETE\n"
                         f"   Models saved to: {output_dir}\n{'='*50}\n", 'success')
            self.msg_queue.put(('seg_progress', 100, None))

        except Exception as e:
            self._seg_log(f"\n❌ Error: {e}\n{traceback.format_exc()}", 'error')

        self.msg_queue.put(('seg_done', None, None))

    # ══════════════════════════════════════════════════════════
    # SYSTEM INFO PAGE
    # ══════════════════════════════════════════════════════════

    def _build_sysinfo_page(self):
        _, content = self._make_page('sysinfo')
        self._page_header(content, "System Information",
                         "Module availability, device info, and trained models")

        # Scrollable content
        canvas = tk.Canvas(content, bg=C['bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(content, orient='vertical', command=canvas.yview)
        inner = tk.Frame(canvas, bg=C['bg'])
        inner.bind('<Configure>',
                   lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=inner, anchor='nw')
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        canvas.pack(fill='both', expand=True)

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        canvas.bind_all('<MouseWheel>', _on_mousewheel)

        self._sysinfo_inner = inner
        self._sysinfo_refresh_btn = None

        # Refresh button
        rf = tk.Frame(inner, bg=C['bg'])
        rf.pack(fill='x', pady=(0, 10))
        self._sysinfo_refresh_btn = self._action_button(
            rf, "  🔄  Refresh  ", self._refresh_sysinfo, C['primary'])
        self._sysinfo_refresh_btn.pack(side='left')

        # Device card
        self._sys_device_card = self._card(inner, px=20, py=15)
        self._sys_device_card.pack(fill='x', pady=5)
        tk.Label(self._sys_device_card, text="Compute Device", font=F['subhead'],
                 bg=C['card'], fg=C['text']).pack(anchor='w', pady=(0, 8))
        self._sys_device_label = tk.Label(self._sys_device_card, text="",
                                           font=F['mono_sm'], bg=C['card'], fg=C['text_dim'],
                                           justify='left', anchor='w')
        self._sys_device_label.pack(anchor='w')

        # Module availability card
        self._sys_modules_card = self._card(inner, px=20, py=15)
        self._sys_modules_card.pack(fill='x', pady=5)
        tk.Label(self._sys_modules_card, text="Module Availability", font=F['subhead'],
                 bg=C['card'], fg=C['text']).pack(anchor='w', pady=(0, 8))
        self._sys_modules_frame = tk.Frame(self._sys_modules_card, bg=C['card'])
        self._sys_modules_frame.pack(fill='x')

        # Trained models card
        self._sys_models_card = self._card(inner, px=20, py=15)
        self._sys_models_card.pack(fill='x', pady=5)
        tk.Label(self._sys_models_card, text="Trained Models", font=F['subhead'],
                 bg=C['card'], fg=C['text']).pack(anchor='w', pady=(0, 8))
        self._sys_models_frame = tk.Frame(self._sys_models_card, bg=C['card'])
        self._sys_models_frame.pack(fill='x')

        # Populate on first load
        self.after(200, self._refresh_sysinfo)

    def _refresh_sysinfo(self):
        # Device info
        if _TORCH_AVAILABLE:
            if torch.cuda.is_available():
                dev = f"CUDA — {torch.cuda.get_device_name(0)}"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                dev = "Apple MPS (Metal Performance Shaders)"
            else:
                dev = "CPU"
            info = f"Device:   {dev}\nPyTorch:  {torch.__version__}"
        else:
            info = "PyTorch:  NOT INSTALLED"

        try:
            import cv2
            info += f"\nOpenCV:   {cv2.__version__}"
        except ImportError:
            info += "\nOpenCV:   NOT INSTALLED"
        self._sys_device_label.configure(text=info)

        # Module availability
        for w in self._sys_modules_frame.winfo_children():
            w.destroy()

        modules = [
            ('Core (PLN + TDN)', True),
            ('Periocular Measurements', True),
            ('2D Proptosis Estimator', True),
        ]

        def _try_import(mod_path, name):
            try:
                __import__(mod_path)
                return (name, True)
            except ImportError:
                return (name, False)

        modules.append(_try_import('timm', 'timm (ViT backbone)'))

        try:
            from models.proptosis_zoedepth import ZoeDepthExophthalmometer
            modules.append(('ZoeDepth Hertel Estimator', True))
        except ImportError:
            modules.append(('ZoeDepth Hertel Estimator', False))

        try:
            from models.cas_losses import CompositionalAUCLoss
            modules.append(('Compositional AUC Loss (TAOD-Net)', True))
        except ImportError:
            modules.append(('Compositional AUC Loss (TAOD-Net)', False))

        try:
            from models.cas_detector import CASEstimator
            modules.append(('CAS Sign Detector', True))
        except ImportError:
            modules.append(('CAS Sign Detector', False))

        try:
            from models.ocular_seg import OcularSegNet
            modules.append(('Ocular Segmentation (DSR-Net)', True))
        except ImportError:
            modules.append(('Ocular Segmentation (DSR-Net)', False))

        try:
            from models.dual_branch_cas import DualBranchCASClassifier
            modules.append(('Dual-Branch CAS (TBRM-Net)', True))
        except ImportError:
            modules.append(('Dual-Branch CAS (TBRM-Net)', False))

        for name, ok in modules:
            row = tk.Frame(self._sys_modules_frame, bg=C['card'])
            row.pack(fill='x', pady=1)
            mark = "✓" if ok else "✗"
            color = C['success'] if ok else C['danger']
            tk.Label(row, text=f"  {mark}", font=F['body_bold'],
                     bg=C['card'], fg=color, width=3).pack(side='left')
            tk.Label(row, text=name, font=F['small'],
                     bg=C['card'], fg=C['text_dim']).pack(side='left')

        # Trained models
        for w in self._sys_models_frame.winfo_children():
            w.destroy()

        search_dirs = [
            USER_DATA_DIR / "outputs" / "models",
            USER_DATA_DIR / "outputs" / "cas_models",
            USER_DATA_DIR / "outputs" / "hertel_models",
            USER_DATA_DIR / "outputs" / "seg_models",
            Path("outputs") / "models",
        ]
        found_any = False
        for d in search_dirs:
            if d.is_dir():
                for pth in sorted(list(d.glob("*.pth")) + list(d.glob("*.pt"))):
                    size_mb = pth.stat().st_size / 1024 / 1024
                    row = tk.Frame(self._sys_models_frame, bg=C['card'])
                    row.pack(fill='x', pady=1)
                    tk.Label(row, text=f"  {pth.name}", font=F['mono_sm'],
                             bg=C['card'], fg=C['text']).pack(side='left')
                    tk.Label(row, text=f"({size_mb:.1f} MB)", font=F['tiny'],
                             bg=C['card'], fg=C['text_muted']).pack(side='left', padx=10)
                    tk.Label(row, text=str(pth.parent), font=F['tiny'],
                             bg=C['card'], fg=C['text_muted']).pack(side='left')
                    found_any = True

        if not found_any:
            tk.Label(self._sys_models_frame, text="  No trained models found.",
                     font=F['small'], bg=C['card'], fg=C['text_muted']).pack(anchor='w')

        self.status_text.set("System info refreshed")

    # ══════════════════════════════════════════════════════════
    # BATCH PAGE
    # ══════════════════════════════════════════════════════════

    def _build_batch_page(self):
        _, content = self._make_page('batch')
        self._page_header(content, "Batch Analysis",
                         "Analyze multiple photos at once")

        ctrl = tk.Frame(content, bg=C['bg'])
        ctrl.pack(fill='x', pady=10)
        self._action_button(ctrl, "  📂  Select Folder  ",
                            self._run_batch).pack(side='left')
        self.export_csv_btn = tk.Button(
            ctrl, text="  📄  Export CSV  ", font=F['body'],
            bg=C['border'], fg=C['text'], bd=0, padx=15, pady=8,
            cursor='hand2', state='disabled', command=self._export_batch_csv)
        self.export_csv_btn.pack(side='left', padx=10)

        # Table header
        table = tk.Frame(content, bg=C['card'],
                         highlightbackground=C['border'], highlightthickness=1)
        table.pack(fill='both', expand=True, pady=10)

        header = tk.Frame(table, bg=C['border'])
        header.pack(fill='x')
        self._batch_columns = [
            ("File", 200), ("Assessment", 160),
            ("Retraction", 90), ("Hertel", 100),
            ("Exo Index", 80), ("Confidence", 80)]
        for text, width in self._batch_columns:
            tk.Label(header, text=text, font=F['tiny'], width=width // 8,
                     bg=C['border'], fg=C['text'], anchor='w',
                     padx=8, pady=4).pack(side='left')

        # Scrollable table body
        self.batch_canvas = tk.Canvas(table, bg=C['card'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(table, orient='vertical',
                                  command=self.batch_canvas.yview)
        self.batch_results_frame = tk.Frame(self.batch_canvas, bg=C['card'])
        self.batch_results_frame.bind('<Configure>',
            lambda e: self.batch_canvas.configure(
                scrollregion=self.batch_canvas.bbox('all')))
        self.batch_canvas.create_window(
            (0, 0), window=self.batch_results_frame, anchor='nw')
        self.batch_canvas.configure(yscrollcommand=scrollbar.set)
        self.batch_canvas.pack(side='left', fill='both', expand=True)
        scrollbar.pack(side='right', fill='y')

        self.batch_summary = tk.Label(content, text="", font=F['body'],
                                       bg=C['bg'], fg=C['text_dim'])
        self.batch_summary.pack(anchor='w', pady=5)

    def _run_batch(self):
        model_path = self.model_path.get()
        if not model_path or not Path(model_path).exists():
            messagebox.showerror("Error",
                                 "Please select a trained model first (Predict tab).")
            return
        folder = filedialog.askdirectory(title="Select Folder with Patient Photos")
        if folder:
            self._batch_results.clear()
            self.export_csv_btn.configure(state='disabled')
            threading.Thread(target=self._batch_worker,
                             args=(folder, model_path), daemon=True).start()

    def _batch_worker(self, folder, model_path):
        try:
            os.chdir(str(USER_DATA_DIR))
            if self.predictor is None or self.predictor.model_path != model_path:
                from ted_config import Config
                seg_model, cas_dir, hertel_model = self._find_optional_models()
                self.predictor = _CachedPredictor(
                    model_path, Config(),
                    hertel_model_path=hertel_model,
                    cas_model_dir=cas_dir,
                    seg_model_path=seg_model,
                )

            images = sorted(p for p in Path(folder).iterdir()
                            if p.suffix.lower() in IMAGE_EXTS)
            self.msg_queue.put(('batch_clear', None, None))

            for i, img in enumerate(images):
                self.msg_queue.put(('status',
                    f"Processing {i+1}/{len(images)}: {img.name}", None))
                result = self.predictor.predict(str(img), generate_heatmap=False)
                if 'error' not in result:
                    ca = result['combined_assessment']
                    m = result['measurements']
                    prop = result.get('proptosis_2d', {})
                    r_h = prop.get('right_hertel_estimated_mm', 0)
                    l_h = prop.get('left_hertel_estimated_mm', 0)
                    data = {
                        'file': img.name,
                        'assessment': ca['final_assessment'],
                        'retraction': f"{m.get('max_lid_retraction_mm', 0):.1f}mm",
                        'hertel': f"R:{r_h:.0f} L:{l_h:.0f}",
                        'exo': f"{m.get('max_exophthalmos_index', 0):.1f}mm",
                        'confidence': ca['confidence_level'],
                    }
                else:
                    data = {'file': img.name, 'assessment': 'Error',
                            'retraction': '—', 'hertel': '—',
                            'exo': '—', 'confidence': '—'}
                self.msg_queue.put(('batch_row', data, None))

            # Summary stats
            self.msg_queue.put(('batch_done', len(images), None))
            self.msg_queue.put(('status',
                f"Batch complete: {len(images)} images", None))
        except Exception as e:
            self.msg_queue.put(('status', f"Error: {e}", None))

    def _add_batch_row(self, data):
        self._batch_results.append(data)
        row = tk.Frame(self.batch_results_frame, bg=C['card'])
        row.pack(fill='x')
        color = severity_color(data['assessment'])
        for text, fg, width in [
            (data['file'], C['text'], 200),
            (data['assessment'], color, 160),
            (data['retraction'], C['text_dim'], 90),
            (data['hertel'], C['text_dim'], 100),
            (data['exo'], C['text_dim'], 80),
            (data['confidence'], C['text_dim'], 80),
        ]:
            tk.Label(row, text=text, font=F['small'], width=width // 8,
                     bg=C['card'], fg=fg, anchor='w',
                     padx=8, pady=3).pack(side='left')

    def _export_batch_csv(self):
        if not self._batch_results:
            return
        path = filedialog.asksaveasfilename(
            title="Export Batch Results", defaultextension=".csv",
            filetypes=[("CSV", "*.csv"), ("All", "*.*")],
            initialfile=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        if not path:
            return
        try:
            with open(path, 'w', newline='') as f:
                writer = csv.DictWriter(f,
                    fieldnames=['file', 'assessment', 'retraction', 'hertel', 'exo', 'confidence'])
                writer.writeheader()
                writer.writerows(self._batch_results)
            self.status_text.set(f"CSV exported: {Path(path).name}")
        except Exception as e:
            messagebox.showerror("Error", f"Export failed: {e}")

    # ══════════════════════════════════════════════════════════
    # MESSAGE QUEUE  (thread → UI)
    # ══════════════════════════════════════════════════════════

    def _poll_queue(self):
        try:
            while True:
                msg_type, data, extra = self.msg_queue.get_nowait()

                if msg_type == 'train_log':
                    if extra:
                        self.train_log.insert('end', data, extra)
                    else:
                        self.train_log.insert('end', data)
                    self.train_log.see('end')

                elif msg_type == 'progress':
                    self.train_progress['value'] = data

                elif msg_type == 'train_done':
                    self.train_btn.configure(state='normal')
                    self.stop_btn.configure(state='disabled')
                    self.is_training = False
                    self.predictor = None  # force reload with new GO + Hertel models

                elif msg_type == 'model_ready':
                    self.model_path.set(data)
                    self.status_text.set(f"Model ready: {Path(data).name}")

                elif msg_type == 'pipeline_status':
                    self.pipeline_status.configure(text=data)

                elif msg_type == 'predict_result':
                    self._display_prediction(data, extra)

                elif msg_type == 'predict_error':
                    self.diag_result.configure(
                        text=f"Error: {data}", fg=C['danger'])
                    self.status_text.set("Prediction failed")

                elif msg_type == 'batch_clear':
                    for w in self.batch_results_frame.winfo_children():
                        w.destroy()
                    self._batch_results.clear()

                elif msg_type == 'batch_row':
                    self._add_batch_row(data)

                elif msg_type == 'batch_done':
                    n = data
                    res = self._batch_results
                    n_healthy = sum(1 for d in res if 'Healthy' in d.get('assessment', ''))
                    n_mild = sum(1 for d in res if 'Mild' in d.get('assessment', ''))
                    n_mod = sum(1 for d in res
                                if 'Moderate' in d.get('assessment', '')
                                or 'Severe' in d.get('assessment', ''))
                    self.batch_summary.configure(
                        text=f"Complete: {n} images  •  "
                             f"Healthy: {n_healthy}  •  Mild: {n_mild}  •  "
                             f"Mod-Severe: {n_mod}")
                    self.export_csv_btn.configure(state='normal')

                # ── CAS training messages ──
                elif msg_type == 'cas_log':
                    if extra:
                        self.cas_log.insert('end', data, extra)
                    else:
                        self.cas_log.insert('end', data)
                    self.cas_log.see('end')

                elif msg_type == 'cas_progress':
                    self.cas_progress['value'] = data

                elif msg_type == 'cas_done':
                    self.cas_train_btn.configure(state='normal')
                    self.cas_stop_btn.configure(state='disabled')
                    self.is_training_cas = False
                    self.predictor = None  # force reload with new CAS models

                # ── Hertel training messages ──
                elif msg_type == 'hertel_log':
                    if extra:
                        self.hertel_log.insert('end', data, extra)
                    else:
                        self.hertel_log.insert('end', data)
                    self.hertel_log.see('end')

                elif msg_type == 'hertel_progress':
                    self.hertel_progress['value'] = data

                elif msg_type == 'hertel_done':
                    self.hertel_train_btn.configure(state='normal')
                    self.hertel_stop_btn.configure(state='disabled')
                    self.is_training_hertel = False
                    self.predictor = None  # force reload with new Hertel model

                # ── Segmentation training messages ──
                elif msg_type == 'seg_log':
                    if extra:
                        self.seg_log.insert('end', data, extra)
                    else:
                        self.seg_log.insert('end', data)
                    self.seg_log.see('end')

                elif msg_type == 'seg_progress':
                    self.seg_progress['value'] = data

                elif msg_type == 'seg_done':
                    self.seg_train_btn.configure(state='normal')
                    self.seg_stop_btn.configure(state='disabled')
                    self.is_training_seg = False
                    self.predictor = None  # force reload with new seg model

                elif msg_type == 'status':
                    self.status_text.set(data)

        except queue.Empty:
            pass
        self.after(100, self._poll_queue)


# ═══════════════════════════════════════════════════════════════
# CACHED PREDICTOR
# ═══════════════════════════════════════════════════════════════

class _CachedPredictor:
    """Keeps model loaded between predictions to avoid reload overhead."""
    def __init__(self, model_path, config,
                 hertel_model_path=None, cas_model_dir=None, seg_model_path=None):
        from inference.predict import TEDPredictor
        self.predictor = TEDPredictor(
            model_path=model_path, config=config,
            hertel_model_path=hertel_model_path,
            cas_model_dir=cas_model_dir,
            seg_model_path=seg_model_path,
        )
        self.model_path = model_path
        self.seg_model_path = seg_model_path
        self.cas_model_dir = cas_model_dir

    def predict(self, image_path, generate_heatmap=True):
        return self.predictor.predict(image_path, generate_heatmap=generate_heatmap)


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    app = TEDDetectorApp()
    try:
        app.tk.call('tk', 'scaling', 2.0)
    except Exception:
        pass
    app.mainloop()


if __name__ == "__main__":
    main()
