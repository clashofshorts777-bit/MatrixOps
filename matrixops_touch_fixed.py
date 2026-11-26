"""
MatrixOps - touch-style interface (size picker, on-screen keypad, live results) (Milestone 3 backend with Milestone 4 fixes D1, D2, D3)
Tkinter GUI integrated with a pure-Python matrix computation backend.
Run: python matrixops_touch_fixed.py
No third-party packages required (Tkinter is included with most Python installations).

Fixed version — the bugs fixed are marked with FIX comments in the code:
per-column pivot tolerance, tiny-value display, keypad input guards,
active-cell handling on swap/resize/single-op, Linux scrolling.
"""
import math
import random
import tkinter as tk
from tkinter import ttk, messagebox

EPSILON = 1e-12
OVERFLOW_MESSAGE = "The result is too large to represent (numeric overflow)."

# Look and feel
THEME_DEEP = "#07201F"
THEME_MINT = "#1DD3B0"
THEME_BG = "#F2FBF9"
THEME_WHITE = "#FFFFFF"
THEME_BORDER = "#BFE9DF"
THEME_GRAY = "#D5E4E0"
THEME_TEXT_DEEP = "#0B6B58"
THEME_ACTIVE = "#BDF2E4"
THEME_PICK = "#DDF5EF"
THEME_TILE = "#E4F8F3"

class MatrixError(ValueError):
    """Raised for invalid matrix data or mathematically invalid operations."""

def _tolerance(M, col=None):
    """Pivot tolerance for one column.

    FIX (was D1, wrong): the old code used one tolerance for the whole
    matrix, EPSILON * max(abs(x)) over *all* entries.  Any matrix whose
    entries span more than ~1e12 then looked singular, e.g.
    [[1, 1e12], [0, 1]] (true det = 1) and [[1e9, 0], [0, 1e-9]]
    (true det = 1) both returned det = 0 and raised "singular" for the
    inverse, because the legitimate pivot 1 / 1e-9 was <= the global
    tolerance 1.  A pivot must be judged against its own column, not
    against an unrelated large entry elsewhere in the matrix.
    With col=None the old whole-matrix value is kept for callers that
    still want it; determinant()/inverse() now pass the column.
    """
    if col is None:
        return EPSILON * max(abs(x) for row in M for x in row)
    return EPSILON * max(abs(M[r][col]) for r in range(col, len(M)))

def _check_finite(result):
    """D2 fix: reject results that overflowed to infinity/NaN with a clear message."""
    values = [result] if isinstance(result, (int, float)) else (x for row in result for x in row)
    for x in values:
        if not math.isfinite(x):
            raise MatrixError(OVERFLOW_MESSAGE)
    return result

def validate_matrix(matrix):
    if not matrix or not matrix[0]:
        raise MatrixError("Matrix must have at least one row and one column.")
    cols = len(matrix[0])
    for row in matrix:
        if len(row) != cols:
            raise MatrixError("All rows must have the same number of values.")
        for value in row:
            # FIX: bool is a subclass of int, so True/False used to pass
            # as 1/0. Reject it explicitly.
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise MatrixError("Matrix values must be finite numbers.")
    return len(matrix), cols

def parse_matrix(text, name="Matrix"):
    rows = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        try:
            # FIX: float() accepts underscores ("1_000" -> 1000.0), which
            # is not a number a user typed into a matrix cell. Reject them.
            tokens = line.replace(",", " ").split()
            if any("_" in token for token in tokens):
                raise ValueError("underscore in number")
            row = [float(token) for token in tokens]
        except ValueError:
            raise MatrixError(f"{name}: enter only numeric values, separated by spaces or commas.")
        rows.append(row)
    if not rows:
        raise MatrixError(f"{name}: enter at least one row of values.")
    validate_matrix(rows)
    return rows

def fmt(x):
    if math.isnan(x):
        return "undefined"
    if math.isinf(x):
        return "overflow" if x > 0 else "-overflow"
    # FIX (was: tiny values shown as 0): abs(x - round(x)) < 1e-10 is true
    # for every |x| < 1e-10, so fmt(1e-12) returned "0" — a real inverse
    # entry of 1e-12 was displayed as 0 in the result grid, the trace
    # and in _set_matrix(). Show tiny non-zero values in scientific form.
    if x != 0 and abs(x) < 1e-10:
        return f"{x:.6g}"
    if abs(x - round(x)) < 1e-10:
        # FIX: a 20-digit integer string overflows the 8-wide result tile;
        # use scientific form once the integer no longer fits on screen.
        return str(int(round(x))) if abs(x) < 1e15 else f"{x:.6g}"
    return f"{x:.6g}"

def fmt_scalar(x):
    """Format a single number (determinant, pivot, factor) without hiding tiny values such as 1e-14."""
    if x != 0 and math.isfinite(x) and abs(x) < 1e-10:
        return f"{x:.6g}"
    return fmt(x)

def matrix_text(M):
    return "\n".join("[ " + "   ".join(fmt(float(x)) for x in row) + " ]" for row in M)

def add(A, B):
    ra, ca = validate_matrix(A); rb, cb = validate_matrix(B)
    if (ra, ca) != (rb, cb):
        raise MatrixError("Addition requires A and B to have equal dimensions.")
    return _check_finite([[A[i][j] + B[i][j] for j in range(ca)] for i in range(ra)])

def subtract(A, B):
    ra, ca = validate_matrix(A); rb, cb = validate_matrix(B)
    if (ra, ca) != (rb, cb):
        raise MatrixError("Subtraction requires A and B to have equal dimensions.")
    return _check_finite([[A[i][j] - B[i][j] for j in range(ca)] for i in range(ra)])

def multiply(A, B, trace=None):
    ra, ca = validate_matrix(A); rb, cb = validate_matrix(B)
    if ca != rb:
        raise MatrixError("Multiplication requires columns of A to equal rows of B.")
    columns_b = list(zip(*B))
    result = [[0.0 for _ in range(cb)] for _ in range(ra)]
    for i in range(ra):
        row = A[i]
        for j in range(cb):
            col = columns_b[j]
            total = 0.0
            for a, b in zip(row, col):
                total += a * b
            result[i][j] = total
            if trace is not None:  # D3 fix: trace text is built only when requested
                terms = " + ".join(f"{fmt(a)}×{fmt(b)}" for a, b in zip(row, col))
                trace.append(f"C[{i+1},{j+1}] = {terms} = {fmt(total)}")
    return _check_finite(result)

def transpose(A, trace=None):
    r, c = validate_matrix(A)
    result = [[A[i][j] for i in range(r)] for j in range(c)]
    if trace is not None:
        trace.append(f"Transpose: rows and columns are exchanged ({r}×{c} becomes {c}×{r}).")
        for i in range(r):
            for j in range(c):
                trace.append(f"Aᵀ[{j+1},{i+1}] = A[{i+1},{j+1}] = {fmt(A[i][j])}")
    return _check_finite(result)

def _square(A):
    r, c = validate_matrix(A)
    if r != c:
        raise MatrixError("Determinant and inverse require a square matrix.")
    return [[float(x) for x in row] for row in A]

def determinant(A, trace=None):
    M = _square(A); n = len(M); det = 1.0; sign = 1.0
    if trace is not None:
        trace.append("Method: Gaussian elimination with partial pivoting.")
        trace.append("The determinant is the product of diagonal pivots, adjusted for row-swap sign.")
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(M[r][col]))
        tol = _tolerance(M, col)  # FIX: per-column tolerance (see _tolerance)
        if abs(M[pivot][col]) <= tol:
            if trace is not None: trace.append(f"Column {col+1}: pivot is approximately zero; determinant = 0.")
            return 0.0
        if pivot != col:
            M[col], M[pivot] = M[pivot], M[col]; sign *= -1
            if trace is not None: trace.append(f"Swap rows {col+1} and {pivot+1}; sign becomes {int(sign)}.")
        pv = M[col][col]; det *= pv
        if trace is not None: trace.append(f"Pivot at row {col+1}, column {col+1}: {fmt_scalar(pv)}.")
        for row in range(col+1, n):
            factor = M[row][col] / pv
            for j in range(col+1, n): M[row][j] -= factor * M[col][j]
            M[row][col] = 0.0
            if trace is not None:
                trace.append(f"Eliminate row {row+1} using factor {fmt(factor)}.")
                trace.append("    " + matrix_text(M).replace("\n", "\n    "))
    result = _check_finite(sign * det)
    if trace is not None: trace.append(f"det(A) = row-swap sign × pivot product = {fmt(sign)} × {fmt_scalar(det)} = {fmt_scalar(result)}.")
    return result

def inverse(A, trace=None):
    M = _square(A); n = len(M)
    aug = [M[i] + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if trace is not None:
        trace.append("Method: Gauss–Jordan elimination with partial pivoting.")
        trace.append("Augment A with the identity matrix; reduce the left side to identity.")
        trace.append(matrix_text(aug))
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        tol = _tolerance(aug, col)  # FIX: per-column tolerance (see _tolerance)
        if abs(aug[pivot][col]) <= tol:
            raise MatrixError("Matrix is singular (or numerically singular); inverse does not exist.")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
            if trace is not None: trace.append(f"Swap rows {col+1} and {pivot+1}.")
        pv = aug[col][col]
        aug[col] = [x / pv for x in aug[col]]
        if trace is not None:
            trace.append(f"Normalize pivot row {col+1} by dividing by {fmt_scalar(pv)}.")
            trace.append(matrix_text(aug))
        for row in range(n):
            if row != col:
                factor = aug[row][col]
                aug[row] = [aug[row][j] - factor * aug[col][j] for j in range(2*n)]
                if trace is not None:
                    trace.append(f"Eliminate column {col+1} from row {row+1} (factor {fmt(factor)}).")
                    trace.append(matrix_text(aug))
    if trace is not None: trace.append("The right half of the final augmented matrix is A⁻¹.")
    return _check_finite([row[n:] for row in aug])

OPERATIONS = {
    "Addition": (add, 2),
    "Subtraction": (subtract, 2),
    "Multiplication": (multiply, 2),
    "Transpose": (transpose, 1),
    "Determinant": (determinant, 1),
    "Inverse": (inverse, 1),
}

class MatrixOpsApp:
    MAX_DIM = 8
    OP_SYMBOLS = {"Addition": "+", "Subtraction": "−", "Multiplication": "×",
                  "Transpose": "Aᵀ", "Determinant": "|A|", "Inverse": "A⁻¹"}

    def __init__(self, root):
        self.root = root
        root.title("MatrixOps | Touch Edition")
        root.geometry("1180x920")
        root.minsize(980, 700)
        root.configure(bg=THEME_BG)
        self.operation = tk.StringVar(value="Addition")
        self.typing = tk.StringVar(value="Tap a cell, then use the keypad or your keyboard.")
        self.panels = {}
        self.op_buttons = {}
        self.live = tk.IntVar(value=1)
        self._after_id = None
        self.last_result = None
        self.last_text = ""
        self.active = None
        self._apply_theme()
        self._build()

    # ---------- styling helpers ----------
    def _apply_theme(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Vertical.TScrollbar", background=THEME_MINT, troughcolor=THEME_BG, arrowcolor=THEME_DEEP)

    def _btn(self, parent, text, command, primary=False, small=False):
        bg = THEME_MINT if primary else THEME_DEEP
        fg = THEME_DEEP if primary else THEME_WHITE
        return tk.Button(parent, text=text, command=command, bg=bg, fg=fg,
                         activebackground=(THEME_DEEP if primary else THEME_MINT),
                         activeforeground=(THEME_WHITE if primary else THEME_DEEP),
                         relief="flat", bd=0, cursor="hand2",
                         padx=(10 if small else 22), pady=(4 if small else 10),
                         font=("Segoe UI", 10 if small else 12, "bold"))

    def _step_label(self, parent, number, text):
        row = tk.Frame(parent, bg=THEME_BG); row.pack(anchor="w", pady=(10, 6))
        tk.Label(row, text=str(number), bg=THEME_DEEP, fg=THEME_MINT, width=2, font=("Segoe UI", 12, "bold")).pack(side="left")
        tk.Label(row, text=text, bg=THEME_BG, fg=THEME_DEEP, font=("Segoe UI", 13, "bold")).pack(side="left", padx=8)

    # ---------- layout ----------
    def _build(self):
        header = tk.Frame(self.root, bg=THEME_DEEP, padx=20, pady=10); header.pack(fill="x")
        title_row = tk.Frame(header, bg=THEME_DEEP); title_row.pack(anchor="w")
        tk.Label(title_row, text="Matrix", bg=THEME_DEEP, fg=THEME_WHITE, font=("Segoe UI", 24, "bold")).pack(side="left")
        tk.Label(title_row, text="Ops", bg=THEME_DEEP, fg=THEME_MINT, font=("Segoe UI", 24, "bold")).pack(side="left")
        tk.Label(header, text="Tap to size • Tap to type • Watch every step", bg=THEME_DEEP, fg=THEME_MINT, font=("Segoe UI", 10)).pack(anchor="w")
        tk.Frame(self.root, bg=THEME_MINT, height=4).pack(fill="x")

        canvas = tk.Canvas(self.root, bg=THEME_BG, highlightthickness=0)
        vsb = ttk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y"); canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(canvas, bg=THEME_BG, padx=22, pady=8)
        window = canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
        # FIX: <MouseWheel> never fires on Linux (Tk reports the wheel
        # there as Button-4 / Button-5), so scrolling did nothing on
        # Linux. Bind both: MouseWheel for Windows/macOS, Button-4/5
        # for Linux.
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))
        canvas.bind_all("<Button-4>", lambda e: canvas.yview_scroll(-1, "units"))
        canvas.bind_all("<Button-5>", lambda e: canvas.yview_scroll(1, "units"))
        self.root.bind("<Control-Return>", lambda e: self.calculate())

        # Step 1: operation tiles
        self._step_label(body, 1, "Choose an operation")
        bar = tk.Frame(body, bg=THEME_BG); bar.pack(anchor="w")
        for op in OPERATIONS:
            b = tk.Button(bar, text=f"{self.OP_SYMBOLS[op]}\n{op}", command=lambda o=op: self._select_op(o),
                          relief="flat", bd=0, cursor="hand2", width=13, padx=6, pady=10, justify="center",
                          font=("Segoe UI", 12, "bold"))
            b.pack(side="left", padx=(0, 10)); self.op_buttons[op] = b

        # Step 2: matrices
        self._step_label(body, 2, "Pick the size, then tap in your numbers")
        self.cards = tk.Frame(body, bg=THEME_BG); self.cards.pack(fill="x")
        self.cards.columnconfigure(0, weight=1); self.cards.columnconfigure(1, weight=1)
        self._make_card("A", "Matrix A", 0)
        self._make_card("B", "Matrix B", 1)

        # On-screen keypad
        pad_card = tk.Frame(body, bg=THEME_WHITE, highlightthickness=1, highlightbackground=THEME_BORDER)
        pad_card.pack(anchor="w", pady=(12, 0))
        pad_head = tk.Frame(pad_card, bg=THEME_DEEP); pad_head.pack(fill="x")
        tk.Label(pad_head, textvariable=self.typing, bg=THEME_DEEP, fg=THEME_WHITE, font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=12, pady=6)
        keys = tk.Frame(pad_card, bg=THEME_WHITE); keys.pack(padx=12, pady=10)
        layout = [["7", "8", "9", "⌫"], ["4", "5", "6", "±"], ["1", "2", "3", "."], ["0", "e", "Clear", "Next ▸"]]
        for r, row in enumerate(layout):
            for c, k in enumerate(row):
                accent = k in ("⌫", "±", "Clear", "Next ▸", "e")
                b = tk.Button(keys, text=k, command=lambda key=k: self._key(key), width=6, height=1, relief="flat", bd=0,
                              cursor="hand2", font=("Segoe UI", 15, "bold"),
                              bg=(THEME_DEEP if accent else THEME_BG), fg=(THEME_WHITE if accent else THEME_DEEP),
                              activebackground=THEME_MINT, activeforeground=THEME_DEEP)
                b.grid(row=r, column=c, padx=4, pady=4, ipady=6)

        # Step 3: actions and result
        self._step_label(body, 3, "See the answer")
        actions = tk.Frame(body, bg=THEME_BG); actions.pack(fill="x")
        self._btn(actions, "Calculate", self.calculate, primary=True).pack(side="left")
        self._btn(actions, "Load Example", self.load_example).pack(side="left", padx=8)
        self._btn(actions, "Clear All", self.clear).pack(side="left")
        tk.Checkbutton(actions, text="Live result", variable=self.live, command=self._on_change, bg=THEME_BG, fg=THEME_DEEP,
                       activebackground=THEME_BG, activeforeground=THEME_DEEP, selectcolor=THEME_WHITE,
                       font=("Segoe UI", 12, "bold"), cursor="hand2").pack(side="left", padx=(16, 0))
        tools = tk.Frame(body, bg=THEME_BG); tools.pack(fill="x", pady=(8, 6))
        self._btn(tools, "Swap A ⇄ B", self._swap, small=True).pack(side="left")
        self._btn(tools, "Use Result as A", self._use_result, small=True).pack(side="left", padx=6)
        self._btn(tools, "Copy Result", self._copy_result, small=True).pack(side="left")
        self.status = tk.StringVar(value="Ready. Fill the matrices and the answer appears here.")
        tk.Label(body, textvariable=self.status, bg=THEME_BG, fg=THEME_TEXT_DEEP, font=("Segoe UI", 10), wraplength=1000, justify="left").pack(anchor="w", pady=(0, 6))

        out_row = tk.Frame(body, bg=THEME_BG); out_row.pack(fill="x", pady=(0, 18))
        out_row.columnconfigure(0, weight=1); out_row.columnconfigure(1, weight=2)
        rf = tk.Frame(out_row, bg=THEME_WHITE, highlightthickness=1, highlightbackground=THEME_BORDER)
        tf = tk.Frame(out_row, bg=THEME_WHITE, highlightthickness=1, highlightbackground=THEME_BORDER)
        rf.grid(row=0, column=0, sticky="nsew", padx=(0, 8)); tf.grid(row=0, column=1, sticky="nsew", padx=(8, 0))
        for frame, label in ((rf, "Result"), (tf, "Algorithm trace")):
            h = tk.Frame(frame, bg=THEME_DEEP); h.pack(fill="x")
            tk.Label(h, text=label, bg=THEME_DEEP, fg=THEME_WHITE, font=("Segoe UI", 12, "bold")).pack(anchor="w", padx=12, pady=6)
        self.result_box = tk.Frame(rf, bg=THEME_WHITE, padx=14, pady=14); self.result_box.pack(fill="both", expand=True)
        self.trace = tk.Text(tf, wrap="word", height=14, font=("Consolas", 10), state="disabled",
                             bg=THEME_WHITE, fg=THEME_DEEP, relief="flat", padx=10, pady=8)
        sy = ttk.Scrollbar(tf, orient="vertical", command=self.trace.yview); self.trace.configure(yscrollcommand=sy.set)
        sy.pack(side="right", fill="y"); self.trace.pack(side="left", fill="both", expand=True)

        self.load_example()
        self._select_op("Addition")
        self._set_active("A", 0, 0)
        self._cancel_pending(); self._live_update()

    def _make_card(self, key, title, column):
        card = tk.Frame(self.cards, bg=THEME_WHITE, highlightthickness=1, highlightbackground=THEME_BORDER)
        card.grid(row=0, column=column, sticky="nsew", padx=(0, 10) if column == 0 else (10, 0))
        head = tk.Frame(card, bg=THEME_DEEP); head.pack(fill="x")
        tk.Label(head, text=title, bg=THEME_DEEP, fg=THEME_WHITE, font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=8)
        size_row = tk.Frame(card, bg=THEME_WHITE); size_row.pack(anchor="w", padx=12, pady=(10, 4))
        picker = tk.Frame(size_row, bg=THEME_WHITE); picker.pack(side="left")
        info = tk.Frame(size_row, bg=THEME_WHITE); info.pack(side="left", padx=16)
        size_label = tk.Label(info, text="3 × 3", bg=THEME_WHITE, fg=THEME_DEEP, font=("Segoe UI", 26, "bold")); size_label.pack(anchor="w")
        tk.Label(info, text="Tap a square to choose\nrows × columns", bg=THEME_WHITE, fg=THEME_TEXT_DEEP, font=("Segoe UI", 10), justify="left").pack(anchor="w")
        squares = []
        for i in range(self.MAX_DIM):
            row = []
            for j in range(self.MAX_DIM):
                sq = tk.Frame(picker, width=17, height=17, bg=THEME_GRAY, cursor="hand2")
                sq.grid(row=i, column=j, padx=1, pady=1)
                sq.bind("<Enter>", lambda e, k=key, a=i + 1, b=j + 1: self._paint_picker(k, a, b))
                sq.bind("<Button-1>", lambda e, k=key, a=i + 1, b=j + 1: self._set_size(k, a, b))
                row.append(sq)
            squares.append(row)
        picker.bind("<Leave>", lambda e, k=key: self._paint_picker(k, self.panels[k]["r"], self.panels[k]["c"]))
        grid_frame = tk.Frame(card, bg=THEME_WHITE); grid_frame.pack(padx=10, pady=10)
        btns = tk.Frame(card, bg=THEME_WHITE); btns.pack(anchor="w", padx=12, pady=(0, 12))
        for text, mode in (("Clear", "clear"), ("All 0", "zero"), ("All 1", "one"), ("Random", "random")):
            self._btn(btns, text, lambda k=key, m=mode: self._fill(k, m), small=True).pack(side="left", padx=(0, 6))
        self.panels[key] = {"frame": card, "grid": grid_frame, "picker": squares, "size_label": size_label,
                            "r": 3, "c": 3, "entries": [],
                            "vars": [[self._new_var() for _ in range(3)] for _ in range(3)]}
        self._refresh_card(key)

    # ---------- size picker and grid ----------
    def _paint_picker(self, key, rows, cols):
        p = self.panels[key]
        for i, row in enumerate(p["picker"]):
            for j, square in enumerate(row):
                square.configure(bg=THEME_MINT if (i < rows and j < cols) else THEME_GRAY)
        p["size_label"].configure(text=f"{rows} × {cols}")

    def _refresh_card(self, key):
        p = self.panels[key]
        self._paint_picker(key, p["r"], p["c"])
        self._draw_grid(key)

    def _set_size(self, key, r, c):
        p = self.panels[key]
        r = max(1, min(self.MAX_DIM, r)); c = max(1, min(self.MAX_DIM, c))
        if (r, c) != (p["r"], p["c"]):
            old = p["vars"]
            p["vars"] = [[old[i][j] if i < p["r"] and j < p["c"] else self._new_var() for j in range(c)] for i in range(r)]
            p["r"], p["c"] = r, c
            self._draw_grid(key)
            # FIX: _draw_grid destroys the old Entry widgets, so keyboard
            # focus was lost on resize. Put it back on the active cell.
            if self.active and self.active[0] == key and p["entries"]:
                p["entries"][self.active[1]][self.active[2]].focus_set()
            self._on_change()
        self._paint_picker(key, p["r"], p["c"])

    def _draw_grid(self, key):
        p = self.panels[key]
        for child in p["grid"].winfo_children():
            child.destroy()
        width, size = (6, 17) if p["c"] <= 3 else ((5, 15) if p["c"] <= 5 else (4, 13))
        p["entries"] = []
        for i in range(p["r"]):
            row_entries = []
            for j in range(p["c"]):
                entry = tk.Entry(p["grid"], textvariable=p["vars"][i][j], width=width, justify="center",
                                 font=("Consolas", size, "bold"), relief="flat", bg=THEME_BG, fg=THEME_DEEP,
                                 insertbackground=THEME_DEEP, highlightthickness=2,
                                 highlightbackground=THEME_BORDER, highlightcolor=THEME_MINT)
                entry.grid(row=i, column=j, padx=4, pady=4, ipady=8)
                entry.bind("<FocusIn>", lambda e, k=key, a=i, b=j: self._set_active(k, a, b))
                row_entries.append(entry)
            p["entries"].append(row_entries)
        if self.active and self.active[0] == key and (self.active[1] >= p["r"] or self.active[2] >= p["c"]):
            # FIX (was: active = None): shrinking the grid used to drop
            # the active cell entirely, so the keypad then did nothing
            # ("Tap a cell first"). Clamp to the last valid cell instead.
            self.active = (key, min(self.active[1], p["r"] - 1), min(self.active[2], p["c"] - 1))
            self.typing.set(f"Typing in Matrix {key} · row {self.active[1] + 1}, column {self.active[2] + 1}")

    def _set_matrix(self, key, data, exact=False):
        p = self.panels[key]
        r, c = len(data), len(data[0])
        p["r"], p["c"] = r, c
        p["vars"] = []
        for i in range(r):
            row_vars = []
            for j in range(c):
                value = float(data[i][j])
                var = self._new_var()
                var.set("0" if value == 0 else (format(value, ".10g") if exact else fmt(value)))
                row_vars.append(var)
            p["vars"].append(row_vars)
        self._refresh_card(key)

    def _fill(self, key, mode):
        for row in self.panels[key]["vars"]:
            for var in row:
                if mode == "clear": var.set("")
                elif mode == "zero": var.set("0")
                elif mode == "one": var.set("1")
                else: var.set(str(random.randint(-9, 9)))

    def _matrix_from_grid(self, key, label):
        p = self.panels[key]; rows = []
        for i in range(p["r"]):
            tokens = []
            for j in range(p["c"]):
                text = p["vars"][i][j].get().strip()
                if text == "":
                    raise MatrixError(f"{label}: fill every cell (use All 0 to start from zeros).")
                tokens.append(text)
            rows.append(" ".join(tokens))
        return parse_matrix("\n".join(rows), label)

    # ---------- keypad ----------
    def _set_active(self, key, i, j):
        self.active = (key, i, j)
        self.typing.set(f"Typing in Matrix {key} · row {i + 1}, column {j + 1}")

    def _key(self, k):
        if self.active is None:
            self.typing.set("Tap a cell first, then press the keypad.")
            return
        key, i, j = self.active
        var = self.panels[key]["vars"][i][j]
        text = var.get()
        if k == "⌫":
            var.set(text[:-1])
        elif k == "±":
            # FIX (was: toggled the *exponent* sign when "e" was present,
            # so ± on "1e5" gave "1e-5" instead of "-1e5"). ± toggles the
            # sign of the whole number, as on a calculator keypad.
            var.set(text[1:] if text.startswith("-") else "-" + text)
        elif k == "Clear":
            var.set("")
        elif k == "Next ▸":
            self._next_cell()
        elif k == ".":
            # FIX (was: appended "." unconditionally, so the keypad could
            # build "1..5", which then failed to parse). One decimal point
            # per mantissa/exponent part, and never right after "e".
            lower = text.lower()
            if "e" in lower or lower.endswith(("e", "e-", "e+")):
                return  # no decimal point in an exponent
            if "." in lower:
                return
            var.set(text + "0." if text in ("", "-") else text + ".")
        elif k == "e":
            # FIX (was: appended "e" unconditionally, so the keypad could
            # build "e", "1ee5" or "-e"). Only one "e", only after a
            # usable mantissa.
            if "e" in text.lower() or text in ("", "-", ".", "-."):
                return
            var.set(text + k)
        else:
            var.set(text + k)

    def _next_cell(self):
        if self.active is None:
            return
        key, i, j = self.active
        p = self.panels[key]
        j += 1
        if j >= p["c"]:
            j = 0; i += 1
        if i >= p["r"]:
            i = 0; j = 0
            key = "B" if (key == "A" and OPERATIONS[self.operation.get()][1] == 2) else "A"
        self._set_active(key, i, j)
        entries = self.panels[key]["entries"]
        if entries:
            entries[i][j].focus_set()

    # ---------- live update and extra actions ----------
    def _new_var(self):
        var = tk.StringVar()
        var.trace_add("write", self._on_change)
        return var

    def _on_change(self, *args):
        if not self.live.get():
            return
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
        self._after_id = self.root.after(300, self._live_update)

    def _live_update(self):
        self._after_id = None
        if self.live.get():
            self.calculate(silent=True)

    def _cancel_pending(self):
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None

    def _swap(self):
        a, b = self.panels["A"], self.panels["B"]
        old_active = self.active
        for field in ("r", "c", "vars"):
            a[field], b[field] = b[field], a[field]
        self._refresh_card("A"); self._refresh_card("B")
        # FIX (was: active cell was dropped by _draw_grid when it fell
        # outside the new size, leaving the keypad dead). The cell the
        # user was in moves with its matrix, so follow it to the other
        # panel, clamped to that panel's size, and refocus it.
        if old_active is not None:
            new_key = "B" if old_active[0] == "A" else "A"
            p = self.panels[new_key]
            i = min(old_active[1], p["r"] - 1); j = min(old_active[2], p["c"] - 1)
            self._set_active(new_key, i, j)
            if p["entries"]:
                p["entries"][i][j].focus_set()
        self.status.set("Matrix A and Matrix B swapped.")
        self._on_change()

    def _use_result(self):
        if self.last_result is None:
            self.status.set("No matrix result to use yet. Calculate a matrix result first.")
            return
        self._set_matrix("A", self.last_result, exact=True)
        self.status.set("Result copied into Matrix A.")
        self._on_change()

    def _copy_result(self):
        if not self.last_text:
            self.status.set("Nothing to copy yet.")
            return
        self.root.clipboard_clear(); self.root.clipboard_append(self.last_text)
        self.root.update_idletasks()  # FIX: claim the X11 clipboard now, so the copy survives.
        self.status.set("Result copied to the clipboard.")

    # ---------- operations ----------
    def _select_op(self, op):
        self.operation.set(op)
        for name, button in self.op_buttons.items():
            selected = (name == op)
            button.configure(bg=THEME_MINT if selected else THEME_WHITE, fg=THEME_DEEP,
                             activebackground=THEME_MINT, activeforeground=THEME_DEEP)
        frame_b = self.panels["B"]["frame"]
        if OPERATIONS[op][1] == 2:
            frame_b.grid(); self.cards.columnconfigure(1, weight=1)
        else:
            frame_b.grid_remove(); self.cards.columnconfigure(1, weight=0)
            # FIX (was: active stayed on hidden Matrix B, so the keypad
            # typed invisibly into B while the result never changed).
            # Move the active cell back to a visible Matrix A cell.
            if self.active and self.active[0] == "B":
                self._set_active("A", 0, 0)
                entries = self.panels["A"]["entries"]
                if entries:
                    entries[0][0].focus_set()
        self.status.set(f"Selected operation: {op}.")
        self._on_change()

    def _set_text(self, widget, content):
        widget.configure(state="normal"); widget.delete("1.0", "end"); widget.insert("1.0", content); widget.configure(state="disabled")

    def _show_result(self, result=None, message=None):
        for child in self.result_box.winfo_children():
            child.destroy()
        if message is not None:
            tk.Label(self.result_box, text=message, bg=THEME_WHITE, fg=THEME_TEXT_DEEP, font=("Segoe UI", 16, "bold")).pack(anchor="w")
        elif isinstance(result, list):
            holder = tk.Frame(self.result_box, bg=THEME_WHITE); holder.pack(anchor="w")
            for i, row in enumerate(result):
                for j, value in enumerate(row):
                    tk.Label(holder, text=fmt(float(value)), bg=THEME_MINT, fg=THEME_DEEP, width=8, pady=8,
                             font=("Consolas", 15, "bold")).grid(row=i, column=j, padx=3, pady=3)
        elif result is not None:
            tk.Label(self.result_box, text=fmt_scalar(float(result)), bg=THEME_WHITE, fg=THEME_DEEP,
                     font=("Segoe UI", 40, "bold")).pack(anchor="w")

    def calculate(self, silent=False):
        op = self.operation.get(); fn, count = OPERATIONS[op]; trace = []
        try:
            A = self._matrix_from_grid("A", "Matrix A")
            if count == 2:
                B = self._matrix_from_grid("B", "Matrix B")
                result = fn(A, B, trace) if op in ("Multiplication",) else fn(A, B)
            else:
                result = fn(A, trace) if op in ("Transpose", "Determinant", "Inverse") else fn(A)
            if isinstance(result, list):
                result_text = matrix_text(result)
            else:
                result_text = fmt_scalar(float(result))
            self._show_result(result=result)
            self.last_result = result if isinstance(result, list) else None
            self.last_text = result_text
            if not trace:
                if op == "Addition": trace = ["Element-wise addition: C[i,j] = A[i,j] + B[i,j].", "Each pair of corresponding entries is added."]
                elif op == "Subtraction": trace = ["Element-wise subtraction: C[i,j] = A[i,j] − B[i,j].", "Each entry of B is subtracted from the corresponding entry of A."]
            self._set_text(self.trace, "\n".join(trace) if trace else "No trace available.")
            self.status.set(f"{op} completed successfully." if not silent else f"{op}: result updated.")
        except (MatrixError, ValueError, OverflowError) as exc:
            self.last_result = None; self.last_text = ""
            self._show_result(message="No result")
            self._set_text(self.trace, "Calculation stopped because the input or operation was invalid.\n\n" + str(exc))
            if silent:
                self.status.set("Waiting for valid input: " + str(exc))
            else:
                self.status.set("Please correct the input and calculate again.")
                messagebox.showerror("MatrixOps - Input or calculation error", str(exc), parent=self.root)

    def load_example(self):
        self._set_matrix("A", [[4, 7], [2, 6]])
        self._set_matrix("B", [[1, 2], [3, 4]])
        self.status.set("Example matrices loaded. Pick an operation to see the answer.")

    def clear(self):
        self._fill("A", "clear"); self._fill("B", "clear")
        self._cancel_pending(); self.last_result = None; self.last_text = ""
        self._show_result(); self._set_text(self.trace, "")
        self.status.set("Inputs and outputs cleared.")

def main():
    root = tk.Tk()
    MatrixOpsApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
