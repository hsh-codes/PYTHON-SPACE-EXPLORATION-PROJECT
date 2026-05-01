"""
╔══════════════════════════════════════════════════════════╗
║       🚀 Global Space Exploration Dashboard              ║
║   Stack: Tkinter · Pandas · NumPy · Matplotlib · SQLite  ║
╚══════════════════════════════════════════════════════════╝

HOW TO RUN:
  1. Place this file in the SAME folder as Global_Space_Exploration_Dataset.csv
  2. Install dependencies:  pip install pandas matplotlib numpy
  3. Run:  python space_explorer.py
"""

import os
import sys
import sqlite3
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.ticker as mtick

# ─────────────────────────────────────────────
#  CONSTANTS & THEME
# ─────────────────────────────────────────────
CSV_NAME     = "Global_Space_Exploration_Dataset.csv"
DB_NAME      = "space_exploration.db"
TABLE_NAME   = "missions"

BG_DARK      = "#0d1117"
BG_CARD      = "#161b22"
BG_SIDEBAR   = "#010409"
ACCENT       = "#58a6ff"
ACCENT2      = "#3fb950"
ACCENT3      = "#f78166"
ACCENT4      = "#d2a8ff"
TEXT_PRIMARY = "#e6edf3"
TEXT_MUTED   = "#8b949e"
BORDER       = "#30363d"

FONT_TITLE   = ("Segoe UI", 22, "bold")
FONT_HEAD    = ("Segoe UI", 13, "bold")
FONT_BODY    = ("Segoe UI", 10)
FONT_SMALL   = ("Segoe UI", 9)
FONT_MONO    = ("Consolas", 10)

PALETTE = ["#58a6ff","#3fb950","#f78166","#d2a8ff",
           "#ffa657","#79c0ff","#56d364","#ff7b72"]

# ─────────────────────────────────────────────
#  DATABASE LAYER
# ─────────────────────────────────────────────
class Database:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn    = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.cursor  = self.conn.cursor()

    # Load CSV → SQLite (replace each run so data stays fresh)
    def load_dataframe(self, df: pd.DataFrame):
        df.to_sql(TABLE_NAME, self.conn, if_exists="replace", index=True,
                  index_label="row_id")
        self.conn.commit()
        print(f"[DB] Loaded {len(df)} rows into '{TABLE_NAME}'.")

    def query(self, sql: str, params=()):
        try:
            self.cursor.execute(sql, params)
            rows = self.cursor.fetchall()
            cols = [d[0] for d in self.cursor.description]
            return pd.DataFrame(rows, columns=cols)
        except Exception as e:
            print(f"[DB ERROR] {e}\nSQL: {sql}")
            return pd.DataFrame()

    def execute(self, sql: str, params=()):
        self.cursor.execute(sql, params)
        self.conn.commit()

    def close(self):
        self.conn.close()


# ─────────────────────────────────────────────
#  DATA LAYER  (Pandas / NumPy)
# ─────────────────────────────────────────────
class DataManager:
    def __init__(self, csv_path: str, db: Database):
        self.csv_path = csv_path
        self.db       = db
        self.df       = None
        self.num_cols = []
        self.cat_cols = []

    # ── infer column roles automatically ──────
    def _classify_columns(self):
        self.num_cols = list(self.df.select_dtypes(include=[np.number]).columns)
        self.cat_cols = list(self.df.select_dtypes(include=["object","category"]).columns)
        print(f"[DATA] Numeric cols  : {self.num_cols}")
        print(f"[DATA] Categorical   : {self.cat_cols}")

    # ── date column detection ──────────────────
    def _parse_dates(self):
        date_hints = ["date","year","launch","time"]
        for col in self.df.columns:
            if any(h in col.lower() for h in date_hints):
                try:
                    parsed = pd.to_datetime(self.df[col], errors="coerce")
                    if parsed.notna().sum() > len(self.df) * 0.3:
                        self.df[col] = parsed
                        print(f"[DATA] Parsed '{col}' as datetime.")
                except Exception:
                    pass

    def load(self):
        self.df = pd.read_csv(self.csv_path, encoding="utf-8", low_memory=False)
        self.df.columns = [c.strip() for c in self.df.columns]
        self._parse_dates()
        self._classify_columns()
        self.db.load_dataframe(self.df)
        return self.df

    # ── NumPy-powered summary stats ────────────
    def summary_stats(self) -> dict:
        stats = {"total_rows": len(self.df), "total_cols": len(self.df.columns)}
        for col in self.num_cols[:6]:
            arr = self.df[col].dropna().values.astype(float)
            if len(arr):
                stats[col] = {
                    "mean"   : float(np.mean(arr)),
                    "median" : float(np.median(arr)),
                    "std"    : float(np.std(arr)),
                    "min"    : float(np.min(arr)),
                    "max"    : float(np.max(arr)),
                    "q25"    : float(np.percentile(arr, 25)),
                    "q75"    : float(np.percentile(arr, 75)),
                }
        return stats

    # ── SQL-backed aggregation queries ─────────
    def top_categories(self, col: str, n=10) -> pd.DataFrame:
        sql = f"""
            SELECT "{col}", COUNT(*) AS count
            FROM {TABLE_NAME}
            WHERE "{col}" IS NOT NULL AND "{col}" != ''
            GROUP BY "{col}"
            ORDER BY count DESC
            LIMIT {n}
        """
        return self.db.query(sql)

    def yearly_counts(self, date_col: str) -> pd.DataFrame:
        sql = f"""
            SELECT strftime('%Y', "{date_col}") AS year,
                   COUNT(*) AS count
            FROM {TABLE_NAME}
            WHERE "{date_col}" IS NOT NULL
            GROUP BY year
            ORDER BY year
        """
        return self.db.query(sql)

    def numeric_by_category(self, num_col: str, cat_col: str, n=10) -> pd.DataFrame:
        sql = f"""
            SELECT "{cat_col}",
                   AVG(CAST("{num_col}" AS REAL)) AS avg_val,
                   COUNT(*) AS count
            FROM {TABLE_NAME}
            WHERE "{num_col}" IS NOT NULL AND "{cat_col}" IS NOT NULL
            GROUP BY "{cat_col}"
            ORDER BY avg_val DESC
            LIMIT {n}
        """
        return self.db.query(sql)

    def custom_sql(self, sql: str) -> pd.DataFrame:
        return self.db.query(sql)


# ─────────────────────────────────────────────
#  CHART HELPERS
# ─────────────────────────────────────────────
def apply_dark_style(ax, fig):
    fig.patch.set_facecolor(BG_CARD)
    ax.set_facecolor(BG_CARD)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    ax.xaxis.label.set_color(TEXT_MUTED)
    ax.yaxis.label.set_color(TEXT_MUTED)
    ax.title.set_color(TEXT_PRIMARY)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)


def apply_dark_style_multi(axes, fig):
    fig.patch.set_facecolor(BG_CARD)
    for ax in (axes if hasattr(axes, '__iter__') else [axes]):
        ax.set_facecolor(BG_CARD)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8)
        ax.xaxis.label.set_color(TEXT_MUTED)
        ax.yaxis.label.set_color(TEXT_MUTED)
        ax.title.set_color(TEXT_PRIMARY)
        for spine in ax.spines.values():
            spine.set_edgecolor(BORDER)


# ─────────────────────────────────────────────
#  REUSABLE WIDGET FACTORIES
# ─────────────────────────────────────────────
def card(parent, **kwargs):
    return tk.Frame(parent, bg=BG_CARD, relief="flat",
                    highlightbackground=BORDER, highlightthickness=1, **kwargs)

def label(parent, text, font=FONT_BODY, fg=TEXT_PRIMARY, **kwargs):
    return tk.Label(parent, text=text, font=font, fg=fg, bg=parent["bg"], **kwargs)

def btn(parent, text, cmd, color=ACCENT, **kwargs):
    b = tk.Button(parent, text=text, command=cmd,
                  bg=color, fg=BG_DARK, font=("Segoe UI", 10, "bold"),
                  relief="flat", cursor="hand2",
                  activebackground=color, activeforeground=BG_DARK,
                  padx=12, pady=6, **kwargs)
    return b

def separator(parent):
    return tk.Frame(parent, bg=BORDER, height=1)


# ─────────────────────────────────────────────
#  STAT CARD WIDGET
# ─────────────────────────────────────────────
class StatCard(tk.Frame):
    def __init__(self, parent, title, value, color=ACCENT, icon="●"):
        super().__init__(parent, bg=BG_CARD,
                         highlightbackground=color, highlightthickness=1,
                         padx=16, pady=14)
        tk.Label(self, text=f"{icon}  {title}", font=FONT_SMALL,
                 fg=TEXT_MUTED, bg=BG_CARD).pack(anchor="w")
        tk.Label(self, text=str(value), font=("Segoe UI", 18, "bold"),
                 fg=color, bg=BG_CARD).pack(anchor="w")


# ─────────────────────────────────────────────
#  SCROLLABLE FRAME
# ─────────────────────────────────────────────
class ScrollFrame(tk.Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=BG_DARK, **kwargs)
        self.canvas    = tk.Canvas(self, bg=BG_DARK, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical",
                                       command=self.canvas.yview)
        self.inner     = tk.Frame(self.canvas, bg=BG_DARK)
        self.inner_id  = self.canvas.create_window((0, 0), window=self.inner,
                                                    anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner.bind("<Configure>", self._on_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _on_configure(self, e):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, e):
        self.canvas.itemconfig(self.inner_id, width=e.width)

    def _on_mousewheel(self, e):
        self.canvas.yview_scroll(int(-1*(e.delta/120)), "units")


# ─────────────────────────────────────────────
#  EMBEDDED MATPLOTLIB PANEL
# ─────────────────────────────────────────────
class ChartPanel(tk.Frame):
    def __init__(self, parent, figsize=(10, 4), **kwargs):
        super().__init__(parent, bg=BG_CARD, **kwargs)
        self.fig    = Figure(figsize=figsize, facecolor=BG_CARD, tight_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        toolbar_frame = tk.Frame(self, bg=BG_CARD)
        toolbar_frame.pack(fill="x")
        toolbar = NavigationToolbar2Tk(self.canvas, toolbar_frame)
        toolbar.config(bg=BG_CARD)
        toolbar.update()

    def clear(self):
        self.fig.clf()

    def draw(self):
        self.canvas.draw()

    def add_subplot(self, *args, **kwargs):
        return self.fig.add_subplot(*args, **kwargs)


# ─────────────────────────────────────────────
#  PAGE: OVERVIEW
# ─────────────────────────────────────────────
class OverviewPage(tk.Frame):
    def __init__(self, parent, dm: DataManager):
        super().__init__(parent, bg=BG_DARK)
        self.dm = dm
        self._build()

    def _build(self):
        # Header
        hdr = tk.Frame(self, bg=BG_DARK)
        hdr.pack(fill="x", padx=24, pady=(20, 6))
        label(hdr, "🚀  Mission Overview", font=FONT_TITLE).pack(side="left")

        stats = self.dm.summary_stats()

        # ── KPI cards ─────────────────────────
        card_row = tk.Frame(self, bg=BG_DARK)
        card_row.pack(fill="x", padx=24, pady=8)
        StatCard(card_row, "Total Missions",
                 f"{stats['total_rows']:,}", ACCENT, "🛸").pack(side="left", padx=6, pady=4)
        StatCard(card_row, "Data Columns",
                 stats["total_cols"], ACCENT2, "📊").pack(side="left", padx=6, pady=4)
        StatCard(card_row, "Numeric Fields",
                 len(self.dm.num_cols), ACCENT3, "🔢").pack(side="left", padx=6, pady=4)
        StatCard(card_row, "Categorical Fields",
                 len(self.dm.cat_cols), ACCENT4, "🏷️").pack(side="left", padx=6, pady=4)

        separator(self).pack(fill="x", padx=24, pady=4)

        # ── Stats table ───────────────────────
        label(self, "  📐  Numeric Column Statistics (via NumPy)",
              font=FONT_HEAD, fg=ACCENT).pack(anchor="w", padx=24, pady=(8, 2))

        tbl_frame = card(self)
        tbl_frame.pack(fill="both", expand=True, padx=24, pady=(0, 12))

        cols = ("Column","Count","Mean","Median","Std Dev","Min","Max","Q25","Q75")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Dark.Treeview",
                         background=BG_CARD, foreground=TEXT_PRIMARY,
                         fieldbackground=BG_CARD, rowheight=26,
                         font=FONT_BODY)
        style.configure("Dark.Treeview.Heading",
                         background=BG_SIDEBAR, foreground=ACCENT,
                         font=("Segoe UI", 10, "bold"), relief="flat")
        style.map("Dark.Treeview",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", BG_DARK)])

        tree = ttk.Treeview(tbl_frame, columns=cols, show="headings",
                             style="Dark.Treeview", height=12)
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=90, anchor="center")
        tree.column("Column", width=160, anchor="w")

        for col, s in stats.items():
            if isinstance(s, dict):
                n = self.dm.df[col].dropna().count()
                tree.insert("", "end", values=(
                    col, n,
                    f"{s['mean']:.2f}", f"{s['median']:.2f}",
                    f"{s['std']:.2f}",  f"{s['min']:.2f}",
                    f"{s['max']:.2f}",  f"{s['q25']:.2f}", f"{s['q75']:.2f}"
                ))

        vsb = ttk.Scrollbar(tbl_frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True)


# ─────────────────────────────────────────────
#  PAGE: CHARTS
# ─────────────────────────────────────────────
class ChartsPage(tk.Frame):
    def __init__(self, parent, dm: DataManager):
        super().__init__(parent, bg=BG_DARK)
        self.dm = dm
        self._build()

    def _build(self):
        label(self, "  📈  Visual Analytics", font=FONT_TITLE,
              fg=TEXT_PRIMARY).pack(anchor="w", padx=24, pady=(18, 4))

        # Controls
        ctrl = tk.Frame(self, bg=BG_DARK)
        ctrl.pack(fill="x", padx=24, pady=4)

        label(ctrl, "Category column:", fg=TEXT_MUTED).pack(side="left")
        self.cat_var = tk.StringVar(value=self.dm.cat_cols[0] if self.dm.cat_cols else "")
        cat_cb = ttk.Combobox(ctrl, textvariable=self.cat_var,
                               values=self.dm.cat_cols, width=22, state="readonly")
        cat_cb.pack(side="left", padx=6)

        label(ctrl, "Numeric column:", fg=TEXT_MUTED).pack(side="left", padx=(12,0))
        self.num_var = tk.StringVar(value=self.dm.num_cols[0] if self.dm.num_cols else "")
        num_cb = ttk.Combobox(ctrl, textvariable=self.num_var,
                               values=self.dm.num_cols, width=22, state="readonly")
        num_cb.pack(side="left", padx=6)

        btn(ctrl, "🔄  Refresh Charts", self._draw_charts).pack(side="left", padx=12)

        # Chart panel (2×2 grid)
        self.panel = ChartPanel(self, figsize=(13, 9))
        self.panel.pack(fill="both", expand=True, padx=16, pady=8)
        self._draw_charts()

    def _draw_charts(self):
        self.panel.clear()
        cat = self.cat_var.get()
        num = self.num_var.get()
        df  = self.dm.df

        axes = self.panel.fig.subplots(2, 2)
        apply_dark_style_multi(axes.flat, self.panel.fig)

        # ── Chart 1: Top categories bar ────────
        ax1 = axes[0][0]
        if cat:
            top = df[cat].value_counts().nlargest(10)
            bars = ax1.barh(top.index[::-1], top.values[::-1], color=PALETTE[:len(top)])
            ax1.set_title(f"Top 10 · {cat}", color=TEXT_PRIMARY, fontsize=10)
            ax1.set_xlabel("Count", color=TEXT_MUTED, fontsize=8)
            for bar, val in zip(bars, top.values[::-1]):
                ax1.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                         str(val), va='center', color=TEXT_MUTED, fontsize=7)
        else:
            ax1.text(0.5, 0.5, "No categorical column", ha="center",
                     va="center", color=TEXT_MUTED)

        # ── Chart 2: Numeric histogram ─────────
        ax2 = axes[0][1]
        if num and num in df.columns:
            data = df[num].dropna().astype(float)
            n_bins = min(30, max(10, len(data)//50))
            ax2.hist(data, bins=n_bins, color=ACCENT, edgecolor=BG_DARK, alpha=0.85)
            mu, sigma = np.mean(data), np.std(data)
            ax2.axvline(mu, color=ACCENT3, linestyle="--", linewidth=1.2, label=f"μ={mu:.1f}")
            ax2.axvline(mu+sigma, color=ACCENT4, linestyle=":", linewidth=1, label=f"+1σ")
            ax2.axvline(mu-sigma, color=ACCENT4, linestyle=":", linewidth=1, label=f"-1σ")
            ax2.legend(fontsize=7, facecolor=BG_CARD, labelcolor=TEXT_MUTED,
                       edgecolor=BORDER)
            ax2.set_title(f"Distribution · {num}", color=TEXT_PRIMARY, fontsize=10)
        else:
            ax2.text(0.5, 0.5, "No numeric column", ha="center",
                     va="center", color=TEXT_MUTED)

        # ── Chart 3: Pie of top categories ────
        ax3 = axes[1][0]
        if cat:
            pie_data = df[cat].value_counts().nlargest(7)
            wedges, texts, autotexts = ax3.pie(
                pie_data.values,
                labels=None,
                autopct="%1.1f%%",
                colors=PALETTE[:len(pie_data)],
                startangle=140,
                pctdistance=0.8,
                wedgeprops={"edgecolor": BG_CARD, "linewidth": 1.5}
            )
            for at in autotexts:
                at.set_color(BG_DARK); at.set_fontsize(7)
            ax3.legend(pie_data.index, loc="lower center", fontsize=7,
                       facecolor=BG_CARD, labelcolor=TEXT_PRIMARY,
                       edgecolor=BORDER, ncol=2,
                       bbox_to_anchor=(0.5, -0.18))
            ax3.set_title(f"Share · {cat}", color=TEXT_PRIMARY, fontsize=10)

        # ── Chart 4: Avg numeric by category ──
        ax4 = axes[1][1]
        if cat and num and num in df.columns:
            grp = (df.groupby(cat)[num]
                     .mean()
                     .dropna()
                     .nlargest(10)
                     .sort_values())
            colors = [PALETTE[i % len(PALETTE)] for i in range(len(grp))]
            ax4.barh(grp.index, grp.values, color=colors)
            ax4.set_title(f"Avg {num}  by  {cat}", color=TEXT_PRIMARY, fontsize=10)
            ax4.set_xlabel(f"Avg {num}", color=TEXT_MUTED, fontsize=8)

        self.panel.fig.tight_layout(pad=2.0)
        self.panel.draw()


# ─────────────────────────────────────────────
#  PAGE: TIME SERIES
# ─────────────────────────────────────────────
class TimeSeriesPage(tk.Frame):
    def __init__(self, parent, dm: DataManager):
        super().__init__(parent, bg=BG_DARK)
        self.dm = dm
        self._build()

    def _detect_date_cols(self):
        date_hints = ["date", "year", "launch", "time"]
        found = []
        for col in self.dm.df.columns:
            if any(h in col.lower() for h in date_hints):
                found.append(col)
        # Also include actual datetime dtype columns
        for col in self.dm.df.select_dtypes(include=["datetime64"]).columns:
            if col not in found:
                found.append(col)
        return found if found else list(self.dm.df.columns[:3])

    def _build(self):
        label(self, "  📅  Time Series Analysis", font=FONT_TITLE,
              fg=TEXT_PRIMARY).pack(anchor="w", padx=24, pady=(18, 4))

        date_cols = self._detect_date_cols()

        ctrl = tk.Frame(self, bg=BG_DARK)
        ctrl.pack(fill="x", padx=24, pady=4)

        label(ctrl, "Date/Year column:", fg=TEXT_MUTED).pack(side="left")
        self.date_var = tk.StringVar(value=date_cols[0] if date_cols else "")
        ttk.Combobox(ctrl, textvariable=self.date_var,
                     values=date_cols, width=22, state="readonly").pack(side="left", padx=6)

        label(ctrl, "Metric:", fg=TEXT_MUTED).pack(side="left", padx=(10, 0))
        self.num_var = tk.StringVar(value=self.dm.num_cols[0] if self.dm.num_cols else "")
        ttk.Combobox(ctrl, textvariable=self.num_var,
                     values=["(count)"] + self.dm.num_cols, width=22,
                     state="readonly").pack(side="left", padx=6)

        btn(ctrl, "🔄  Plot", self._draw).pack(side="left", padx=10)

        self.panel = ChartPanel(self, figsize=(13, 5))
        self.panel.pack(fill="both", expand=True, padx=16, pady=8)
        self._draw()

    def _draw(self):
        self.panel.clear()
        df       = self.dm.df
        date_col = self.date_var.get()
        num_col  = self.num_var.get()

        ax = self.panel.add_subplot(111)
        apply_dark_style(ax, self.panel.fig)

        if not date_col or date_col not in df.columns:
            ax.text(0.5, 0.5, "Select a date/year column", ha="center",
                    va="center", color=TEXT_MUTED, fontsize=12)
            self.panel.draw(); return

        try:
            col = df[date_col]
            # Try numeric year first
            if pd.api.types.is_numeric_dtype(col):
                year_series = col.dropna().astype(int)
                yearly = year_series.value_counts().sort_index()
                x_vals = yearly.index.astype(str)
                y_vals = yearly.values
                ax.set_xlabel("Year", color=TEXT_MUTED)
            else:
                parsed = pd.to_datetime(col, errors="coerce")
                parsed = parsed.dropna()
                yearly = parsed.dt.year.value_counts().sort_index()
                x_vals = yearly.index.astype(str)
                y_vals = yearly.values
                ax.set_xlabel("Year", color=TEXT_MUTED)

            # Rolling average (NumPy)
            ax.bar(x_vals, y_vals, color=ACCENT, alpha=0.6, label="Count")
            if len(y_vals) >= 3:
                window = min(5, len(y_vals))
                rolling = np.convolve(y_vals, np.ones(window)/window, mode="same")
                ax.plot(x_vals, rolling, color=ACCENT3, linewidth=2,
                        linestyle="--", label=f"{window}-yr Rolling Avg")

            ax.set_title(f"Missions per Year  ({date_col})",
                         color=TEXT_PRIMARY, fontsize=11)
            ax.set_ylabel("Count", color=TEXT_MUTED)
            ax.legend(fontsize=8, facecolor=BG_CARD, labelcolor=TEXT_PRIMARY,
                      edgecolor=BORDER)
            step = max(1, len(x_vals)//15)
            ax.set_xticks(range(0, len(x_vals), step))
            ax.set_xticklabels(x_vals[::step], rotation=45, ha="right", fontsize=7)

        except Exception as e:
            ax.text(0.5, 0.5, f"Error: {e}", ha="center", va="center",
                    color=ACCENT3, fontsize=10)

        self.panel.fig.tight_layout()
        self.panel.draw()


# ─────────────────────────────────────────────
#  PAGE: CORRELATION HEATMAP
# ─────────────────────────────────────────────
class CorrelationPage(tk.Frame):
    def __init__(self, parent, dm: DataManager):
        super().__init__(parent, bg=BG_DARK)
        self.dm = dm
        self._build()

    def _build(self):
        label(self, "  🔥  Correlation Heatmap", font=FONT_TITLE,
              fg=TEXT_PRIMARY).pack(anchor="w", padx=24, pady=(18, 4))

        ctrl = tk.Frame(self, bg=BG_DARK)
        ctrl.pack(fill="x", padx=24, pady=4)
        btn(ctrl, "🔄  Recompute", self._draw).pack(side="left")
        label(ctrl, "   (NumPy correlation matrix on all numeric columns)",
              fg=TEXT_MUTED).pack(side="left")

        self.panel = ChartPanel(self, figsize=(10, 8))
        self.panel.pack(fill="both", expand=True, padx=16, pady=8)
        self._draw()

    def _draw(self):
        self.panel.clear()
        ax = self.panel.add_subplot(111)
        apply_dark_style(ax, self.panel.fig)

        num_df = self.dm.df[self.dm.num_cols].dropna(axis=1, thresh=10)
        if num_df.shape[1] < 2:
            ax.text(0.5, 0.5, "Need ≥ 2 numeric columns for correlation",
                    ha="center", va="center", color=TEXT_MUTED)
            self.panel.draw(); return

        # Limit to 12 columns for readability
        num_df = num_df.iloc[:, :12]
        corr = num_df.corr(numeric_only=True)
        mat  = corr.values

        # Custom colormap
        import matplotlib.colors as mcolors
        cmap = plt.cm.RdYlBu_r

        im = ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        self.panel.fig.colorbar(im, ax=ax, shrink=0.8)

        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right",
                            fontsize=7, color=TEXT_MUTED)
        ax.set_yticklabels(corr.columns, fontsize=7, color=TEXT_MUTED)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                color = "white" if abs(val) > 0.5 else TEXT_MUTED
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6, color=color)

        ax.set_title("Pearson Correlation Matrix", color=TEXT_PRIMARY, fontsize=11)
        self.panel.fig.tight_layout()
        self.panel.draw()


# ─────────────────────────────────────────────
#  PAGE: DATA EXPLORER (full table + filter)
# ─────────────────────────────────────────────
class DataExplorerPage(tk.Frame):
    def __init__(self, parent, dm: DataManager):
        super().__init__(parent, bg=BG_DARK)
        self.dm      = dm
        self.page_no = 0
        self.page_sz = 50
        self._build()

    def _build(self):
        label(self, "  🗄️  Data Explorer", font=FONT_TITLE,
              fg=TEXT_PRIMARY).pack(anchor="w", padx=24, pady=(18, 4))

        # Search bar
        search_bar = tk.Frame(self, bg=BG_DARK)
        search_bar.pack(fill="x", padx=24, pady=4)

        label(search_bar, "Filter column:", fg=TEXT_MUTED).pack(side="left")
        self.filter_col = tk.StringVar(value=self.dm.cat_cols[0] if self.dm.cat_cols else "")
        ttk.Combobox(search_bar, textvariable=self.filter_col,
                     values=list(self.dm.df.columns), width=20,
                     state="readonly").pack(side="left", padx=6)

        label(search_bar, "Search:", fg=TEXT_MUTED).pack(side="left", padx=(8,0))
        self.search_var = tk.StringVar()
        tk.Entry(search_bar, textvariable=self.search_var,
                 bg=BG_CARD, fg=TEXT_PRIMARY, insertbackground=ACCENT,
                 font=FONT_BODY, width=22,
                 relief="flat").pack(side="left", padx=6)

        btn(search_bar, "🔍 Search",  self._search).pack(side="left", padx=4)
        btn(search_bar, "⟳ Reset",   self._reset,  color=TEXT_MUTED).pack(side="left", padx=2)

        # Pagination row
        pg_bar = tk.Frame(self, bg=BG_DARK)
        pg_bar.pack(fill="x", padx=24, pady=2)
        btn(pg_bar, "◀ Prev", self._prev_page, color=BG_CARD).pack(side="left")
        self.page_lbl = label(pg_bar, "Page 1", fg=TEXT_MUTED)
        self.page_lbl.pack(side="left", padx=8)
        btn(pg_bar, "Next ▶", self._next_page, color=BG_CARD).pack(side="left")

        # Treeview table
        tbl_card = card(self)
        tbl_card.pack(fill="both", expand=True, padx=24, pady=(4, 16))

        style = ttk.Style()
        style.configure("Explorer.Treeview",
                         background=BG_CARD, foreground=TEXT_PRIMARY,
                         fieldbackground=BG_CARD, rowheight=24, font=FONT_SMALL)
        style.configure("Explorer.Treeview.Heading",
                         background=BG_SIDEBAR, foreground=ACCENT,
                         font=("Segoe UI", 9, "bold"), relief="flat")
        style.map("Explorer.Treeview",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", BG_DARK)])

        cols = list(self.dm.df.columns)
        self.tree = ttk.Treeview(tbl_card, columns=cols, show="headings",
                                  style="Explorer.Treeview", height=20)
        col_w = max(80, 900 // max(len(cols), 1))
        for c in cols:
            self.tree.heading(c, text=c,
                               command=lambda _c=c: self._sort(_c))
            self.tree.column(c, width=col_w, anchor="center", minwidth=60)

        vsb = ttk.Scrollbar(tbl_card, orient="vertical",   command=self.tree.yview)
        hsb = ttk.Scrollbar(tbl_card, orient="horizontal",  command=self.tree.xview)
        self.tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.pack(side="right", fill="y")
        hsb.pack(side="bottom", fill="x")
        self.tree.pack(fill="both", expand=True)

        self.current_df = self.dm.df
        self._load_page()

    def _load_page(self):
        for row in self.tree.get_children():
            self.tree.delete(row)
        start = self.page_no * self.page_sz
        chunk = self.current_df.iloc[start:start + self.page_sz]
        for _, row in chunk.iterrows():
            self.tree.insert("", "end", values=list(row))
        total = max(1, (len(self.current_df) + self.page_sz - 1) // self.page_sz)
        self.page_lbl.config(
            text=f"Page {self.page_no+1} / {total}  ({len(self.current_df):,} rows)")

    def _search(self):
        col = self.filter_col.get()
        q   = self.search_var.get().strip().lower()
        if col and q:
            self.current_df = self.dm.df[
                self.dm.df[col].astype(str).str.lower().str.contains(q, na=False)
            ]
        else:
            self.current_df = self.dm.df
        self.page_no = 0
        self._load_page()

    def _reset(self):
        self.search_var.set("")
        self.current_df = self.dm.df
        self.page_no = 0
        self._load_page()

    def _prev_page(self):
        if self.page_no > 0:
            self.page_no -= 1
            self._load_page()

    def _next_page(self):
        if (self.page_no + 1) * self.page_sz < len(self.current_df):
            self.page_no += 1
            self._load_page()

    def _sort(self, col):
        try:
            self.current_df = self.current_df.sort_values(col)
        except Exception:
            pass
        self._load_page()


# ─────────────────────────────────────────────
#  SIDEBAR NAV
# ─────────────────────────────────────────────
class Sidebar(tk.Frame):
    def __init__(self, parent, on_select):
        super().__init__(parent, bg=BG_SIDEBAR, width=210)
        self.pack_propagate(False)
        self.on_select  = on_select
        self.buttons    = []
        self.active_idx = 0

        # Logo
        tk.Label(self, text="🚀", font=("Segoe UI", 28), bg=BG_SIDEBAR,
                 fg=ACCENT).pack(pady=(24, 0))
        tk.Label(self, text="Space Explorer", font=("Segoe UI", 11, "bold"),
                 bg=BG_SIDEBAR, fg=TEXT_PRIMARY).pack()
        tk.Label(self, text="Analytics Dashboard", font=FONT_SMALL,
                 bg=BG_SIDEBAR, fg=TEXT_MUTED).pack(pady=(0, 20))
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=16, pady=8)

        items = [
            ("📋", "Overview"),
            ("📈", "Charts"),
            ("📅", "Time Series"),
            ("🔥", "Correlations"),
            ("🗄️", "Data Explorer"),
        ]
        for i, (icon, name) in enumerate(items):
            b = tk.Button(self, text=f"  {icon}  {name}",
                          font=("Segoe UI", 11), anchor="w",
                          relief="flat", cursor="hand2", padx=16, pady=10,
                          command=lambda idx=i: self._select(idx))
            b.pack(fill="x", padx=8, pady=1)
            self.buttons.append(b)

        self._select(0)

        # Footer
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x", padx=16, side="bottom", pady=8)
        tk.Label(self, text="Powered by\nPandas · NumPy\nMatplotlib · SQLite",
                 font=FONT_SMALL, bg=BG_SIDEBAR, fg=TEXT_MUTED, justify="center"
                 ).pack(side="bottom", pady=12)

    def _select(self, idx: int):
        for i, b in enumerate(self.buttons):
            b.config(bg=ACCENT if i == idx else BG_SIDEBAR,
                     fg=BG_DARK if i == idx else TEXT_MUTED,
                     activebackground=ACCENT,
                     activeforeground=BG_DARK)
        self.active_idx = idx
        self.on_select(idx)


# ─────────────────────────────────────────────
#  MAIN APPLICATION
# ─────────────────────────────────────────────
class App(tk.Tk):
    def __init__(self, csv_path: str):
        super().__init__()
        self.title("🚀 Global Space Exploration Dashboard")
        self.geometry("1280x780")
        self.minsize(900, 600)
        self.configure(bg=BG_DARK)

        # Splash / loading
        self._show_splash()
        self.update()

        # Init data layer
        db_path = os.path.join(os.path.dirname(csv_path), DB_NAME)
        self.db = Database(db_path)
        self.dm = DataManager(csv_path, self.db)
        self.dm.load()

        self._splash.destroy()
        self._build_ui()

    def _show_splash(self):
        self._splash = tk.Toplevel(self)
        self._splash.title("")
        self._splash.geometry("400x220")
        self._splash.configure(bg=BG_DARK)
        self._splash.overrideredirect(True)
        # Centre on screen
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self._splash.geometry(f"400x220+{sw//2-200}+{sh//2-110}")
        tk.Label(self._splash, text="🚀", font=("Segoe UI", 42),
                 bg=BG_DARK, fg=ACCENT).pack(pady=(30, 4))
        tk.Label(self._splash, text="Space Exploration Dashboard",
                 font=FONT_HEAD, bg=BG_DARK, fg=TEXT_PRIMARY).pack()
        tk.Label(self._splash, text="Loading data & building SQLite DB …",
                 font=FONT_SMALL, bg=BG_DARK, fg=TEXT_MUTED).pack(pady=8)
        pb = ttk.Progressbar(self._splash, mode="indeterminate", length=300)
        pb.pack(pady=10)
        pb.start(12)

    def _build_ui(self):
        # Main layout
        main = tk.Frame(self, bg=BG_DARK)
        main.pack(fill="both", expand=True)

        self.sidebar   = Sidebar(main, self._switch_page)
        self.sidebar.pack(side="left", fill="y")

        self.content   = tk.Frame(main, bg=BG_DARK)
        self.content.pack(side="left", fill="both", expand=True)

        # Build all pages
        self.pages = [
            OverviewPage    (self.content, self.dm),
            ChartsPage      (self.content, self.dm),
            TimeSeriesPage  (self.content, self.dm),
            CorrelationPage (self.content, self.dm),
            DataExplorerPage(self.content, self.dm),
        ]
        self._switch_page(0)

    def _switch_page(self, idx: int):
        # Guard: pages may not exist yet when Sidebar calls this during __init__
        if not hasattr(self, "pages"):
            return
        for p in self.pages:
            p.pack_forget()
        self.pages[idx].pack(fill="both", expand=True)

    def on_close(self):
        self.db.close()
        self.destroy()


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path   = os.path.join(script_dir, CSV_NAME)

    if not os.path.exists(csv_path):
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "CSV Not Found",
            f"Could not find:\n{csv_path}\n\n"
            "Please place 'Global_Space_Exploration_Dataset.csv'\n"
            "in the same folder as this script."
        )
        sys.exit(1)

    app = App(csv_path)
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()


if __name__ == "__main__":
    main()