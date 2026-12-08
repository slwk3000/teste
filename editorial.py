"""editorial.py - Identidade visual editorial fixa, simples e completa para EDA."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import seaborn as sns
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter
from scipy.interpolate import PchipInterpolator


class Editorial:
    """Padrao visual de revista fixo para analises uni, bi e multivariadas."""

    BG = "#EEE5D3"
    CARD = "#F5EFE4"
    NEUTRAL = "#DDD8CD"  # Cinza claro neutro (valores proximos a zero no heatmap)
    BASE = "#B8B1A3"
    LABEL = "#605C57"
    TITLE = "#2E2B28"
    MAIN = "#DA3D2F"
    SECOND = "#3580AC"
    GRID = "#DFD6C3"

    def __init__(self, pt_br=False):
        self.pt_br = bool(pt_br)
        plt.rcParams.update({
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": self.BG,
            "figure.facecolor": self.BG,
            "axes.facecolor": self.BG,
            "text.color": self.TITLE,
            "text.parse_math": False,
            "axes.labelcolor": self.LABEL,
            "xtick.color": self.LABEL,
            "ytick.color": self.LABEL,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.grid": False,
            "axes.axisbelow": True,
            "grid.color": self.GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.75,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 8,
            "ytick.major.pad": 8,
            "font.family": "sans-serif",
            "font.sans-serif": ["Lato", "Inter", "Arial", "DejaVu Sans", "Helvetica Neue"],
            "font.serif": ["DejaVu Serif"],
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
            "axes.labelsize": 9.5,
            "axes.labelpad": 10,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 2.3,
            "lines.antialiased": True,
            "patch.antialiased": True,
            "axes.prop_cycle": cycler("color", [self.BASE, self.MAIN, self.SECOND, self.LABEL]),
        })

    # --- Helpers internos ---

    def _pt(self, fig, dx=0.0, dy=0.0):
        return mtransforms.ScaledTranslation(dx / 72.0, dy / 72.0, fig.dpi_scale_trans)

    def _resolve_color(self, color, default):
        if color is None:
            return default
        return {"main": self.MAIN, "second": self.SECOND, "base": self.BASE,
                "label": self.LABEL, "title": self.TITLE}.get(color, color)

    def _is_cat(self, series):
        s = pd.Series(series)
        return (
            pd.api.types.is_bool_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(s)
            or pd.api.types.is_string_dtype(s)
            or pd.api.types.is_datetime64_any_dtype(s)
        )

    def _palette_map(self, items, main=None, second=None, auto_cycle=False):
        cats = list(dict.fromkeys(items))
        if main is None and second is None and auto_cycle:
            ciclo = [self.MAIN, self.SECOND, self.BASE, self.LABEL]
            return {k: ciclo[i] if i < len(ciclo) else self.BASE for i, k in enumerate(cats)}
        m = {main} if isinstance(main, (str, int, float, bool, np.number, np.bool_)) else set(main or [])
        s = {second} if isinstance(second, (str, int, float, bool, np.number, np.bool_)) else set(second or [])
        return {k: self.MAIN if k in m else (self.SECOND if k in s else self.BASE) for k in cats}

    def _cmap(self, kind="diverging"):
        """Divergente: azul (negativo) -> cinza claro (zero) -> vermelho (positivo)."""
        if kind == "sequential":
            return LinearSegmentedColormap.from_list("ed_seq", [self.NEUTRAL, "#E49B8E", self.MAIN])
        return LinearSegmentedColormap.from_list(
            "ed_div", [self.SECOND, "#8FB4CB", self.NEUTRAL, "#E49386", self.MAIN]
        )

    def _resolve_coord(self, ax, val, axis="x"):
        """Converte rotulos de texto (ex: 'Abr', 'Sul') para a posicao numerica do eixo."""
        if not isinstance(val, str):
            return val
        ticks = ax.get_xticks() if axis == "x" else ax.get_yticks()
        labels = [t.get_text() for t in (ax.get_xticklabels() if axis == "x" else ax.get_yticklabels())]
        for pos, txt in zip(ticks, labels):
            if txt == val:
                return float(pos)
        return val

    def _resolve_x_array(self, ax, raw_x):
        """Converte vetor de X (numerico, string ou datetime) para coordenadas numericas do eixo."""
        arr = list(raw_x)
        if not self._is_cat(arr):
            return np.asarray(arr, dtype=float)
        ticks = ax.get_xticks()
        labels = [t.get_text() for t in ax.get_xticklabels()]
        tick_map = {txt: float(pos) for pos, txt in zip(ticks, labels) if txt}
        if tick_map and all(str(v) in tick_map for v in arr):
            return np.asarray([tick_map[str(v)] for v in arr], dtype=float)
        return np.arange(len(arr), dtype=float)

    def _style_hue_legend(self, ax, handles=None, labels=None, title=""):
        old = ax.get_legend()
        if handles is None or labels is None:
            handles, labels = ax.get_legend_handles_labels()
        if old is not None:
            old.remove()
        if not handles:
            return
        leg = ax.legend(
            handles, labels, title=title, loc="upper right", ncol=min(len(handles), 5),
            fontsize=8.4, title_fontsize=8.4, handlelength=1.3, columnspacing=1.0,
            frameon=True, facecolor=self.BG, edgecolor="none", framealpha=0.88,
        )
        for txt in leg.get_texts():
            txt.set_color(self.LABEL)
        if leg.get_title():
            leg.get_title().set_color(self.LABEL)
        for h in getattr(leg, "legend_handles", getattr(leg, "legendHandles", [])):
            if hasattr(h, "set_edgecolor"):
                h.set_edgecolor("none")

    def _sort_hue_legend(self, ax, cmap, title=""):
        handles, labels = ax.get_legend_handles_labels()
        if not handles:
            return
        pares = sorted(
            zip(handles, labels),
            key=lambda t: (0 if cmap.get(t[1]) == self.MAIN else (1 if cmap.get(t[1]) == self.SECOND else 2)),
        )
        self._style_hue_legend(ax, handles=[p[0] for p in pares], labels=[p[1] for p in pares], title=title)

    def _scatter_univariate_hue(self, ax, vals, hue_vals, orient_h, main=None, second=None, spread=0.14):
        """Plota pontos individuais coloridos por hue sobre boxplot/violin univariado."""
        df_pts = pd.DataFrame({"val": vals, "hue": hue_vals}).dropna()
        hues = list(dict.fromkeys(df_pts["hue"]))
        cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
        ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))

        rng = np.random.default_rng(42)
        df_pts["jit"] = rng.uniform(-spread, spread, size=len(df_pts))

        handles, labels = [], []
        for i, h in enumerate(ordem_plot):
            sub = df_pts[df_pts["hue"] == h]
            col = cmap[h]
            is_hi = col != self.BASE
            xs = sub["val"] if orient_h else sub["jit"]
            ys = sub["jit"] if orient_h else sub["val"]
            sc = ax.scatter(
                xs, ys, color=col,
                s=28 if is_hi else 16,
                alpha=0.85 if is_hi else 0.35,
                edgecolors=self.BG, linewidths=0.75 if is_hi else 0.4,
                label=str(h), zorder=6 + i,
            )
            handles.append(sc)
            labels.append(str(h))

        pares = sorted(zip(handles, labels), key=lambda t: (0 if cmap[t[1]] == self.MAIN else (1 if cmap[t[1]] == self.SECOND else 2)))
        self._style_hue_legend(ax, handles=[p[0] for p in pares], labels=[p[1] for p in pares])

    def _fmt_num(self, val, kind="num", decimals=2, fixed=False):
        if not np.isfinite(val):
            return ""
        d = max(0, min(int(decimals), 6))
        s = f"{abs(val):,.{d}f}"
        if not fixed and d > 0 and "." in s:
            s = s.rstrip("0").rstrip(".")
        if self.pt_br:
            s = s.replace(",", "_").replace(".", ",").replace("_", ".")
        neg = "-" if val < 0 else ""
        if kind == "pct":
            return f"{neg}{s}%"
        if kind == "pct_prop":
            return self._fmt_num(val * 100.0, kind="pct", decimals=d, fixed=fixed)
        if kind == "moeda":
            return f"{neg}R$ {s}"
        if kind == "compacto":
            if abs(val) >= 1e6:
                return f"{self._fmt_num(val / 1e6, 'num', d, fixed)}M"
            if abs(val) >= 1e3:
                return f"{self._fmt_num(val / 1e3, 'num', d, fixed)}k"
        return f"{neg}{s}"

    # --- 1. Estrutura e acabamento ---

    def figure(self, nrows=1, ncols=1, figsize=None, width_ratios=None, height_ratios=None,
               wspace=0.32, hspace=0.60):
        """Cria figura com margens calibradas para cabecalhos e rodape."""
        figsize = figsize or (7.2 * ncols if ncols > 1 else 8.4, 5.2 * nrows)
        gkw = {k: v for k, v in [("width_ratios", width_ratios), ("height_ratios", height_ratios)] if v is not None}
        fig, axes = plt.subplots(nrows, ncols, figsize=figsize, gridspec_kw=gkw or None)
        fig.patch.set_facecolor(self.BG)
        fig.subplots_adjust(left=0.08, right=0.96, top=0.78, bottom=0.17, wspace=wspace, hspace=hspace)
        return fig, axes

    def grid(self, ax, axis="y"):
        """Adiciona (ou remove com False/None) grade tracejada editorial ('y', 'x', 'both')."""
        ax.grid(False)
        ax._ed_grid_axes = set()
        if not axis:
            return
        ax.set_axisbelow(True)
        if axis in ("y", "both"):
            ax.yaxis.grid(True, linestyle="--", linewidth=0.75, color=self.GRID, zorder=0)
            ax._ed_grid_axes.add("y")
        if axis in ("x", "both"):
            ax.xaxis.grid(True, linestyle="--", linewidth=0.75, color=self.GRID, zorder=0)
            ax._ed_grid_axes.add("x")

    def format(self, target, axis="y", kind="num", decimals=2):
        """Formata numeros do eixo (ed.format(ax, 'x', 'moeda', 0)) ou um numero isolado."""
        if isinstance(target, plt.Axes):
            f = FuncFormatter(lambda v, _: self._fmt_num(v, kind=kind, decimals=decimals))
            if axis in ("y", "both"):
                target.yaxis.set_major_formatter(f)
            if axis in ("x", "both"):
                target.xaxis.set_major_formatter(f)
            return target
        if axis in ("num", "pct", "pct_prop", "moeda", "compacto"):
            if isinstance(kind, (int, np.integer)):
                decimals = kind
            kind = axis
        return self._fmt_num(float(target), kind=kind, decimals=decimals)

    def header(self, ax, title, subtitle="", kicker="", pad=14.0, titlesize=None):
        """Cabecalho alinhado a borda esquerda real do grafico (inclui rotulos do eixo Y).

        Em figuras com multiplos paineis lado a lado, ajusta automaticamente o tamanho do titulo
        para evitar colisoes horizontais (pode ser sobrescrito via `titlesize`).
        """
        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        tight_box = ax.get_tightbbox(renderer)
        ax_box = ax.get_window_extent(renderer)
        fig_w_px = fig.get_window_extent(renderer).width or 1.0
        x_fig, y_fig = fig.transFigure.inverted().transform((tight_box.x0, ax_box.y1))

        if titlesize is None:
            is_multi_col = (ax_box.width / fig_w_px) < 0.62
            tsize = 12.8 if is_multi_col else 15.0
        else:
            tsize = float(titlesize)

        y_tit = pad + (16.5 if subtitle else 2.0)
        if kicker:
            fig.text(
                x_fig, y_fig, kicker.upper(),
                transform=fig.transFigure + self._pt(fig, 0, y_tit + tsize * 1.48),
                fontsize=7.8 if tsize < 14 else 8.0, fontweight="bold", color=self.MAIN,
                va="bottom", ha="left", parse_math=False,
            )
        fig.text(
            x_fig, y_fig, title,
            transform=fig.transFigure + self._pt(fig, 0, y_tit),
            fontfamily="serif", fontsize=tsize, fontweight="bold", color=self.TITLE,
            va="bottom", ha="left", parse_math=False,
        )
        if subtitle:
            fig.text(
                x_fig, y_fig, subtitle,
                transform=fig.transFigure + self._pt(fig, 0, pad),
                fontsize=9.0 if tsize < 14 else 9.3, color=self.LABEL,
                va="bottom", ha="left", parse_math=False,
            )

    def footer(self, fig, source="", pad=18.0):
        """Rodape alinhado a esquerda real e posicionado automaticamente abaixo dos eixos."""
        if not source:
            return
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        boxes = [ax.get_tightbbox(renderer) for ax in fig.axes]
        x0_px, y0_px = min(b.x0 for b in boxes), min(b.y0 for b in boxes)
        x_fig, y_fig = fig.transFigure.inverted().transform((x0_px, y0_px))
        fig.text(x_fig, y_fig, f"Fonte: {source}", transform=fig.transFigure + self._pt(fig, 0, -pad),
                 fontsize=8.0, color=self.LABEL, alpha=0.85, ha="left", va="top")

    def legend(self, ax, orient=None, kind="num", decimals=2):
        """Escreve os valores diretamente sobre as barras (detecta orientacao automaticamente)."""
        bars = [p for p in ax.patches if isinstance(p, Rectangle)]
        if not bars:
            return

        if orient in ("x", "h"):
            orient = "h"
        elif orient in ("y", "v"):
            orient = "v"
        else:
            orient = getattr(ax, "_ed_bar_orient", None)
            if orient is None:
                orient = "h" if all(abs(b.get_x()) < 1e-9 or abs(b.get_x() + b.get_width()) < 1e-9 for b in bars) else "v"

        for p in bars:
            x, y, w, h = *p.get_xy(), p.get_width(), p.get_height()
            val = h if orient == "v" else w
            if val == 0 or not np.isfinite(val):
                continue
            fc = p.get_facecolor()
            is_base = np.allclose(fc[:3], to_rgb(self.BASE), atol=0.05)
            col_t, wt = (self.LABEL, "normal") if is_base else (fc, "bold")

            if orient == "v":
                tx, ty = x + w / 2.0, y + h
                dx, dy, ha, va = (0, 5, "center", "bottom") if h > 0 else (0, -5, "center", "top")
            else:
                tx, ty = x + w, y + h / 2.0
                dx, dy, ha, va = (6, 0, "left", "center") if w > 0 else (-6, 0, "right", "center")

            ax.text(tx, ty, self._fmt_num(val, kind, decimals),
                    transform=ax.transData + self._pt(ax.figure, dx, dy),
                    ha=ha, va=va, fontsize=8.6, fontweight=wt, color=col_t)

    def line(self, ax, value, label="", axis="y", color=None, align="left"):
        """Adiciona linha pontilhada de referencia (media, mediana, meta) com rotulo direto.

        Usa coordenadas mistas de eixo para manter o rotulo alinhado mesmo se xlim/ylim mudar depois.
        """
        col = self._resolve_color(color, self.LABEL)
        val = self._resolve_coord(ax, value, axis=axis)
        pill = dict(facecolor=self.BG, edgecolor="none", pad=1.8, alpha=0.90)
        if axis == "y":
            ax.axhline(val, color=col, linestyle=":", linewidth=1.5, zorder=4)
            if label:
                x_axes, dx, ha = (1.0, -4, "right") if align == "right" else (0.0, 4, "left")
                ax.text(
                    x_axes, val, label,
                    transform=ax.get_yaxis_transform() + self._pt(ax.figure, dx, 5),
                    va="bottom", ha=ha, fontsize=8.6, fontweight="bold", color=col, bbox=pill, zorder=7,
                )
        else:
            ax.axvline(val, color=col, linestyle=":", linewidth=1.5, zorder=4)
            if label:
                ha, dx = ("right", -6) if align == "left" else ("left", 6)
                ax.text(
                    val, 1.0, label,
                    transform=ax.get_xaxis_transform() + self._pt(ax.figure, dx, -4),
                    va="top", ha=ha, fontsize=8.6, fontweight="bold", color=col, bbox=pill, zorder=7,
                )

    def emphasis(self, ax, x=None, y=None, text="", arrow=None, color="main"):
        """Destaca ponto, faixa vertical/horizontal ou regiao de forma direta.

        Em pontos, `arrow=True` posiciona a seta automaticamente; `arrow=(tx, ty)` usa coordenadas exatas.
        """
        col = self._resolve_color(color, self.MAIN)
        x_is_range = isinstance(x, (tuple, list)) and len(x) == 2
        y_is_range = isinstance(y, (tuple, list)) and len(y) == 2

        if x_is_range and y_is_range:
            x0, x1 = self._resolve_coord(ax, x[0], "x"), self._resolve_coord(ax, x[1], "x")
            y0, y1 = self._resolve_coord(ax, y[0], "y"), self._resolve_coord(ax, y[1], "y")
            box = FancyBboxPatch(
                (min(x0, x1), min(y0, y1)), abs(x1 - x0), abs(y1 - y0),
                boxstyle="round,pad=0,rounding_size=0", facecolor=col, alpha=0.10,
                edgecolor=col, linestyle="--", linewidth=1.2, zorder=1,
            )
            ax.add_patch(box)
            if text:
                ax.text((x0 + x1) / 2.0, max(y0, y1), text,
                        transform=ax.transData + self._pt(ax.figure, 0, 5),
                        ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col, zorder=7)
            return ax

        if x_is_range:
            x0, x1 = self._resolve_coord(ax, x[0], "x"), self._resolve_coord(ax, x[1], "x")
            ax.axvspan(x0, x1, color=col, alpha=0.11, zorder=1)
            if text:
                ax.text((x0 + x1) / 2.0, 1.0, text,
                        transform=ax.get_xaxis_transform() + self._pt(ax.figure, 0, -5),
                        ha="center", va="top", fontsize=8.6, fontweight="bold", color=col, zorder=7)
            return ax

        if y_is_range:
            y0, y1 = self._resolve_coord(ax, y[0], "y"), self._resolve_coord(ax, y[1], "y")
            ax.axhspan(y0, y1, color=col, alpha=0.11, zorder=1)
            if text:
                ax.text(1.0, (y0 + y1) / 2.0, text,
                        transform=ax.get_yaxis_transform() + self._pt(ax.figure, -6, 0),
                        ha="right", va="center", fontsize=8.6, fontweight="bold", color=col, zorder=7)
            return ax

        if x is not None and y is not None:
            px, py = self._resolve_coord(ax, x, "x"), self._resolve_coord(ax, y, "y")
            ax.scatter([px], [py], color=col, s=74, edgecolors=self.BG, linewidths=1.8, zorder=7)
            if text:
                if arrow is True:
                    x_lo, x_hi = ax.get_xlim()
                    y_lo, y_hi = ax.get_ylim()
                    near_right = (px - x_lo) / max(x_hi - x_lo, 1e-9) > 0.72
                    near_top = (py - y_lo) / max(y_hi - y_lo, 1e-9) > 0.78
                    dx = -28 if near_right else 28
                    dy = -26 if near_top else 26
                    ha = "right" if near_right else "left"
                    rad = 0.15 if near_right else -0.15
                    ax.annotate(
                        text, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.8, fontweight="bold", color=col, va="center", ha=ha,
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.35,
                                        connectionstyle=f"arc3,rad={rad}"), zorder=8,
                    )
                elif isinstance(arrow, (tuple, list)) and len(arrow) == 2:
                    ax_t, ay_t = self._resolve_coord(ax, arrow[0], "x"), self._resolve_coord(ax, arrow[1], "y")
                    ax.annotate(text, xy=(px, py), xytext=(ax_t, ay_t), fontsize=8.8, fontweight="bold",
                                color=col, va="center",
                                arrowprops=dict(arrowstyle="->", color=col, lw=1.35,
                                                connectionstyle="arc3,rad=-0.15"), zorder=8)
                else:
                    ax.text(px, py, text, transform=ax.transData + self._pt(ax.figure, 0, 9),
                            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col, zorder=8)
        return ax

    def interval(
        self, ax, data=None, x=None, y=None,
        low=None, high=None, center=None,
        mode="mean", spread=1.96, window=None,
        smooth=True, show_center=True, highlight="points",
        label="", label_align="auto", color="base",
    ):
        """Desenha area de intervalo em torno da media, mediana ou tendencia e destaca desvios.

        Modos suportados:
            mode="mean"     -> media global +/- spread * desvio padrao
            mode="median"   -> mediana global +/- spread * IQR (ou MAD se spread='mad')
            mode="trend"    -> tendencia linear +/- spread * erro de predicao (ideal p/ scatter/series)
            mode="rolling"  -> media movel suavizada +/- spread * desvio movel (ideal p/ series)
            mode="quantile" -> mediana + faixa entre percentis (spread=(0.10, 0.90))
            low / high      -> limites prontos (ex: P10 e P90 de modelo)

        Destaque de saidas (highlight):
            "points" (ou True) -> marca pontos acima (vermelho) e abaixo (azul) do intervalo
            "span"             -> sombreia trechos onde a curva ultrapassa o intervalo
            "both"             -> pontos + trechos sombreados
            False / None       -> apenas o intervalo (sem destacar desvios)

        Retorna um dict com mascaras booleanas: {"above", "below", "outside", "low", "high", "center"}.
        """
        col_band = self._resolve_color(color, self.BASE)

        # 1. Extracao flexivel de x e y (DataFrame, arrays ou limites manuais)
        y_arr = None
        if isinstance(data, pd.DataFrame):
            if x is None or y is None:
                raise ValueError("Quando `data` e um DataFrame, informe `x` e `y`.")
            cols = [c for c in [x, y, low, high, center] if isinstance(c, str)]
            df_i = data[cols].dropna(subset=[x, y]).copy()
            x_arr = self._resolve_x_array(ax, df_i[x])
            y_arr = df_i[y].to_numpy(dtype=float)
            low_arr = df_i[low].to_numpy(dtype=float) if isinstance(low, str) else (np.asarray(low, float) if low is not None else None)
            high_arr = df_i[high].to_numpy(dtype=float) if isinstance(high, str) else (np.asarray(high, float) if high is not None else None)
            ctr_arr = df_i[center].to_numpy(dtype=float) if isinstance(center, str) else (np.asarray(center, float) if center is not None else None)
        else:
            if data is not None and x is not None and y is None:
                # ed.interval(ax, x_arr, y_arr, ...)
                x_arr = self._resolve_x_array(ax, data)
                y_arr = np.asarray(x, dtype=float)
            elif data is not None and y is not None:
                # ed.interval(ax, x_arr, y=y_arr, low=..., high=...)
                x_arr = self._resolve_x_array(ax, data)
                y_arr = np.asarray(y, dtype=float)
            elif data is not None and x is None and y is None:
                # ed.interval(ax, y_arr, ...) ou ed.interval(ax, x_arr, low=..., high=...)
                if low is not None and high is not None:
                    x_arr = self._resolve_x_array(ax, data)
                else:
                    y_arr = np.asarray(data, dtype=float)
                    x_arr = np.arange(len(y_arr), dtype=float)
            else:
                last_xy = getattr(ax, "_ed_last_xy", None)
                if last_xy is not None and low is None and high is None:
                    x_arr = self._resolve_x_array(ax, last_xy[0])
                    y_arr = np.asarray(last_xy[1], dtype=float)
                elif low is None and high is None and ax.lines:
                    x_arr = np.asarray(ax.lines[-1].get_xdata(), dtype=float)
                    y_arr = np.asarray(ax.lines[-1].get_ydata(), dtype=float)
                elif low is None and high is None and ax.collections:
                    offsets = np.asarray(ax.collections[-1].get_offsets(), dtype=float)
                    if offsets.ndim == 2 and len(offsets) >= 2:
                        x_arr, y_arr = offsets[:, 0], offsets[:, 1]
                    else:
                        x0, x1 = ax.get_xlim()
                        x_arr = np.array([x0, x1], dtype=float)
                else:
                    x0, x1 = ax.get_xlim()
                    x_arr = np.array([x0, x1], dtype=float)

            low_arr = np.asarray(low, dtype=float) if low is not None else None
            high_arr = np.asarray(high, dtype=float) if high is not None else None
            ctr_arr = np.asarray(center, dtype=float) if center is not None else None

        # Mantem ordenacao por x para preenchimento limpo e preserva mapeamento original
        ord_idx = np.argsort(x_arr)
        x_ord = x_arr[ord_idx]
        y_ord = y_arr[ord_idx] if y_arr is not None else None
        if low_arr is not None and low_arr.ndim > 0:
            low_arr = low_arr[ord_idx]
        if high_arr is not None and high_arr.ndim > 0:
            high_arr = high_arr[ord_idx]
        if ctr_arr is not None and ctr_arr.ndim > 0:
            ctr_arr = ctr_arr[ord_idx]

        # 2. Calculo da faixa (se low e high nao forem fornecidos)
        if low_arr is not None and high_arr is not None:
            lo = np.broadcast_to(low_arr, x_ord.shape).astype(float)
            hi = np.broadcast_to(high_arr, x_ord.shape).astype(float)
            ct = np.broadcast_to(ctr_arr, x_ord.shape).astype(float) if ctr_arr is not None else (lo + hi) / 2.0
        else:
            if y_ord is None or len(y_ord) < 2:
                raise ValueError("Informe `y` (ou `low` e `high`) para calcular o intervalo.")

            if mode == "mean":
                m = float(np.mean(y_ord))
                sd = float(np.std(y_ord, ddof=1))
                ct = np.full_like(x_ord, m)
                lo = np.full_like(x_ord, m - spread * sd)
                hi = np.full_like(x_ord, m + spread * sd)

            elif mode == "median":
                med = float(np.median(y_ord))
                ct = np.full_like(x_ord, med)
                if isinstance(spread, str) and spread.lower() == "mad":
                    mad = float(np.median(np.abs(y_ord - med)))
                    mad_sigma = 1.4826 * mad
                    lo = np.full_like(x_ord, med - 1.96 * mad_sigma)
                    hi = np.full_like(x_ord, med + 1.96 * mad_sigma)
                else:
                    q1, q3 = np.percentile(y_ord, [25, 75])
                    iqr = float(q3 - q1)
                    lo = np.full_like(x_ord, med - float(spread) * iqr)
                    hi = np.full_like(x_ord, med + float(spread) * iqr)

            elif mode == "quantile":
                q_lo, q_hi = spread if isinstance(spread, (tuple, list)) else (0.10, 0.90)
                med = float(np.median(y_ord))
                ct = np.full_like(x_ord, med)
                lo = np.full_like(x_ord, float(np.quantile(y_ord, q_lo)))
                hi = np.full_like(x_ord, float(np.quantile(y_ord, q_hi)))

            elif mode == "trend":
                # Regressao linear + intervalo de predicao suavizado
                slope, intercept = np.polyfit(x_ord, y_ord, deg=1)
                ct = slope * x_ord + intercept
                resid = y_ord - ct
                n_pts = len(x_ord)
                s_res = float(np.sqrt(np.sum(resid ** 2) / max(n_pts - 2, 1)))
                x_mean = float(np.mean(x_ord))
                sxx = float(np.sum((x_ord - x_mean) ** 2)) or 1.0
                se_pred = s_res * np.sqrt(1.0 + 1.0 / n_pts + ((x_ord - x_mean) ** 2) / sxx)
                lo = ct - spread * se_pred
                hi = ct + spread * se_pred

            elif mode == "rolling":
                win = int(window) if window is not None else max(3, min(7, len(y_ord) // 3))
                s_y = pd.Series(y_ord)
                roll = s_y.rolling(window=win, center=True, min_periods=1)
                ct = (roll.median() if center == "median" else roll.mean()).to_numpy(dtype=float)
                sd = roll.std(ddof=0).fillna(0.0).to_numpy(dtype=float)
                # Garante um piso sutil se uma janela tiver desvio zero
                sd = np.where(sd == 0, np.median(sd[sd > 0]) if np.any(sd > 0) else 0.0, sd)
                lo = ct - spread * sd
                hi = ct + spread * sd

            else:
                raise ValueError("`mode` deve ser 'mean', 'median', 'trend', 'rolling' ou 'quantile'.")

        # 3. Grade suave para desenho da banda (evita quinas secas em series/tendencias)
        x_uniq, uniq_idx = np.unique(x_ord, return_index=True)
        can_smooth = smooth and len(x_uniq) >= 3
        if can_smooth:
            # Agrega valores unicos de x (caso haja multiplos y no mesmo x, ex: scatter)
            df_u = pd.DataFrame({"x": x_ord, "lo": lo, "hi": hi, "ct": ct}).groupby("x", as_index=False).mean()
            xu = df_u["x"].to_numpy(dtype=float)
            x_s = np.linspace(xu.min(), xu.max(), 300)
            lo_s = PchipInterpolator(xu, df_u["lo"].to_numpy())(x_s)
            hi_s = PchipInterpolator(xu, df_u["hi"].to_numpy())(x_s)
            ct_s = PchipInterpolator(xu, df_u["ct"].to_numpy())(x_s)
        else:
            x_s, lo_s, hi_s, ct_s = x_ord, lo, hi, ct

        # 4. Desenha a faixa e a linha central
        ax.fill_between(x_s, lo_s, hi_s, color=col_band, alpha=0.22, edgecolor="none", zorder=1.5)
        ax.plot(x_s, lo_s, color=col_band, linewidth=1.0, alpha=0.55, linestyle="--", zorder=2.0)
        ax.plot(x_s, hi_s, color=col_band, linewidth=1.0, alpha=0.55, linestyle="--", zorder=2.0)

        if show_center:
            ax.plot(x_s, ct_s, color=self.LABEL, linewidth=1.5, linestyle=":", alpha=0.90, zorder=2.5)

        if label:
            pill = dict(facecolor=self.BG, edgecolor="none", pad=1.6, alpha=0.88)
            lado = label_align
            if lado == "auto":
                # Evita colisao com pontos destacados na ponta direita
                dir_ocupada = (y_ord is not None and len(y_ord) > 0 and y_ord[-1] >= hi[-1] * 0.96)
                lado = "left" if dir_ocupada else "right"
            if lado == "left":
                ax.text(x_s[0], hi_s[0], label, transform=ax.transData + self._pt(ax.figure, 4, 5),
                        ha="left", va="bottom", fontsize=8.3, fontweight="bold", color=self.LABEL, bbox=pill, zorder=6)
            else:
                ax.text(x_s[-1], hi_s[-1], label, transform=ax.transData + self._pt(ax.figure, -4, 5),
                        ha="right", va="bottom", fontsize=8.3, fontweight="bold", color=self.LABEL, bbox=pill, zorder=6)

        # 5. Deteccao e destaque automatico de pontos/trechos fora do intervalo
        above_ord = (y_ord > hi) if y_ord is not None else np.zeros(len(x_ord), dtype=bool)
        below_ord = (y_ord < lo) if y_ord is not None else np.zeros(len(x_ord), dtype=bool)
        outside_ord = above_ord | below_ord

        hl_mode = "points" if highlight is True else (highlight or "")
        if y_ord is not None and hl_mode:
            # Destaque de trechos (area excedente entre curva e borda da faixa)
            if hl_mode in ("span", "both") and len(x_uniq) == len(x_ord) and len(x_ord) >= 2:
                y_s = PchipInterpolator(x_ord, y_ord)(x_s) if can_smooth else y_ord
                if np.any(y_s > hi_s):
                    ax.fill_between(x_s, hi_s, y_s, where=(y_s > hi_s), interpolate=True,
                                    color=self.MAIN, alpha=0.24, zorder=3.5)
                if np.any(y_s < lo_s):
                    ax.fill_between(x_s, y_s, lo_s, where=(y_s < lo_s), interpolate=True,
                                    color=self.SECOND, alpha=0.24, zorder=3.5)

            # Destaque de pontos fora do intervalo
            if hl_mode in ("points", "both"):
                if np.any(above_ord):
                    ax.scatter(x_ord[above_ord], y_ord[above_ord], color=self.MAIN, s=74,
                               edgecolors=self.BG, linewidths=1.6, zorder=7)
                if np.any(below_ord):
                    ax.scatter(x_ord[below_ord], y_ord[below_ord], color=self.SECOND, s=74,
                               edgecolors=self.BG, linewidths=1.6, zorder=7)

        # Restaura mascaras na ordem original dos dados de entrada
        inv = np.argsort(ord_idx)
        return {
            "above": above_ord[inv],
            "below": below_ord[inv],
            "outside": outside_ord[inv],
            "low": lo[inv],
            "high": hi[inv],
            "center": ct[inv],
        }

    # --- 2. Graficos (grid desativado por padrao; use ed.grid(ax) se quiser) ---

    def bar(self, ax, data, x=None, y=None, hue=None, order=None, main=None, second=None,
            orient=None, width=0.58, agg="mean", clean_axis=None):
        """Barras: arrays/Series (x, y), Series unica (contagem), DataFrame uni, bi ou multivariado (hue).

        `clean_axis`: se None (padrao), oculta ticks do eixo de valores apenas quando nao ha grade ativa.
        """
        if isinstance(data, pd.Series) and x is None and y is None:
            counts = data.value_counts()
            cats = list(order) if order is not None else list(counts.index)
            self.bar(ax, cats, [counts.get(k, 0) for k in cats], main=main, second=second,
                     orient=orient or "v", width=width, clean_axis=clean_axis)
            return

        if not isinstance(data, pd.DataFrame):
            ori = orient or "v"
            ax._ed_bar_orient = ori
            cats = list(data)
            vals = np.asarray(x, dtype=float)
            cmap = self._palette_map(cats, main=main, second=second)
            cols = [cmap[k] for k in cats]
            grid_axes = getattr(ax, "_ed_grid_axes", set())
            if ori == "v":
                ax.bar(cats, vals, color=cols, width=width, zorder=3)
                ax.axhline(0, color=self.LABEL, linewidth=0.8, alpha=0.45, zorder=4)
                hide_ticks = ("y" not in grid_axes) if clean_axis is None else bool(clean_axis)
                if hide_ticks:
                    ax.set_yticks([])
            else:
                ax.barh(cats, vals, color=cols, height=width, zorder=3)
                ax.axvline(0, color=self.LABEL, linewidth=0.8, alpha=0.45, zorder=4)
                hide_ticks = ("x" not in grid_axes) if clean_axis is None else bool(clean_axis)
                if hide_ticks:
                    ax.set_xticks([])
            return

        if x is None or y is None:
            cat_col = x if x is not None else y
            ori = orient or ("v" if x is not None else "h")
            ax._ed_bar_orient = ori
            if hue is None:
                counts = data[cat_col].value_counts()
                cats = list(order) if order is not None else list(counts.index)
                self.bar(ax, cats, [counts.get(k, 0) for k in cats], main=main, second=second,
                         orient=ori, width=width, clean_axis=clean_axis)
            else:
                cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))
                hues = list(dict.fromkeys(data[hue].dropna()))
                cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
                cx, cy = (cat_col, None) if ori == "v" else (None, cat_col)
                sns.countplot(data=data, x=cx, y=cy, hue=hue, order=cats, hue_order=hues,
                              palette=cmap, edgecolor=self.BG, linewidth=1.2, ax=ax, zorder=3)
                if ori == "v":
                    ax.set_ylim(0, ax.get_ylim()[1] * 1.24)
                self._style_hue_legend(ax)
            ax.set_xlabel("") if ori == "v" else ax.set_ylabel("")
            return

        y_cat = self._is_cat(data[y]) and not self._is_cat(data[x])
        cat_col, num_col = (y, x) if y_cat else (x, y)
        ori = orient or ("h" if y_cat else "v")
        ax._ed_bar_orient = ori
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))

        if hue is None:
            agg_df = data.groupby(cat_col, observed=False)[num_col].agg(agg)
            self.bar(ax, cats, [agg_df.get(k, 0) for k in cats], main=main, second=second,
                     orient=ori, width=width, clean_axis=clean_axis)
        else:
            hues = list(dict.fromkeys(data[hue].dropna()))
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
            bx, by = (cat_col, num_col) if ori == "v" else (num_col, cat_col)
            sns.barplot(data=data, x=bx, y=by, hue=hue, order=cats, hue_order=hues,
                        estimator=agg, errorbar=None, palette=cmap,
                        edgecolor=self.BG, linewidth=1.2, ax=ax, zorder=3)
            if ori == "h":
                ax.axvline(0, color=self.LABEL, linewidth=0.8, alpha=0.45, zorder=4)
                ax.set_ylabel("")
            else:
                ax.axhline(0, color=self.LABEL, linewidth=0.8, alpha=0.45, zorder=4)
                ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.24)
                ax.set_xlabel("")
            self._style_hue_legend(ax)

    def hist(self, ax, data, x=None, hue=None, main=None, second=None, bins=16, kde=True):
        """Histograma univariado (aceita main='max' para destacar o bin modal) ou segmentado (hue)."""
        if hue is None:
            vals = data[x].dropna() if (isinstance(data, pd.DataFrame) and x is not None) else pd.Series(data).dropna()
            is_modal = isinstance(main, str) and main.lower() == "max"
            col_bar = self.BASE if is_modal else (self.MAIN if main else (self.SECOND if second else self.BASE))
            col_kde = self.TITLE if (main and not is_modal) else self.MAIN
            n_before = len(ax.patches)
            sns.histplot(vals, bins=bins, stat="density" if kde else "count",
                         color=col_bar, alpha=0.85, edgecolor=self.BG, linewidth=1.4, ax=ax, zorder=3)
            if is_modal:
                new_bars = [p for p in ax.patches[n_before:] if isinstance(p, Rectangle)]
                if new_bars:
                    max_h = max(p.get_height() for p in new_bars)
                    for p in new_bars:
                        if np.isclose(p.get_height(), max_h):
                            p.set_facecolor(self.MAIN)
                            p.set_alpha(0.92)
            if kde:
                sns.kdeplot(vals, color=col_kde, linewidth=2.6, bw_adjust=1.15, ax=ax, zorder=5)
                ax.set_yticks([])
                ax.set_ylabel("")
        else:
            df_h = data[[x, hue]].dropna() if isinstance(data, pd.DataFrame) else pd.DataFrame({"x": data, "hue": hue}).dropna()
            x_col, h_col = (x, hue) if isinstance(data, pd.DataFrame) else ("x", "hue")
            hues = list(dict.fromkeys(df_h[h_col]))
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
            n_base = sum(1 for c in cmap.values() if c == self.BASE)
            bin_edges = np.histogram_bin_edges(df_h[x_col], bins=bins)
            ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))

            for i, h in enumerate(ordem_plot):
                sub = df_h.loc[df_h[h_col] == h, x_col]
                col = cmap[h]
                is_hi = col != self.BASE
                alpha_bar = 0.30 if is_hi else (0.14 if n_base > 1 else 0.32)
                sns.histplot(sub, bins=bin_edges, stat="density" if kde else "count",
                             color=col, alpha=alpha_bar, edgecolor=self.BG,
                             linewidth=0.8, label=str(h), ax=ax, zorder=3 + i)
                if kde:
                    sns.kdeplot(sub, color=col, linewidth=2.6 if is_hi else 1.5,
                                alpha=0.95 if is_hi else 0.70, bw_adjust=1.15, ax=ax, zorder=6 + i)
            if kde:
                ax.set_yticks([])
                ax.set_ylabel("")
            self._sort_hue_legend(ax, cmap)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.18)

    def kdeplot(self, ax, data, x=None, hue=None, main=None, second=None):
        """Curva de densidade KDE (univariada ou comparacao de grupos via hue)."""
        if hue is None:
            vals = data[x].dropna() if (isinstance(data, pd.DataFrame) and x is not None) else pd.Series(data).dropna()
            col = self.MAIN if main else (self.SECOND if second else self.BASE)
            sns.kdeplot(vals, fill=True, color=col, alpha=0.32, linewidth=2.5, bw_adjust=1.15, ax=ax, zorder=3)
        else:
            df_k = data[[x, hue]].dropna() if isinstance(data, pd.DataFrame) else pd.DataFrame({"x": data, "hue": hue}).dropna()
            x_col, h_col = (x, hue) if isinstance(data, pd.DataFrame) else ("x", "hue")
            hues = list(dict.fromkeys(df_k[h_col]))
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
            n_base = sum(1 for c in cmap.values() if c == self.BASE)
            ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))

            for i, h in enumerate(ordem_plot):
                sub = df_k.loc[df_k[h_col] == h, x_col]
                col = cmap[h]
                is_hi = col != self.BASE
                sns.kdeplot(sub, fill=True, color=col,
                            alpha=0.24 if is_hi else (0.10 if n_base > 1 else 0.35),
                            linewidth=2.6 if is_hi else 1.6, bw_adjust=1.15,
                            label=str(h), ax=ax, zorder=3 + i)
            self._sort_hue_legend(ax, cmap)
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.20)

    def boxplot(self, ax, data, x=None, y=None, hue=None, order=None, main=None, second=None, points=True):
        """Boxplot translucido: univariado (com ou sem destaque nos pontos via hue), bivariado ou multivariado."""
        box_kw = dict(
            width=0.46 if hue is None else 0.62, showfliers=False, zorder=3, ax=ax,
            boxprops={"alpha": 0.72, "edgecolor": self.BG, "linewidth": 1.4},
            whiskerprops={"color": self.LABEL, "linewidth": 1.2},
            capprops={"color": self.LABEL, "linewidth": 1.2},
            medianprops={"color": self.BG, "linewidth": 2.3},
        )
        strip_kw = dict(size=3.8, alpha=0.38, jitter=0.18, ax=ax, zorder=2)

        if x is None or y is None:
            if hue is not None:
                if x is None and y is None:
                    vals, hue_vals, orient_h = pd.Series(data), pd.Series(hue), True
                else:
                    col_num = x if x is not None else y
                    vals, hue_vals, orient_h = data[col_num], data[hue], (x is not None)
                box_uni = {**box_kw, "width": 0.42, "boxprops": {"alpha": 0.48, "edgecolor": self.BG, "linewidth": 1.4}}
                if orient_h:
                    sns.boxplot(x=vals.dropna(), color=self.BASE, **box_uni)
                    ax.set_ylim(-0.62, 0.72)
                    ax.set_yticks([])
                else:
                    sns.boxplot(y=vals.dropna(), color=self.BASE, **box_uni)
                    ax.set_xlim(-0.62, 0.72)
                    ax.set_xticks([])
                if points:
                    self._scatter_univariate_hue(ax, vals, hue_vals, orient_h=orient_h, main=main, second=second)
                return

            col = self.MAIN if main else (self.SECOND if second else self.BASE)
            if x is None and y is None:
                if points:
                    sns.stripplot(x=data, color=col, **strip_kw)
                sns.boxplot(x=data, color=col, **box_kw)
                ax.set_yticks([])
            else:
                if points:
                    sns.stripplot(data=data, x=x, y=y, color=col, **strip_kw)
                sns.boxplot(data=data, x=x, y=y, color=col, **box_kw)
                ax.set_yticks([]) if x is not None else ax.set_xticks([])
            return

        y_cat = self._is_cat(data[y]) and not self._is_cat(data[x])
        cat_col = y if y_cat else x
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))

        if hue is None:
            cmap = self._palette_map(cats, main=main, second=second)
            if points:
                sns.stripplot(data=data, x=x, y=y, hue=cat_col, order=cats, palette=cmap, dodge=False, **strip_kw)
            sns.boxplot(data=data, x=x, y=y, hue=cat_col, order=cats, palette=cmap, dodge=False, **box_kw)
            if ax.get_legend():
                ax.get_legend().remove()
        else:
            hues = list(dict.fromkeys(data[hue].dropna()))
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
            if points:
                sns.stripplot(data=data, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap, dodge=True, **strip_kw)
            sns.boxplot(data=data, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap, dodge=True, **box_kw)
            if not y_cat:
                ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.14)
            handles, labels = ax.get_legend_handles_labels()
            n_h = len(hues)
            self._style_hue_legend(ax, handles=handles[-n_h:], labels=labels[-n_h:])

        ax.set_ylabel("") if y_cat else ax.set_xlabel("")

    def violinplot(self, ax, data, x=None, y=None, hue=None, order=None, main=None, second=None,
                   points=None, clip_q=0.98, cut=0.0):
        """Violin plot translucido: univariado (com pontos por hue), bivariado ou multivariado.

        `cut=0.0` (padrao) evita que a densidade KDE ultrapasse o minimo/maximo real (ex.: valores negativos).
        """
        show_pts = (hue is not None and (x is None or y is None)) if points is None else bool(points)

        if x is None or y is None:
            if hue is not None:
                if x is None and y is None:
                    vals, hue_vals, orient_h = pd.Series(data), pd.Series(hue), True
                else:
                    col_num = x if x is not None else y
                    vals, hue_vals, orient_h = data[col_num], data[hue], (x is not None)
                col_v = self.BASE
            else:
                if x is None and y is None:
                    vals, orient_h = pd.Series(data), True
                else:
                    col_num = x if x is not None else y
                    vals, orient_h = data[col_num], (x is not None)
                hue_vals = None
                col_v = self.MAIN if main else (self.SECOND if second else self.BASE)

            vals_clean = vals.dropna()
            vals_p = vals_clean[vals_clean <= vals_clean.quantile(clip_q)] if clip_q is not None else vals_clean
            sns.violinplot(x=vals_p if orient_h else None, y=None if orient_h else vals_p,
                           color=col_v, inner=None, width=0.55, bw_adjust=1.2, cut=cut, linewidth=0, ax=ax, zorder=2)
            for poly in ax.collections:
                poly.set_facecolor(col_v)
                poly.set_alpha(0.28)
                poly.set_edgecolor(col_v)
                poly.set_linewidth(1.5)

            p05, q1, med, q3, p95 = np.percentile(vals_clean, [5, 25, 50, 75, 95])
            if orient_h:
                ax.hlines(0, p05, p95, color=col_v, linewidth=1.4, zorder=3)
                ax.plot([q1, q3], [0, 0], color=col_v, linewidth=5.5, solid_capstyle="round", zorder=4)
                ax.scatter([med], [0], color=self.BG, edgecolor=col_v, s=44, linewidth=1.8, zorder=5)
                ax.set_ylim(-0.68, 0.78)
                ax.set_yticks([])
            else:
                ax.vlines(0, p05, p95, color=col_v, linewidth=1.4, zorder=3)
                ax.plot([0, 0], [q1, q3], color=col_v, linewidth=5.5, solid_capstyle="round", zorder=4)
                ax.scatter([0], [med], color=self.BG, edgecolor=col_v, s=44, linewidth=1.8, zorder=5)
                ax.set_xlim(-0.68, 0.78)
                ax.set_xticks([])

            if show_pts:
                if hue_vals is not None:
                    self._scatter_univariate_hue(ax, vals, hue_vals, orient_h=orient_h, main=main, second=second)
                else:
                    sns.stripplot(x=vals_clean if orient_h else None, y=None if orient_h else vals_clean,
                                  color=col_v, size=3.6, alpha=0.45, jitter=0.14, ax=ax, zorder=6)
            return

        y_cat = self._is_cat(data[y]) and not self._is_cat(data[x])
        cat_col, num_col = (y, x) if y_cat else (x, y)
        cats = list(order) if order is not None else list(dict.fromkeys(data[cat_col].dropna()))

        grp_cols = [cat_col, hue] if hue is not None else [cat_col]
        df_p = data[grp_cols + [num_col]].dropna().copy()
        if clip_q is not None:
            lim = df_p.groupby(grp_cols)[num_col].transform(lambda s: s.quantile(clip_q))
            df_p = df_p[df_p[num_col] <= lim]

        if hue is None:
            cmap = self._palette_map(cats, main=main, second=second)
            sns.violinplot(data=df_p, x=x, y=y, hue=cat_col, order=cats, palette=cmap,
                           inner=None, dodge=False, width=0.72, bw_adjust=1.2, cut=cut, linewidth=0, ax=ax, zorder=2)
            if ax.get_legend():
                ax.get_legend().remove()

            cats_validos = [c for c in cats if len(df_p[df_p[cat_col] == c]) > 0]
            for poly, cat in zip(ax.collections, cats_validos):
                col = cmap[cat]
                poly.set_facecolor(col)
                poly.set_alpha(0.30)
                poly.set_edgecolor(col)
                poly.set_linewidth(1.5)

            if show_pts:
                sns.stripplot(data=data, x=x, y=y, hue=cat_col, order=cats, palette=cmap,
                              dodge=False, size=3.5, alpha=0.42, jitter=0.14, ax=ax, zorder=3)
                if ax.get_legend():
                    ax.get_legend().remove()

            for i, cat in enumerate(cats):
                vals = data.loc[data[cat_col] == cat, num_col].dropna().to_numpy()
                if len(vals) == 0:
                    continue
                p05, q1, med, q3, p95 = np.percentile(vals, [5, 25, 50, 75, 95])
                col = cmap[cat]
                if y_cat:
                    ax.hlines(i, p05, p95, color=col, linewidth=1.4, alpha=0.85, zorder=4)
                    ax.plot([q1, q3], [i, i], color=col, linewidth=6.0, solid_capstyle="round", zorder=5)
                    ax.scatter([med], [i], color=self.BG, edgecolor=col, s=46, linewidth=1.8, zorder=6)
                else:
                    ax.vlines(i, p05, p95, color=col, linewidth=1.4, alpha=0.85, zorder=4)
                    ax.plot([i, i], [q1, q3], color=col, linewidth=6.0, solid_capstyle="round", zorder=5)
                    ax.scatter([i], [med], color=self.BG, edgecolor=col, s=46, linewidth=1.8, zorder=6)
        else:
            hues = list(dict.fromkeys(data[hue].dropna()))
            cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
            sns.violinplot(data=df_p, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap,
                           split=(len(hues) == 2), inner="quartile", width=0.76, bw_adjust=1.2, cut=cut,
                           linewidth=1.3, ax=ax, zorder=2)
            for poly in ax.collections:
                poly.set_alpha(0.55)
                poly.set_edgecolor(self.BG)
                poly.set_linewidth(1.4)
            for ln in ax.lines:
                ln.set_color(self.BG)
                ln.set_linewidth(1.4)
            if show_pts:
                sns.stripplot(data=data, x=x, y=y, hue=hue, order=cats, hue_order=hues, palette=cmap,
                              dodge=True, size=3.4, alpha=0.45, jitter=0.14, ax=ax, zorder=3)
            if not y_cat:
                ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.15)
            handles, labels = ax.get_legend_handles_labels()
            n_h = len(hues)
            self._style_hue_legend(ax, handles=handles[:n_h], labels=labels[:n_h])

        ax.set_ylabel("") if y_cat else ax.set_xlabel("")

    def scatterplot(self, ax, data, x, y, hue=None, size=None, main=None, second=None, highlight=None, trend=False):
        """Scatter bivariado ou multivariado: highlight booleano, hue (cat/num), size e tendencia."""
        subset = [c for c in [x, y, size] if c is not None]
        df_c = data.dropna(subset=subset)
        ax._ed_last_xy = (df_c[x].to_numpy(), df_c[y].to_numpy())

        if highlight is not None:
            mask = (
                df_c[highlight].astype(bool)
                if isinstance(highlight, str)
                else pd.Series(highlight, index=data.index).loc[df_c.index].astype(bool)
            )
            base_df, hi_df = df_c[~mask], df_c[mask]
            if trend and len(base_df) > 1:
                sns.regplot(data=base_df, x=x, y=y, scatter=False, ci=None,
                            color=self.SECOND, line_kws={"linewidth": 2.0, "linestyle": "--"}, ax=ax)
            sns.scatterplot(data=base_df, x=x, y=y, size=size, color=self.BASE, s=48 if size is None else None,
                            alpha=0.72, edgecolor=self.BG, linewidth=0.65, legend=False, ax=ax, zorder=3)
            if len(hi_df):
                sns.scatterplot(data=hi_df, x=x, y=y, size=size, color=self.MAIN, s=85 if size is None else None,
                                alpha=0.95, edgecolor=self.BG, linewidth=1.1, legend=False, ax=ax, zorder=5)
            return

        if hue is None:
            if trend and len(df_c) > 1:
                sns.regplot(data=df_c, x=x, y=y, scatter=False, ci=None,
                            color=self.SECOND, line_kws={"linewidth": 2.0, "linestyle": "--"}, ax=ax)
            col = self.MAIN if main else (self.SECOND if second else self.BASE)
            sns.scatterplot(data=df_c, x=x, y=y, size=size, color=col, s=52 if size is None else None,
                            alpha=0.78, edgecolor=self.BG, linewidth=0.7, legend=bool(size), ax=ax, zorder=3)
            if size:
                ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.15)
                self._style_hue_legend(ax, title=size)
            return

        if not self._is_cat(df_c[hue]):
            if trend and len(df_c) > 1:
                sns.regplot(data=df_c, x=x, y=y, scatter=False, ci=None,
                            color=self.LABEL, line_kws={"linewidth": 1.8, "linestyle": "--"}, ax=ax)
            sz = (df_c[size] / df_c[size].max() * 170 + 25) if size else 58
            sc = ax.scatter(df_c[x], df_c[y], c=df_c[hue], s=sz, cmap=self._cmap("sequential"),
                            alpha=0.88, edgecolors=self.BG, linewidths=0.7, zorder=4)
            cbar = ax.figure.colorbar(sc, ax=ax, fraction=0.04, pad=0.03)
            cbar.outline.set_visible(False)
            cbar.ax.tick_params(length=0, labelsize=8.5, colors=self.LABEL)
            cbar.set_label(hue, fontsize=8.8, color=self.LABEL)
            ax.set_xlabel(x)
            ax.set_ylabel(y)
            return

        hues = list(dict.fromkeys(df_c[hue].dropna()))
        cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
        ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))

        if trend and len(df_c) > 1:
            sns.regplot(data=df_c, x=x, y=y, scatter=False, ci=None,
                        color=self.LABEL, line_kws={"linewidth": 1.8, "linestyle": "--", "alpha": 0.7}, ax=ax)

        for i, h in enumerate(ordem_plot):
            sub = df_c[df_c[hue] == h]
            col = cmap[h]
            is_hi = col != self.BASE
            sz = (sub[size] / df_c[size].max() * 170 + 25) if size else (78 if is_hi else 46)
            ax.scatter(sub[x], sub[y], color=col, s=sz, alpha=0.92 if is_hi else 0.68,
                       edgecolors=self.BG, linewidths=0.9 if is_hi else 0.6, label=str(h), zorder=3 + i)
        ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] * 1.15)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        self._sort_hue_legend(ax, cmap)

    def lineplot(self, ax, data, x=None, y=None, hue=None, main=None, second=None,
                 role="main", smooth=True, area=False, base_area=None, label="", label_dy=0.0, agg="mean"):
        """Curva editorial: sequencia 1D, arrays (x, y), DataFrame bi ou multivariado (hue)."""
        if isinstance(data, pd.DataFrame):
            x_is_cat = self._is_cat(data[x])
            x_vals = list(dict.fromkeys(data[x].dropna()))
            if not x_is_cat:
                x_vals = sorted(x_vals)
            x_map = {v: i for i, v in enumerate(x_vals)} if x_is_cat else None

            if hue is None:
                serie = data.groupby(x, sort=(not x_is_cat))[y].agg(agg).dropna()
                if not x_is_cat:
                    serie = serie.sort_index()
                xs = [x_map[k] for k in serie.index] if x_is_cat else serie.index.to_numpy()
                r = "main" if main else ("second" if second else role)
                self.lineplot(ax, xs, serie.values, role=r, smooth=smooth, area=area,
                              base_area=base_area, label=label, label_dy=label_dy)
            else:
                hues = list(dict.fromkeys(data[hue].dropna()))
                cmap = self._palette_map(hues, main=main, second=second, auto_cycle=True)
                ordem_plot = sorted(hues, key=lambda h: 2 if cmap[h] == self.MAIN else (1 if cmap[h] == self.SECOND else 0))
                piv = data.pivot_table(index=x, columns=hue, values=y, aggfunc=agg, sort=(not x_is_cat)).reindex(x_vals)

                finais = []
                for h in ordem_plot:
                    if h not in piv.columns:
                        continue
                    ys = piv[h].dropna()
                    if len(ys) == 0:
                        continue
                    xs_h = np.arange(len(x_vals))[piv[h].notna()] if x_is_cat else ys.index.to_numpy()
                    col = cmap[h]
                    r = "main" if col == self.MAIN else ("second" if col == self.SECOND else "base")
                    self.lineplot(ax, xs_h, ys.values, role=r, smooth=smooth, area=(area and r == "main"),
                                  base_area=base_area, label="")
                    ax.scatter([xs_h[-1]], [ys.values[-1]], color=col, s=34, zorder=5)
                    finais.append((float(ys.values[-1]), float(xs_h[-1]), str(h), col, r))

                finais.sort(key=lambda t: t[0])
                y_span = (ax.get_ylim()[1] - ax.get_ylim()[0]) or 1.0
                min_gap = y_span * 0.065
                y_pos = []
                for y_end, x_end, txt, col, r in finais:
                    y_adj = y_end if not y_pos else max(y_end, y_pos[-1] + min_gap)
                    y_pos.append(y_adj)
                    ax.text(x_end, y_adj, txt, transform=ax.transData + self._pt(ax.figure, 7, 0),
                            color=self.LABEL if r == "base" else col, fontsize=8.8,
                            fontweight="normal" if r == "base" else "bold", va="center")

                x_min, x_max = ax.get_xlim()
                ax.set_xlim(x_min, x_max + (x_max - x_min) * 0.22)

            if x_is_cat:
                ax.set_xticks(np.arange(len(x_vals)))
                ax.set_xticklabels([str(v) for v in x_vals])
            ax.set_ylabel(y)
            return

        if x is None:
            y_arr = np.asarray(data, dtype=float)
            x_raw = list(range(len(y_arr)))
        else:
            x_raw = list(data)
            y_arr = np.asarray(x, dtype=float)

        x_is_cat = self._is_cat(x_raw)
        xa = np.arange(len(x_raw), dtype=float) if x_is_cat else np.asarray(x_raw, dtype=float)
        if not x_is_cat and len(xa) >= 2 and not np.all(np.diff(xa) >= 0):
            ord_i = np.argsort(xa)
            xa, y_arr = xa[ord_i], y_arr[ord_i]

        ax._ed_last_xy = (xa, y_arr)

        cores = {"main": self.MAIN, "second": self.SECOND, "base": self.BASE}
        lws = {"main": 3.0, "second": 2.5, "base": 2.0}
        col, lw = cores.get(role, role), lws.get(role, 2.5)

        can_pchip = smooth and len(xa) >= 3 and np.all(np.diff(xa) > 0)
        if can_pchip:
            xs = np.linspace(xa.min(), xa.max(), 300)
            ys = PchipInterpolator(xa, y_arr)(xs)
        else:
            xs, ys = xa, y_arr

        ax.plot(xs, ys, color=col, linewidth=lw, zorder=4 if role == "main" else 3)
        if area:
            ax.fill_between(xs, base_area if base_area is not None else float(y_arr.min()), ys, color=col, alpha=0.08, zorder=2)
        if label:
            ax.scatter([xa[-1]], [y_arr[-1]], color=col, s=34, zorder=5)
            ax.text(xa[-1], y_arr[-1], label, transform=ax.transData + self._pt(ax.figure, 7, label_dy),
                    color=self.LABEL if role == "base" else col, fontsize=8.8,
                    fontweight="normal" if role == "base" else "bold", va="center")
        if x_is_cat:
            ax.set_xticks(np.arange(len(x_raw)))
            ax.set_xticklabels([str(v) for v in x_raw])

    def heatmap(self, ax, data, x=None, y=None, values=None, agg="mean",
                triangular=None, kind="num", decimals=2, cmap=None, vmin=None, vmax=None, center=None):
        """Heatmap: vermelho (alto/positivo), azul (baixo/negativo) e cinza claro (proximo a zero)."""
        if x is not None and y is not None:
            if values is None:
                df_mat = pd.crosstab(data[y], data[x])
                decimals = 0 if decimals == 2 else decimals
            else:
                df_mat = data.pivot_table(index=y, columns=x, values=values, aggfunc=agg)
        else:
            df_mat = data

        arr = df_mat.to_numpy(dtype=float)
        finite = arr[np.isfinite(arr)]
        is_sym = arr.shape[0] == arr.shape[1] and np.allclose(np.nan_to_num(arr), np.nan_to_num(arr.T), atol=1e-6)
        has_neg = bool(np.any(finite < 0)) if finite.size else False
        is_corr = is_sym and finite.size > 0 and float(finite.min()) >= -1.0001 and float(finite.max()) <= 1.0001

        tri = is_sym if triangular is None else triangular
        cm_kind = ("diverging" if (is_sym or has_neg) else "sequential") if cmap is None else cmap

        # Garante zero exatamente no cinza claro em escalas divergentes
        if cm_kind == "diverging":
            if center is None:
                center = 0.0
            if is_corr:
                vmin = -1.0 if vmin is None else vmin
                vmax = 1.0 if vmax is None else vmax
            elif vmin is None and vmax is None and finite.size:
                max_abs = float(np.max(np.abs(finite - center))) or 1.0
                vmin, vmax = center - max_abs, center + max_abs

        mask = np.triu(np.ones_like(df_mat, dtype=bool), k=1) if tri else None

        if kind == "num":
            d = max(0, min(int(decimals), 6))
            annot_arg, fmt_arg = True, f".{d}f"
            max_len = max(len(f"{v:.{d}f}") for v in finite) if finite.size else 4
        else:
            map_fn = getattr(df_mat, "map", None) or df_mat.applymap
            annot_arg = map_fn(lambda v: self._fmt_num(v, kind=kind, decimals=decimals, fixed=False))
            fmt_arg = ""
            max_len = max(len(str(v)) for v in annot_arg.to_numpy().ravel()) if annot_arg.size else 4

        hm_size = 9.4 if max_len <= 5 else (8.2 if max_len <= 7 else 6.8)
        use_square = max_len <= 6

        sns.heatmap(
            df_mat, mask=mask, annot=annot_arg, fmt=fmt_arg,
            cmap=self._cmap(cm_kind), vmin=vmin, vmax=vmax, center=center,
            square=use_square, linewidths=3.0, linecolor=self.BG, cbar=False,
            annot_kws={"size": hm_size, "weight": "bold"}, ax=ax,
        )
        ax.set_aspect("equal" if use_square else "auto", anchor="W")
        ax.set_xticklabels(df_mat.columns, rotation=25, ha="right", color=self.TITLE)
        ax.set_yticklabels(df_mat.index, rotation=0, color=self.TITLE)
        ax.set_xlabel("")
        ax.set_ylabel("")
