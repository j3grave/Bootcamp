"""Notação dos gráficos e tabelas, segundo o IBCS (International Business Communication Standards).

Regras aplicadas (código IBCS entre parênteses):
- cor só com significado (SI 2.2): dados a cinzento; azul só para destacar o que a mensagem
  refere (UN 5.1); verde = desejável e vermelho = indesejável, só em variâncias (UN 4.1);
- fundo branco, sem grelha nem moldura; valores escritos nas barras em vez de eixo (SI 1.2, SI 3.1);
- eixos de valor a começar em zero nas barras (CH 1.1);
- números à portuguesa: espaço fino nos milhares e vírgula decimal (UN 1.2);
- título em três partes: quem, o quê (a negrito) e unidade, quando (UN 2.2).

As cores de marca (BLUE, GREEN, BLACK) ficam só para a interface da app e do profiling HTML.
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

from .config import FIG_DIR

# --- Cores de marca (interface da app e do profiling, não dos gráficos) ------------------
BLUE = "#3777FF"
GREEN = "#0EE071"
BLACK = "#000000"
WHITE = "#FFFFFF"

# --- Paleta IBCS dos gráficos ----------------------------------------------------------------
DARK = "#404040"        # valor principal (dados medidos)
GREY = "#8C8C8C"        # valores secundários
LIGHT = "#C8C8C8"       # referência / categoria de fundo
HIGHLIGHT = "#1F6FEB"   # destaque do que a mensagem refere (usar pouco)
GOOD = "#7AB800"        # variância desejável
BAD = "#E2001A"         # variância indesejável
INK = "#1A1A1A"         # texto
BG = WHITE
GRID = "#E6E6E6"

# Stayed e Churned são categorias, não variâncias: tons de cinzento, Churned em destaque
TARGET_COLORS = {0: LIGHT, 1: DARK}
TARGET_LABELS = {0: "Stayed", 1: "Churned"}

# Correlação: o sinal não é bom nem mau -> cinzento escuro (negativa) e azul neutro (positiva)
CMAP_DIVERGING = LinearSegmentedColormap.from_list("ibcs_div", [DARK, WHITE, HIGHLIGHT])
CMAP_SEQUENTIAL = LinearSegmentedColormap.from_list("ibcs_seq", [WHITE, DARK])

RC = {
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": GREY, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.titleweight": "normal", "axes.titlesize": 9, "axes.titlelocation": "left",
    "axes.labelsize": 8, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK,
    "figure.dpi": 110, "savefig.dpi": 140,
    "axes.prop_cycle": cycler(color=[DARK, GREY, LIGHT, HIGHLIGHT]),
    "font.family": "DejaVu Sans",
    "patch.edgecolor": BG, "patch.linewidth": 0.0,
}

NBSP = " "   # espaço fino, separador de milhares (ISO 80000-1)


# --- Números à portuguesa ------------------------------------------------------------------
def fmt_num(x: float, decimals: int = 0) -> str:
    """Número com espaço fino nos milhares e vírgula decimal (ex.: 3 202 ou 0,942)."""
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", NBSP)


def fmt_pct(x: float, decimals: int = 1) -> str:
    """Fração como percentagem com vírgula decimal (ex.: 0.517 -> 51,7%)."""
    return fmt_num(100 * x, decimals) + "%"


def pt_axis(ax, x: str | None = "num", y: str | None = "num", decimals: int = 1) -> None:
    """Formata os eixos à portuguesa: 'num', 'pct' (fração 0–1) ou None para não mexer."""
    fmts = {"num": lambda v, _: fmt_num(v, decimals if abs(v) < 10 else 0),
            "pct": lambda v, _: fmt_pct(v, 0)}
    for kind, axis in ((x, ax.xaxis), (y, ax.yaxis)):
        if kind:
            axis.set_major_formatter(FuncFormatter(fmts[kind]))


# --- Tema e componentes ----------------------------------------------------------------------
def apply_theme() -> None:
    """Aplica o tema IBCS (fundo branco, sem grelha, paleta de cinzentos) a todos os gráficos."""
    sns.set_theme(context="notebook", style="white", rc=RC)
    plt.rcParams.update(RC)


def ibcs_title(ax, what: str, unit: str = "", who: str = "Telco", when: str = "") -> None:
    """Título IBCS no canto superior esquerdo: quem / o quê (negrito) + unidade / quando."""
    ax.set_title("")
    lines = [(who, "normal"), (what + (f" em {unit}" if unit else ""), "bold"), (when, "normal")]
    lines = [(t, w) for t, w in lines if t]
    for i, (text, weight) in enumerate(lines):
        ax.text(0, 1.04 + 0.075 * (len(lines) - 1 - i), text, transform=ax.transAxes,
                ha="left", va="bottom", fontsize=9, fontweight=weight, color=INK)


def hide_value_axis(ax, axis: str = "x") -> None:
    """Tira o eixo de valores quando as barras já têm o valor escrito (SI 3.1)."""
    if axis == "x":
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
    else:
        ax.yaxis.set_visible(False)
        ax.spines["left"].set_visible(False)


def save_fig(fig, name: str, show: bool = True) -> None:
    """Guarda a figura em outputs/figures/<name>.png e mostra-a."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def style_table(df: pd.DataFrame, precision: int = 3, highlight: str | None = None):
    """Tabela IBCS: sem fundos, números alinhados à direita, cabeçalho a negrito com linha por baixo.

    highlight: coluna numérica a mostrar também como barra cinzenta (barra embebida, CO 4.4).
    """
    styler = (
        df.style.format(precision=precision, decimal=",", thousands=NBSP, na_rep="—")
        .set_table_styles([
            {"selector": "th", "props": [("background-color", BG), ("color", INK),
                                         ("font-weight", "bold"), ("text-align", "right"),
                                         ("border-bottom", f"1.5px solid {INK}")]},
            {"selector": "td", "props": [("background-color", BG), ("color", INK),
                                         ("text-align", "right"),
                                         ("border-bottom", f"1px solid {GRID}")]},
            {"selector": "caption", "props": [("color", INK), ("font-weight", "bold"),
                                              ("caption-side", "top"), ("text-align", "left")]},
        ])
    )
    if highlight is not None and highlight in df.columns:
        styler = styler.bar(subset=[highlight], color=LIGHT, vmin=0)
    return styler
