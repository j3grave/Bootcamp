"""Gráficos da EDA com a notação IBCS de style.py (cinzentos, destaque azul, números à portuguesa)."""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .style import (CMAP_DIVERGING, DARK, GREY, HIGHLIGHT, INK, LIGHT, TARGET_COLORS,
                    TARGET_LABELS, WHITE, fmt_num, fmt_pct, hide_value_axis, ibcs_title, pt_axis,
                    save_fig)

WHO = "Telco, clientes Churned e Stayed"


def _slug(text: str) -> str:
    """Texto usado no nome do ficheiro da figura (sem espaços nem barras)."""
    return text.replace(" ", "_").replace("/", "_")


def _order_categories(s: pd.Series) -> list:
    """Ordem natural para Yes/No e contratos; restantes por frequência."""
    cats = list(s.value_counts().index)
    if set(cats) == {"Yes", "No"}:
        return ["Yes", "No"]
    contract = ["Month-to-Month", "One Year", "Two Year"]
    if set(cats) == set(contract):
        return contract
    return cats


# --- Target ----------------------------------------------------------------------
def plot_target(y: pd.Series, show: bool = True):
    """Nº e % de clientes Stayed e Churned (barras horizontais: é uma estrutura, UN 3.4)."""
    counts = y.map(TARGET_LABELS).value_counts().reindex(["Stayed", "Churned"])
    fig, ax = plt.subplots(figsize=(5.5, 1.8))
    ax.barh(counts.index, counts.values, color=[TARGET_COLORS[0], TARGET_COLORS[1]], height=0.6)
    ax.invert_yaxis()
    for i, v in enumerate(counts.values):
        ax.text(v, i, f"  {fmt_num(v)} ({fmt_pct(v / counts.sum())})", va="center", fontsize=8)
    ax.set_xlim(0, counts.max() * 1.35)
    hide_value_axis(ax)
    ibcs_title(ax, "Clientes", "nº", who="Telco, população de modelação", when="Extrato Q3")
    save_fig(fig, "06_target", show)


# --- Numéricas ---------------------------------------------------------------------
def plot_numeric(df: pd.DataFrame, col: str, target: str, show: bool = True, prefix="08"):
    """Distribuição de uma variável numérica por target: histograma e boxplot."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), gridspec_kw={"width_ratios": [2.2, 1]})
    for t in (0, 1):
        sns.histplot(df.loc[df[target] == t, col], bins=30, stat="density", element="step",
                     fill=True, alpha=0.5, linewidth=1.2, color=TARGET_COLORS[t],
                     label=TARGET_LABELS[t], ax=axes[0])
    axes[0].legend(loc="upper right")
    axes[0].set_xlabel(col)
    pt_axis(axes[0], y=None)
    axes[0].yaxis.set_visible(False)
    axes[0].spines["left"].set_visible(False)
    ibcs_title(axes[0], col, "densidade, por estado", who=WHO)
    sns.boxplot(data=df, x=target, y=col, hue=target, palette=TARGET_COLORS, legend=False,
                ax=axes[1], linecolor=INK, flierprops={"markerfacecolor": GREY,
                                                         "markeredgecolor": GREY, "markersize": 2})
    axes[1].set_xticks([0, 1], ["Stayed", "Churned"])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    pt_axis(axes[1], x=None)
    ibcs_title(axes[1], "Boxplot", who="")
    save_fig(fig, f"{prefix}_num_{_slug(col)}", show)


def plot_correlation(corr: pd.DataFrame, show: bool = True):
    """Matriz de correlação (Spearman) das numéricas, só o triângulo inferior."""
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    labels = corr.map(lambda v: fmt_num(v, 2))
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, mask=mask, cmap=CMAP_DIVERGING, center=0, vmin=-1, vmax=1, annot=labels,
                fmt="", annot_kws={"size": 7}, linewidths=0.5, linecolor=WHITE,
                cbar_kws={"shrink": 0.7}, ax=ax)
    ibcs_title(ax, "Correlação de Spearman", "ρ, numéricas e target", who=WHO)
    save_fig(fig, "08_correlacao_spearman", show)


# --- Categóricas -------------------------------------------------------------------
def plot_categorical_overview(df: pd.DataFrame, cols: list[str], ncols: int = 4,
                              show: bool = True):
    """Painel com a composição de TODAS as categóricas, todas na mesma escala (CH 4.1)."""
    nrows = math.ceil(len(cols) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 2.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, col in zip(axes, cols):
        order = _order_categories(df[col])
        vc = df[col].value_counts().reindex(order)
        pct = vc / vc.sum()
        ax.barh([str(i) for i in vc.index], pct.values, color=DARK, height=0.6)
        ax.invert_yaxis()
        for i, (p, n) in enumerate(zip(pct.values, vc.values)):
            ax.text(p, i, f"  {fmt_pct(p, 0)} ({fmt_num(n)})", va="center", fontsize=7)
        ax.set_xlim(0, 1.45)
        hide_value_axis(ax)
        ax.set_title(col, fontweight="bold")
        ax.tick_params(axis="y", labelsize=7)
    for ax in axes[len(cols):]:
        ax.set_visible(False)
    fig.suptitle(f"{WHO}\nComposição das variáveis categóricas em % de clientes (nº)",
                 x=0.01, ha="left", fontsize=10, y=1.0)
    save_fig(fig, "09_cat_overview", show)


def plot_categorical_detail(df: pd.DataFrame, col: str, target: str, overall_rate: float,
                            v: float, show: bool = True):
    """Para uma variável: nº de clientes e taxa de churn por categoria, com a média como referência.

    A taxa de churn é uma barra simples (e não uma barra 100% Stayed/Churned): a mensagem é
    o churn de cada categoria comparado com a média. A maior taxa vai a destaque (azul).
    """
    order = _order_categories(df[col])
    vc = df[col].value_counts().reindex(order)
    rate = df.groupby(col)[target].mean().reindex(order)
    labels = [str(i) for i in order]
    h = max(2.0, 0.42 * len(order) + 1.2)

    fig, axes = plt.subplots(1, 2, figsize=(10, h), sharey=True)

    axes[0].barh(labels, vc.values, color=GREY, height=0.6)
    axes[0].invert_yaxis()
    for i, n in enumerate(vc.values):
        axes[0].text(n, i, f"  {fmt_num(n)} ({fmt_pct(n / vc.sum())})", va="center", fontsize=8)
    axes[0].set_xlim(0, vc.max() * 1.6)
    hide_value_axis(axes[0])
    ibcs_title(axes[0], "Clientes", "nº", who=f"{WHO}, por {col}")

    colors = [HIGHLIGHT if r == rate.max() else DARK for r in rate.values]
    axes[1].barh(labels, rate.values, color=colors, height=0.6)
    for i, r in enumerate(rate.values):
        axes[1].text(r, i, f"  {fmt_pct(r)}", va="center", fontsize=8)
    axes[1].axvline(overall_rate, color=INK, linewidth=0.8, linestyle="--")
    axes[1].text(overall_rate, len(order) - 0.45, f"Ø {fmt_pct(overall_rate)}", ha="center",
                 va="top", fontsize=7)
    axes[1].set_xlim(0, max(1.0, rate.max() * 1.25))
    hide_value_axis(axes[1])
    ibcs_title(axes[1], "Taxa de churn", "%", who=f"Cramér's V = {fmt_num(v, 2)}")
    save_fig(fig, f"09_cat_{_slug(col)}", show)


# --- Rankings e verificações -------------------------------------------------------
def plot_ranking(s: pd.Series, title: str, name: str, highlight: set | None = None,
                 xlabel: str = "", show: bool = True):
    """Barras horizontais ordenadas (ranking ↓). Itens em `highlight` a escuro, restantes a cinzento.

    title: medida (vai a negrito no título); xlabel: unidade.
    """
    highlight = highlight or set()
    colors = [DARK if i in highlight else GREY for i in s.index]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(s) + 1.3))
    ax.barh(s.index, s.values, color=colors, height=0.65)
    ax.invert_yaxis()
    for i, v in enumerate(s.values):
        ax.text(v, i, f" {fmt_num(v, 3)}", va="center", fontsize=7)
    ax.set_xlim(0, s.max() * 1.2)
    hide_value_axis(ax)
    ibcs_title(ax, title, xlabel, who=WHO, when="ordenado ↓")
    save_fig(fig, name, show)


def plot_leakage_checks(df: pd.DataFrame, target: str, show: bool = True):
    """Taxa de churn por Satisfaction Score e distribuição do Churn Score IBM por estado."""
    sat = df.groupby("Satisfaction Score")[target].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    colors = [HIGHLIGHT if v == 1 else DARK for v in sat.values]
    bars = axes[0].bar(sat.index.astype(str), sat.values, color=colors, width=0.66)
    for b, v in zip(bars, sat.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v, fmt_pct(v, 0), ha="center", va="bottom",
                     fontsize=8)
    axes[0].set_ylim(0, 1.15)
    hide_value_axis(axes[0], "y")
    axes[0].set_xlabel("Satisfaction Score")
    ibcs_title(axes[0], "Taxa de churn", "%, por Satisfaction Score", who=WHO)
    for t in (0, 1):
        sns.histplot(df.loc[df[target] == t, "Churn Score"], bins=40, stat="density",
                     element="step", fill=True, alpha=0.5, linewidth=1.2, color=TARGET_COLORS[t],
                     label=TARGET_LABELS[t], ax=axes[1])
    axes[1].legend(loc="upper left")
    axes[1].yaxis.set_visible(False)
    axes[1].spines["left"].set_visible(False)
    ibcs_title(axes[1], "Churn Score IBM", "densidade, por estado", who="Benchmark")
    save_fig(fig, "10_leakage_checks", show)
