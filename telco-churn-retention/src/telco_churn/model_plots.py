"""Gráficos da modelação (notebook 02). Guardam a figura em outputs/figures/ via save_fig.

Notação IBCS (style.py): modelo final a cinzento-escuro, outros modelos a cinzento, linhas de base
a cinzento-claro, benchmark IBM com contorno (referência externa, sem preenchimento).
Verde/vermelho só para o que é desejável/indesejável (ex.: sobreajuste).
"""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

from .modelling import BASELINE, BENCHMARK, METRICS, RULE_BASELINE, threshold_table
from .style import (BAD, BG, CMAP_SEQUENTIAL, DARK, GREY, HIGHLIGHT, INK, LIGHT, fmt_num,
                    fmt_pct, hide_value_axis, ibcs_title, pt_axis, save_fig)

LOWER_IS_BETTER = [m for m, (_, higher) in METRICS.items() if not higher]
THRESHOLD_GRID = np.linspace(0.05, 0.95, 91)   # limiares do gráfico de métricas por limiar

METRIC_TITLES = {
    "auc": "ROC AUC", "pr_auc": "PR AUC", "brier": "Brier", "log_loss": "Log loss",
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision", "recall": "Recall", "f1": "F1",
}


def _color(model: str, best: str | None = None) -> str:
    """Cor de um modelo nos gráficos de barras."""
    if model in (BASELINE, RULE_BASELINE):
        return LIGHT
    if model == BENCHMARK:
        return BG
    if model == best:
        return DARK
    return GREY


def _annotate_cells(ax, text, dark, fontsize: int = 8) -> None:
    """Escreve o texto de cada célula de uma grelha (imshow); a branco nas células escuras."""
    for i, row in enumerate(text):
        for j, label in enumerate(row):
            ax.text(j, i, label, ha="center", va="center", fontsize=fontsize,
                    color="#FFFFFF" if dark[i][j] else INK)


# --- Comparação geral --------------------------------------------------------------------
WHO = "Telco, clientes Churned e Stayed"


def _bars(ax, names, vals, best=None, err=None):
    """Barras horizontais com a notação dos modelos; o benchmark IBM só com contorno."""
    ax.barh(names, vals, xerr=err, color=[_color(i, best) for i in names], height=0.6,
            edgecolor=[INK if i == BENCHMARK else "none" for i in names], linewidth=1,
            error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})


def plot_cv_comparison(cv: pd.DataFrame, name: str = "21_cv_modelos",
                       title: str = "validação cruzada 5-fold, treino", show: bool = True,
                       best: str | None = None):
    """AUC médio ± desvio-padrão por modelo e referências, com eixo a começar em zero (CH 1.1)."""
    cv = cv.drop(index=BASELINE, errors="ignore").sort_values("auc", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(cv) + 1.3))
    _bars(ax, list(cv.index), cv["auc"], best=best, err=cv.get("auc_std"))
    ax.invert_yaxis()
    errs = cv["auc_std"] if "auc_std" in cv else pd.Series(0, index=cv.index)
    for i, (v, e) in enumerate(zip(cv["auc"], errs)):
        ax.text(v + e, i, f"  {fmt_num(v, 3)}", va="center", fontsize=8)
    ax.set_xlim(0, 1.12)
    hide_value_axis(ax)
    ibcs_title(ax, "ROC AUC", "", who=WHO, when=title)
    save_fig(fig, name, show)


def plot_metrics_panel(view: pd.DataFrame, std: pd.DataFrame | None = None,
                       train: pd.DataFrame | None = None, best: str | None = None,
                       name: str = "22_painel_metricas_cv",
                       title: str = "Nove métricas por modelo — validação cruzada (5-fold)",
                       show: bool = True):
    """Um painel por métrica e uma barra por modelo (small multiples, CO 5.1).

    view:  valores (modelos x métricas), ex.: médias em CV ou holdout.
    std:   desvio-padrão entre folds, opcional.
    train: valores no treino, opcional, como losango; longe da barra = sobreajuste.
    """
    order = list(view.sort_values("auc", ascending=False).index)
    fig, axes = plt.subplots(3, 3, figsize=(15, 0.36 * len(order) * 3 + 2.5), sharey=True)
    for ax, m in zip(axes.ravel(), METRICS):
        vals = view.loc[order, m].astype(float)
        err = std.loc[order, m].astype(float) if std is not None else None
        _bars(ax, order, vals, best=best, err=err)
        if train is not None:
            ax.scatter(train.loc[order, m].astype(float), order, marker="D", s=16,
                       facecolor=BG, edgecolor=INK, linewidth=1, zorder=3)
        xmax = 1.15
        if m in LOWER_IS_BETTER:   # métricas sem teto natural: escala pelo maior valor
            xmax = 1.3 * max(vals.max(), train[m].max() if train is not None else 0)
        anchor = vals + (err.fillna(0) if err is not None else 0)
        if train is not None:   # rótulo à direita do losango, se este estiver mais longe
            anchor = np.maximum(anchor, train.loc[order, m].astype(float))
        for i, (v, a) in enumerate(zip(vals, anchor)):
            ax.text(a + xmax * 0.02, i, fmt_num(v, 3), va="center", fontsize=7)
        ax.set_xlim(0, xmax)
        hide_value_axis(ax)
        better = "menor" if m in LOWER_IS_BETTER else "maior"
        ax.set_title(f"{METRIC_TITLES[m]} ({better} é melhor)", fontweight="bold")
        ax.tick_params(axis="y", labelsize=8)
    axes[0, 0].invert_yaxis()
    note = ("barra = média em CV (± desvio-padrão)  ·  losango = treino" if train is not None
            else "")
    fig.suptitle(f"{WHO}\n{title}" + (f"\n{note}" if note else ""), x=0.01, ha="left",
                 fontsize=10, y=1.02)
    save_fig(fig, name, show)


def plot_overfitting(table: pd.DataFrame, metric: str = "auc", name: str = "23_sobreajuste",
                     show: bool = True):
    """Valor no treino vs em CV por modelo; diferença > 0,03 a vermelho (indesejável)."""
    t = table.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(t) + 1.4))
    y = np.arange(len(t))
    ax.hlines(y, t[metric], t[f"{metric}_train"], color=LIGHT, linewidth=3, zorder=1)
    ax.scatter(t[f"{metric}_train"], y, s=50, facecolor=BG, edgecolor=DARK, linewidth=1.5,
               zorder=2)
    ax.scatter(t[metric], y, s=50, color=DARK, zorder=3)
    for i, (cv, tr) in enumerate(zip(t[metric], t[f"{metric}_train"])):
        sign = "+" if tr >= cv else ""
        ax.text(min(cv, tr) - 0.01, i, fmt_num(cv, 3), ha="right", va="center", fontsize=7)
        ax.text(max(cv, tr) + 0.01, i, f"Δ {sign}{fmt_num(tr - cv, 3)}", ha="left",
                va="center", fontsize=7, color=BAD if tr - cv > 0.03 else INK)
    ax.set_yticks(y, t.index, fontsize=8)
    # Pontos (posição, não comprimento): a janela pode não começar em zero, com o eixo visível
    lo = min(t[metric].min(), t[f"{metric}_train"].min())
    ax.set_xlim(max(0.0, lo - 0.06), 1.04)
    ax.set_xticks([v for v in ax.get_xticks() if v <= 1.0])
    pt_axis(ax, "num", None, decimals=2)
    ax.set_xlabel(METRIC_TITLES[metric])
    ibcs_title(ax, f"{METRIC_TITLES[metric]} no treino e em validação cruzada", who=WHO,
               when="● CV   ○ treino   Δ = sobreajuste (vermelho se > 0,03)")
    save_fig(fig, name, show)


# --- Curvas e matrizes -------------------------------------------------------------------
def _curve_style(model: str, best: str | None) -> dict:
    """Modelo final grosso e escuro; benchmark IBM tracejado; restantes finos e cinzentos."""
    if model == best:
        return dict(color=DARK, linewidth=2.4, linestyle="-", zorder=3)
    if "IBM" in model:
        return dict(color=INK, linewidth=1.2, linestyle="--", zorder=2)
    return dict(color=LIGHT, linewidth=1.0, linestyle="-", zorder=1)


def plot_roc_pr(y, probas: dict, best: str | None = None, name: str = "23b_roc_pr_cv",
                title: str = "previsões out-of-fold", show: bool = True):
    """ROC e PR de todos os modelos. Modelo final escuro e grosso; benchmark tracejado."""
    y = np.asarray(y)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for model, p in probas.items():
        if model == BASELINE:
            continue
        p = np.asarray(p, dtype=float)
        kw = _curve_style(model, best)
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{model} ({fmt_num(roc_auc_score(y, p), 3)})", **kw)
        axes[1].plot(rec, prec, **kw)
    axes[0].plot([0, 1], [0, 1], color=GREY, linestyle=":", linewidth=1)
    axes[1].axhline(y.mean(), color=GREY, linestyle=":", linewidth=1)
    axes[1].text(0.01, y.mean() + 0.01, f"taxa de churn {fmt_pct(y.mean())}", color=GREY,
                 fontsize=7)
    axes[0].set(xlabel="Falsos positivos (fiéis sinalizados)",
                ylabel="Verdadeiros positivos (churners apanhados)", xlim=(0, 1), ylim=(0, 1.02))
    axes[1].set(xlabel="Recall (churners apanhados)", ylabel="Precision (sinalizados que saíram)",
                xlim=(0, 1), ylim=(0, 1.02))
    for ax in axes:
        pt_axis(ax, "pct", "pct")
    axes[0].legend(loc="lower right", fontsize=7, title="ROC AUC", title_fontsize=7)
    ibcs_title(axes[0], "Curva ROC", who=WHO, when=title)
    ibcs_title(axes[1], "Curva Precision-Recall", who="", when=title)
    save_fig(fig, name, show)


def plot_confusion_matrices(y, probas: dict, threshold: float = 0.5, ncols: int = 3,
                            name: str = "23c_matrizes_confusao_cv",
                            title: str = "previsões out-of-fold", show: bool = True):
    """Uma matriz por modelo: nº de clientes e % da linha (classe real)."""
    models = [m for m in probas if m != BASELINE]
    nrows = math.ceil(len(models) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.1 * nrows))
    axes = np.atleast_1d(axes).ravel()
    labels = ["Stayed", "Churned"]
    for ax, model in zip(axes, models):
        cm = confusion_matrix(y, np.asarray(probas[model]) >= threshold)
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=CMAP_SEQUENTIAL, vmin=0, vmax=1)
        text = [[f"{fmt_num(cm[r, c])}\n{fmt_pct(share[r, c], 0)}" for c in range(2)]
                for r in range(2)]
        _annotate_cells(ax, text, share > 0.6, fontsize=9)
        ax.set_xticks([0, 1], labels, fontsize=8)
        ax.set_yticks([0, 1], labels, fontsize=8)
        ax.set_xlabel("previsto", fontsize=8)
        ax.set_ylabel("real", fontsize=8)
        ax.set_title(model, fontweight="bold")
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in axes[len(models):]:
        ax.set_visible(False)
    fig.suptitle(f"{WHO}\nMatrizes de confusão em nº e % da classe real, limiar "
                 f"{fmt_num(threshold, 2)}\n{title} (canto inferior esquerdo = churners não "
                 "detetados)", x=0.01, ha="left", fontsize=10, y=1.04)
    save_fig(fig, name, show)


def plot_threshold(y, p, model: str, marker: float | None = None,
                   name: str = "23d_limiar_modelo_final", show: bool = True):
    """Precision, recall, F1 e % de clientes sinalizados em função do limiar de decisão.

    Legendas no fim de cada linha (UN 2.3), sem caixa de legenda.
    """
    grid = THRESHOLD_GRID
    t = threshold_table(y, p, grid)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lines = [("precision", DARK, "-"), ("recall", GREY, "-"), ("f1", DARK, "--"),
             ("pct_sinalizados", LIGHT, "-")]
    labels = {"precision": "Precision", "recall": "Recall", "f1": "F1",
              "pct_sinalizados": "% sinalizados"}
    for col, color, style in lines:
        ax.plot(grid, t[col], color=color, linewidth=1.8, linestyle=style)
        ax.text(grid[-1] + 0.01, t[col].iloc[-1], labels[col], va="center", fontsize=8)
    if marker is not None:
        ax.axvline(marker, color=HIGHLIGHT, linestyle="--", linewidth=1)
        ax.text(marker, 1.03, f" limiar {fmt_num(marker, 2)}", color=HIGHLIGHT, fontsize=8)
    ax.set(xlim=(0, 1.12), ylim=(0, 1.08), xlabel="Limiar de decisão")
    pt_axis(ax, "num", "pct", decimals=1)
    ibcs_title(ax, "Métricas por limiar de decisão", "%", who=f"{WHO}, {model}",
               when="previsões out-of-fold")
    save_fig(fig, name, show)


# --- Holdout e priorização -----------------------------------------------------------------
def plot_roc_calibration(y: pd.Series, probas: dict, show: bool = True):
    """Curvas ROC (esq.) e de calibração (dir.) no holdout. O 1.º modelo é o final."""
    styles = [dict(color=DARK, linewidth=2.2, linestyle="-"),
              dict(color=INK, linewidth=1.2, linestyle="--"),
              dict(color=GREY, linewidth=1.2, linestyle="-"),
              dict(color=LIGHT, linewidth=1.2, linestyle="-")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for (name, p), kw in zip(probas.items(), styles):
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} ({fmt_num(roc_auc_score(y, p), 3)})", **kw)
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        axes[1].plot(mean, frac, marker="o", markersize=3, label=name, **kw)
    for ax in axes:
        ax.plot([0, 1], [0, 1], color=GREY, linestyle=":", linewidth=1)
        ax.legend(loc="lower right", fontsize=7)
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        pt_axis(ax, "pct", "pct")
    axes[0].set(xlabel="Falsos positivos", ylabel="Verdadeiros positivos")
    axes[1].set(xlabel="P(churn) prevista", ylabel="Taxa de churn observada")
    ibcs_title(axes[0], "Curva ROC", who=WHO, when="Holdout (20%)")
    ibcs_title(axes[1], "Calibração", who="", when="Holdout (20%)")
    save_fig(fig, "24_roc_calibracao", show)


def plot_capture_curve(curve: pd.DataFrame, show: bool = True):
    """% do CLTV perdido (clientes que saíram) captado vs % de clientes contactados."""
    x = curve["% clientes contactados"]
    styles = [dict(color=DARK, linewidth=2.2), dict(color=GREY, linewidth=1.4),
              dict(color=INK, linewidth=1.2, linestyle="--"),
              dict(color=LIGHT, linewidth=1.2, linestyle="--")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for col, kw in zip(curve.columns.drop("% clientes contactados"), styles):
        ax.plot(x, curve[col], label=col, **kw)
    ax.plot([0, 1], [0, 1], color=GREY, linestyle=":", linewidth=1, label="Aleatório")
    ax.axvline(0.2, color=HIGHLIGHT, linewidth=0.8, linestyle="--")
    ax.text(0.205, 0.03, "capacidade 20%", color=HIGHLIGHT, fontsize=7)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Clientes contactados por ordem de prioridade",
           ylabel="CLTV dos churners captado")
    pt_axis(ax, "pct", "pct")
    ax.legend(loc="lower right", fontsize=7)
    ibcs_title(ax, "Captura de valor", "% do CLTV perdido", who="Telco, clientes estabelecidos",
               when="Holdout (20%)")
    save_fig(fig, "25_captura_valor", show)


def plot_priority_map(prio: pd.DataFrame, top_n: int, name: str = "26_mapa_prioridade",
                      show: bool = True):
    """P(churn) vs CLTV; os top-N por perda esperada em destaque."""
    top = prio["rank"] <= top_n
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.scatter(prio.loc[~top, "p_churn"], prio.loc[~top, "CLTV"], s=6, color=LIGHT,
               label="Restantes")
    ax.scatter(prio.loc[top, "p_churn"], prio.loc[top, "CLTV"], s=10, color=HIGHLIGHT,
               label=f"Top {top_n} por P(churn) × CLTV")
    ax.set(xlim=(0, 1), ylim=(0, None), xlabel="P(churn)", ylabel="CLTV")
    pt_axis(ax, "pct", "num")
    ax.legend(loc="upper left")
    ibcs_title(ax, "Risco e valor por cliente", "P(churn) e CLTV",
               who="Telco, clientes estabelecidos", when="Holdout (20%)")
    save_fig(fig, name, show)


def plot_net_value(curves: dict, name: str = "30_valor_liquido", show: bool = True):
    """Valor líquido observado vs nº de clientes contactados, uma linha por cenário.

    curves: {nome do cenário: DataFrame de retention.net_value_curve}. O cenário "Base" a escuro.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for scenario, curve in curves.items():
        base = scenario == "Base"
        ax.plot(curve["clientes_contactados"], curve["valor_liquido"],
                color=DARK if base else GREY, linewidth=2.2 if base else 1.2,
                linestyle="-" if base else "--")
        ax.text(curve["clientes_contactados"].iloc[-1], curve["valor_liquido"].iloc[-1],
                f" {scenario}", va="center", fontsize=8)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set(xlabel="Clientes contactados por ordem de P(churn) × CLTV")
    pt_axis(ax, "num", "num")
    ibcs_title(ax, "Valor líquido da campanha", "valor salvo − custo, na unidade do CLTV",
               who="Telco, clientes estabelecidos", when="Holdout (20%), por cenário")
    save_fig(fig, name, show)
