"""App Gradio de retenção: risco de churn e decisão de desconto.

Para um cliente: P(churn), se está no top 20% de risco, fatores e decisão de desconto.
O modelo vem do Model repo em MODEL_REPO ou, localmente, de outputs/artifacts/.

Correr a partir da raiz do projeto: python app/app.py
"""
import os
import sys
from pathlib import Path

# O ZeroGPU só arranca com pelo menos uma função @spaces.GPU, mesmo sem usar a GPU.
# O pacote `spaces` só existe nos Spaces; localmente este bloco não faz nada.
try:
    import spaces   # tem de vir antes de pacotes que usem CUDA
except ImportError:
    spaces = None
if spaces is not None:
    # Tudo corre em CPU, sem gastar a quota de ZeroGPU dos visitantes.
    spaces.disable_gradio_auto_wrap()

    @spaces.GPU(duration=1)
    def _zerogpu_startup_check():
        """Só existe para o ZeroGPU arrancar; nunca é chamada pela app."""
        return None

import gradio as gr
import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
# O pacote telco_churn vem copiado para app/ no deploy; localmente usa-se o de src/
sys.path.insert(0, str(HERE if (HERE / "telco_churn").exists() else HERE.parent / "src"))

from telco_churn import retention, scoring  # noqa: E402

BLUE, GREEN, BLACK = "#3777FF", "#0EE071", "#000000"
LOCAL_ARTIFACTS = HERE.parent / "outputs" / "artifacts"


def load_bundle(filename: str) -> dict:
    """Carrega o modelo do Hugging Face (MODEL_REPO) ou, localmente, de outputs/artifacts/."""
    repo = os.environ.get("MODEL_REPO")
    if repo:
        from huggingface_hub import hf_hub_download
        # Público dispensa token; se for privado, o deploy cria o secret HF_TOKEN no Space.
        path = hf_hub_download(repo_id=repo, filename=filename,
                               token=os.environ.get("HF_TOKEN") or None)
        return joblib.load(path)
    for path in (HERE / filename, LOCAL_ARTIFACTS / filename):   # ao lado da app, ou do projeto
        if path.exists():
            return joblib.load(path)
    raise FileNotFoundError(f"Sem {filename}: definir MODEL_REPO ou correr scripts/run_pipeline.py")


MODEL = load_bundle("final_model.joblib")
FORM = MODEL["form"]
COLUMNS = list(FORM)
F1_CUT = MODEL["f1_cut"]               # limiar oficial: F1 máximo nas previsões out-of-fold
CAPACITY_CUT = MODEL["capacity_cut"]   # P(churn) do top 20% dos clientes estabelecidos

# Ordem e grupos do formulário (as variáveis que não estão aqui vão para "Outros")
# As 6 com maior permutation importance (outputs/tables/14_importancia_permutacao.csv):
# cerca de 90% da importância total. As restantes ficam fechadas, com o valor típico.
MAIN = ["Contract", "Tenure in Months", "Number of Referrals", "Number of Dependents",
        "Monthly Charge", "Age"]
GROUPS = {
    "Principais": MAIN,
    "Perfil": ["Gender", "Age", "Married", "Number of Dependents", "Number of Referrals"],
    "Contrato e faturação": ["Tenure in Months", "Contract", "Offer", "Payment Method",
                             "Paperless Billing", "Monthly Charge", "Total Charges",
                             "Total Refunds", "Total Extra Data Charges",
                             "Total Long Distance Charges"],
    "Serviços": ["Phone Service", "Multiple Lines", "Avg Monthly Long Distance Charges",
                 "Internet Service", "Internet Type", "Avg Monthly GB Download",
                 "Online Security", "Online Backup", "Device Protection Plan",
                 "Premium Tech Support", "Streaming TV", "Streaming Movies", "Streaming Music",
                 "Unlimited Data"],
    "Localização": ["Latitude", "Longitude", "Population"],
}
GROUPS = {g: [c for c in cols if c in FORM and (g == "Principais" or c not in MAIN)]
          for g, cols in GROUPS.items()}
GROUPS["Outros"] = [c for c in COLUMNS if not any(c in g for g in GROUPS.values())]
ORDER = [c for cols in GROUPS.values() for c in cols]

MONEY = {"Monthly Charge", "Total Charges", "Total Refunds", "Total Extra Data Charges",
         "Total Long Distance Charges", "Avg Monthly Long Distance Charges"}
PT = {
    "Gender": "Género", "Age": "Idade", "Married": "Casado(a)",
    "Number of Dependents": "N.º de dependentes", "Number of Referrals": "N.º de recomendações",
    "Tenure in Months": "Antiguidade (meses)", "Contract": "Contrato", "Offer": "Oferta",
    "Payment Method": "Método de pagamento", "Paperless Billing": "Fatura eletrónica",
    "Monthly Charge": "Mensalidade", "Total Charges": "Total faturado",
    "Total Refunds": "Total de reembolsos", "Total Extra Data Charges": "Total de dados extra",
    "Total Long Distance Charges": "Total de chamadas de longa distância",
    "Phone Service": "Serviço telefónico", "Multiple Lines": "Várias linhas",
    "Avg Monthly Long Distance Charges": "Média mensal de longa distância",
    "Internet Service": "Serviço de internet", "Internet Type": "Tipo de internet",
    "Avg Monthly GB Download": "Média mensal de GB descarregados",
    "Online Security": "Segurança online", "Online Backup": "Backup online",
    "Device Protection Plan": "Proteção do equipamento",
    "Premium Tech Support": "Suporte técnico premium", "Streaming TV": "Streaming de TV",
    "Streaming Movies": "Streaming de filmes", "Streaming Music": "Streaming de música",
    "Unlimited Data": "Dados ilimitados", "Latitude": "Latitude", "Longitude": "Longitude",
    "Population": "População da zona",
    "Perfil": "Perfil", "Contrato e faturação": "Contrato e faturação", "Serviços": "Serviços",
    "Localização": "Localização", "Outros": "Outros",
    "Principais": "Variáveis principais",
    "Pressupostos": "Pressupostos assumidos: CLTV e eficácia do desconto (abrir para alterar)",
    "Restantes": "Outras variáveis (efeito pequeno no modelo; valor típico por omissão)",
}
def _label(col: str) -> str:
    """Nome da caixa em português, com ($) nas variáveis monetárias."""
    name = PT.get(col, col)
    return f"{name} ($)" if col in MONEY else name


def _component(col: str):
    """Campo do formulário: lista de opções nas categóricas, número nas numéricas."""
    s = FORM[col]
    if "options" in s:
        return gr.Dropdown(choices=s["options"], value=s["default"], label=_label(col))
    return gr.Number(value=round(s["default"], 2), label=_label(col),
                     minimum=s["min"], maximum=s["max"],
                     info=f"Treino: {s['min']:g} a {s['max']:g}",
                     precision=0 if s["integer"] else 2)


def _customer(values) -> pd.DataFrame:
    """Uma linha com os valores do formulário; um campo apagado volta ao valor típico."""
    row = dict(zip(ORDER, values))
    for col in ORDER:
        if "options" not in FORM[col] and row[col] is None:
            row[col] = FORM[col]["default"]
    return pd.DataFrame([row])[COLUMNS]


def _usd(x: float) -> str:
    """Valor em dólares, com espaço nos milhares (ex.: $4 500). Os dados são da Califórnia."""
    return f"${x:,.0f}".replace(",", "\u00a0")


def _pct(x: float, decimals: int = 1) -> str:
    """Percentagem com vírgula decimal (ex.: 4,4%)."""
    return f"{x:.{decimals}%}".replace(".", ",")


def _metrics(m: dict) -> str:
    """AUC, PR-AUC e Brier num texto curto."""
    return ", ".join(f"{k} {m[c]:.3f}".replace(".", ",")
                     for k, c in (("AUC", "auc"), ("PR-AUC", "pr_auc"), ("Brier", "brier")))


def _risk_text(p: float) -> str:
    """Sinalização pelo limiar oficial (F1 máximo) e, como referência, a capacidade da equipa."""
    flag = ("**sinalizado como risco de churn**" if p >= F1_CUT else "**não sinalizado**")
    cap = "dentro" if p >= CAPACITY_CUT else "fora"
    return (f"{flag} (limiar de F1 máximo: P ≥ {_pct(F1_CUT)}). Referência de capacidade: "
            f"{cap} do top 20% de risco dos clientes estabelecidos (P ≥ {_pct(CAPACITY_CUT)}).")


def discount_chart(p: float, cltv: float, discount: float, months: float, effectiveness: float):
    """Desconto mensal máximo que compensa, em função do CLTV, para a P(churn) deste cliente.

    Da regra de decisão: dar se P × eficácia × CLTV > desconto × meses, logo
    desconto máximo = P × eficácia × CLTV / meses (uma reta que passa na origem).
    """
    if months <= 0:
        return None   # sem duração não há custo: qualquer desconto compensa
    x_max = max(6500.0, cltv * 1.1)   # 6 500 é o CLTV máximo dos dados
    slope = p * effectiveness / months
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot([0, x_max], [0, slope * x_max], color=BLUE, lw=2,
            label="Desconto mensal máximo que compensa")
    ax.fill_between([0, x_max], 0, [0, slope * x_max], color=BLUE, alpha=0.08)
    offer = discount * months < p * effectiveness * cltv
    ax.scatter([cltv], [discount], s=90, zorder=3, color=GREEN if offer else "#2B2B2B",
               edgecolor="white", linewidth=2, label="Este cliente (desconto proposto)")
    ax.scatter([cltv], [slope * cltv], s=30, zorder=3, color=BLUE)
    ax.annotate(f"máx. {_usd(slope * cltv)}/mês", (cltv, slope * cltv),
                textcoords="offset points", xytext=(-8, 10), ha="right", fontsize=9)
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, max(slope * x_max, discount) * 1.15 or 1)
    ax.set_xlabel("CLTV do cliente ($)")
    ax.set_ylabel("Desconto mensal ($)")
    ax.set_title("Abaixo da reta o desconto compensa; acima, não\n"
                 f"P(churn) {_pct(p)} · eficácia {_pct(effectiveness, 0)} · {months:.0f} meses",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.tight_layout()
    plt.close(fig)
    return fig


def recommendations(customer: pd.DataFrame, p: float, new_customer: bool, d: dict,
                    cltv: float, months: float, effectiveness: float) -> str:
    """Recomendações para o contacto com este cliente, a partir das regras da análise.

    As taxas entre parênteses são o churn dos clientes estabelecidos (tenure > 3) do treino.
    São associações, não efeitos causais: hipóteses a testar com um grupo de controlo.
    """
    c = customer.iloc[0]
    if new_customer:
        segment = retention.onboarding_segment(customer).iloc[0]
        step = (f"**Seguir o {segment.lower()}.**" if segment.startswith("Onboarding")
                else "**Sem onboarding específico** (contrato de 1 ou 2 anos).")
        items = [f"{step} Nos clientes com até 3 meses de casa, a P(churn) não serve para "
                 "priorizar (ver acima)."]
    else:
        items = [("**Contactar de forma proativa:** o cliente está acima do limiar de decisão."
                  if p >= F1_CUT else
                  "**Sem contacto proativo para já:** o risco está abaixo do limiar de decisão. "
                  "Usar as sugestões abaixo na próxima interação ou na renovação.")]
    max_discount = p * effectiveness * cltv / months if months > 0 else None
    note = " _(indicativo: cliente novo)_" if new_customer else ""
    if d["dar_desconto"]:
        items.append((f"**Oferecer o desconto proposto** (compensa até "
                      f"{_usd(max_discount)}/mês durante {months:.0f} meses)." if max_discount
                      else "**Oferecer o desconto proposto.**") + note)
    elif max_discount is not None:
        items.append(f"**Não oferecer este desconto:** só compensa até {_usd(max_discount)}/mês "
                     f"durante {months:.0f} meses." + note)
    # Alavancas tiradas da análise exploratória (churn dos estabelecidos no treino)
    if c["Contract"] == "Month-to-Month":
        items.append("Propor a passagem para um **contrato de 1 ou 2 anos** "
                     "(churn de 42% no contrato mensal, contra 11% e 2%).")
    if (c["Internet Type"] == "Fiber Optic" and c["Online Security"] == "No"
            and c["Premium Tech Support"] == "No"):
        items.append("Oferecer **Online Security e Premium Tech Support** "
                     "(churn de 47% na fibra sem nenhum dos dois, contra 23%).")
    if c["Number of Referrals"] == 0:
        items.append("Convidar para o **programa de recomendações** "
                     "(churn de 26% sem recomendações, contra 18%).")
    if c["Monthly Charge"] > 74:
        items.append("**Rever o tarifário:** a mensalidade está no escalão mais caro "
                     "(churn de 31% acima de $74, contra 6% a 17%).")
    if len(items) == 2 and not new_customer:
        items.append(f"{retention.ACTION_ORDER[2]}.")
    lines = [f"{i}. {s}" for i, s in enumerate(items, 1)]
    return ("### Recomendações para este cliente\n\n" + "\n".join(lines) + "\n\n"
            "_As percentagens são o churn dos clientes com mais de 3 meses de casa, no treino. "
            "São associações, não efeitos garantidos: testar cada ação com um grupo de controlo "
            "antes de a generalizar._")


def assess(cltv, discount, months, effectiveness, *values):
    """Separador 'Cliente individual': risco, fatores e decisão de desconto."""
    customer = _customer(values)
    new_customer = bool(scoring.is_new_customer(customer["Tenure in Months"])[0])
    p = float(scoring.predict(MODEL, customer)[0])
    if new_customer:
        segment = retention.onboarding_segment(customer).iloc[0]
        lines = [f"## P(churn) = {_pct(p)} _(indicativo)_",
                 "⚠️ **Cliente novo (tenure ≤ 3 meses).** No treino, quase todos os clientes "
                 "com tão poucos meses saíram, por um efeito da forma como os estados foram "
                 "registados. Para estes clientes o modelo extrapola: o valor acima não deve "
                 "ser usado para priorizar.",
                 f"Segmento de onboarding: **{segment}** (regra de onboarding: contrato e tipo "
                 "de internet). Os clientes novos não entram na prioridade de contacto."]
    else:
        lines = [f"## P(churn) = {_pct(p)}", f"Decisão: {_risk_text(p)}"]

    d = scoring.discount_decision(p, float(cltv), float(discount), float(months),
                                  float(effectiveness))
    verdict = ('<div class="veredito sim">✅ Oferecer o desconto</div>' if d["dar_desconto"]
               else '<div class="veredito nao">❌ Não oferecer o desconto</div>')
    if new_customer:
        verdict += "\n\n_(indicativo: cliente novo — seguir a regra de onboarding)_"
    decision = (
        f"{verdict}\n\n"
        f"- Ganho esperado = P(churn) × eficácia × CLTV = {_pct(p)} × {_pct(effectiveness, 0)} × "
        f"{_usd(cltv)} = **{_usd(d['ganho_esperado'])}**\n"
        f"- Custo = desconto × meses = {_usd(discount)} × {months:.0f} = **{_usd(d['custo'])}**\n"
        f"- Valor líquido esperado: **{'+' if d['valor_liquido'] >= 0 else '−'}"
        f"{_usd(abs(d['valor_liquido']))}**\n\n"
        + ("Em média, o desconto recupera mais valor do que custa." if d["dar_desconto"] else
           "O risco ou o valor do cliente não chegam para pagar o desconto: "
           "procure uma ação mais barata ou reduza o desconto.")
    )
    factors = scoring.local_factors(MODEL, customer).assign(
        efeito_em_P=lambda t: t["efeito_em_P"].map(lambda v: ("+" if v >= 0 else "−") + _pct(abs(v))))
    factors.columns = ["Variável", "Valor do cliente", "Valor típico", "Efeito em P(churn)"]
    chart = discount_chart(p, float(cltv), float(discount), float(months), float(effectiveness))
    recs = recommendations(customer, p, new_customer, d, float(cltv), float(months),
                           float(effectiveness))
    return ("\n\n".join(lines), decision, factors,
            gr.Plot(value=chart, visible=chart is not None), gr.Markdown(value=recs, visible=True))


NOTE = (
    "**Pressuposto:** a eficácia do desconto não vem dos dados. O modelo prevê o **risco** de "
    "saída, não o efeito causal do desconto. Antes de generalizar, testar com um grupo de "
    "controlo e substituir a eficácia assumida pela observada."
)

THEME = gr.themes.Base(primary_hue="blue", neutral_hue="slate").set(
    button_primary_background_fill=BLUE, button_primary_background_fill_hover=GREEN,
    button_primary_text_color="#FFFFFF", body_background_fill_dark=BLACK,
    block_title_text_color=BLUE, slider_color=GREEN)
CSS = f"""
h1, h2 {{ color: {BLUE}; }}
.gradio-container {{ max-width: 1200px !important; }}
.nota {{ border-left: 4px solid {GREEN}; padding-left: 12px; }}
.block.recomendacoes {{ border: 1px solid {BLUE}; border-radius: 10px; padding: 4px 16px; }}
.veredito {{ font-size: 1.6em; font-weight: 700; padding: 14px 18px; border-radius: 10px;
             margin-bottom: 8px; }}
.veredito.sim {{ background: {GREEN}; color: {BLACK}; }}
.veredito.nao {{ background: #2B2B2B; color: #FFFFFF; border-left: 8px solid #FF5C5C; }}
"""

HEADER_ART = f"""
<svg viewBox="0 0 220 160" role="img" aria-label="Antena de telecomunicações a emitir sinal"
     style="width:100%;max-width:220px;display:block;margin-left:auto">
  <rect width="220" height="160" rx="14" fill="{BLACK}"/>
  <g fill="none" stroke="{GREEN}" stroke-width="5" stroke-linecap="round">
    <path d="M86 52 a34 34 0 0 0 0 40"/><path d="M134 52 a34 34 0 0 1 0 40"/>
    <path d="M70 38 a56 56 0 0 0 0 68"/><path d="M150 38 a56 56 0 0 1 0 68"/>
  </g>
  <g stroke="{BLUE}" stroke-width="6" stroke-linecap="round" fill="none">
    <path d="M110 72 L84 146"/><path d="M110 72 L136 146"/>
    <path d="M95 115 L125 115"/><path d="M89 132 L131 132"/><path d="M98 98 L122 98"/>
  </g>
  <circle cx="110" cy="72" r="9" fill="{GREEN}"/>
</svg>"""

with gr.Blocks(title="Retenção de clientes — Telco") as demo:
    with gr.Row(equal_height=True):
        with gr.Column(scale=4):
            header = gr.Markdown(
        f"# Retenção de clientes — risco de churn\n"
        f"Modelo **{MODEL['name']}**. Holdout, clientes estabelecidos (tenure > 3): "
        f"{_metrics(MODEL['holdout_estabelecidos'])}; Churn Score IBM nos mesmos clientes: "
        f"{_metrics(MODEL['benchmark_holdout_estabelecidos'])}. "
        "Dados sintéticos IBM (Telco, Califórnia).\n\n"
        "ℹ️ Usamos este modelo e não o Churn Score da IBM porque dá probabilidades calibradas "
        "(Brier mais baixo), de que P(churn) × CLTV e a decisão de desconto precisam, e porque "
        "usa só variáveis conhecidas antes da saída.")
        with gr.Column(scale=1, min_width=160):
            gr.HTML(HEADER_ART)
    inputs = []
    with gr.Row():
        with gr.Column(scale=3):
            with gr.Accordion(_label("Principais"), open=True):
                with gr.Row():
                    inputs += [_component(c) for c in GROUPS["Principais"]]
            chart = gr.Plot(show_label=False, visible=False)   # aparece depois do cálculo
            recs = gr.Markdown(visible=False, elem_classes="recomendacoes")
            with gr.Accordion(_label("Restantes"), open=False):
                for group, cols in GROUPS.items():
                    if group == "Principais" or not cols:
                        continue
                    with gr.Accordion(_label(group), open=True):
                        with gr.Row():
                            inputs += [_component(c) for c in cols]
        with gr.Column(scale=2):
            gr.Markdown("### Decisão de desconto")
            discount = gr.Number(value=10, label="Desconto mensal ($)", minimum=0)
            months = gr.Number(value=6, label="Duração do desconto (meses)", minimum=0,
                               precision=0)
            with gr.Accordion(_label("Pressupostos"), open=False):
                cltv = gr.Number(value=round(MODEL["cltv_median"]), label="CLTV do cliente ($)",
                                 minimum=0, info="Por omissão, a mediana do treino")
                effectiveness = gr.Slider(0, 1, value=0.3, step=0.05,
                                          label="Eficácia assumida do desconto",
                                          info="% dos clientes em risco que ficam por causa dele")
            run = gr.Button("Calcular", variant="primary")
            risk = gr.Markdown()
            decision = gr.Markdown()
            gr.Markdown(NOTE, elem_classes="nota")
    factors = gr.Dataframe(label="Fatores deste cliente: quanto mudaria a P(churn) se cada "
                                 "variável tivesse o valor típico. Só aparecem as variáveis em "
                                 "que o cliente difere do típico, por isso podem não coincidir "
                                 "com as variáveis principais do modelo (associação, não causa)",
                           interactive=False)
    run.click(assess, inputs=[cltv, discount, months, effectiveness, *inputs],
              outputs=[risk, decision, factors, chart, recs])


if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
