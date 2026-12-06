---
title: Simulador de retenção de clientes
emoji: 📉
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Risco de churn e decisão de desconto (EDSB 2026)
---

# Simulador de retenção de clientes

App do projeto Telco Customer Churn (EDSB 2026, NOVA IMS).

Preencher as variáveis do cliente (por omissão, os valores típicos do treino) e obter a P(churn), se o cliente é sinalizado como risco de churn (limiar de F1 máximo), os fatores deste cliente, a recomendação de desconto e o desconto mensal máximo que compensa.

Os clientes com tenure ≤ 3 não entram na prioridade de contacto. No treino, todos os clientes com tão poucos meses saíram por causa da forma como os estados foram registados, por isso a P(churn) deles é uma extrapolação.

**Desconto:** oferecer se P(churn) × eficácia × CLTV > desconto mensal × meses. A eficácia é um pressuposto: o modelo prevê o risco de saída, não o efeito do desconto.

O modelo vem do Model repo indicado em `MODEL_REPO`; o *model card* desse repositório tem os dados, as métricas e as limitações. Código: <https://github.com/j3grave/EDSB26_G1/tree/main/telco-churn-retention>.

Esta pasta é publicada pelo `deploy-hf.yml` depois de a pipeline e os testes passarem; o pacote `telco_churn` é copiado de `src/` no deploy.
