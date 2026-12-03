"""
HouseScope-PT - Dashboard interativo (Ricardo Oliveira)

Três páginas:
  1. Visão geral do mercado
  2. Exploração por período, distrito e tipo de imóvel
  3. Previsão de preços com o modelo do Rodrigo

Executar a partir da raiz do projeto:

    python -m streamlit run app/dashboard.py
"""
import sys
from pathlib import Path

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import dados_dashboard as dd  # noqa: E402

# ==========================================
# CONFIGURAÇÃO
# ==========================================

st.set_page_config(page_title="HouseScope-PT", page_icon="🏠", layout="wide")

AZUL, LARANJA, CINZA = "#257de0", "#f47230", "#9c9c9c"
CORES_TIPO = {"apartamento": AZUL, "moradia": LARANJA}
AVISO_PRECOS = ("Todos os valores são **preços pedidos em anúncios**, não preços de venda. "
                "Segundo a comparação com o INE (2022), os preços pedidos são tipicamente "
                "20% a 35% superiores aos de venda no mesmo município.")


GRELHA = "rgba(128, 128, 128, 0.25)"


def estilo(figura, eixo_x="numero", eixo_y="numero", passo_anos=1):
    """
    Estilo comum dos gráficos. As cores de fundo seguem o tema do Streamlit
    (claro ou escuro). Os números usam o formato português (1.234,5).
    Tipos de eixo: "numero", "ano", "log" ou "categoria".
    """
    # Legenda na horizontal, por cima do gráfico, para não tapar os dados
    figura.update_layout(separators=",.", margin={"l": 10, "r": 10, "t": 80, "b": 10},
                         legend={"orientation": "h", "yanchor": "bottom", "y": 1.02,
                                 "xanchor": "left", "x": 0, "title_text": ""})
    for eixo, tipo in [(figura.update_xaxes, eixo_x), (figura.update_yaxes, eixo_y)]:
        if tipo == "numero":
            eixo(tickformat=",.0f", gridcolor=GRELHA)
        elif tipo == "log":
            eixo(tickformat=",.0f", dtick=1, gridcolor=GRELHA)
        elif tipo == "ano":
            eixo(tickformat="d", dtick=passo_anos, showgrid=False)
        else:
            eixo(showgrid=False)
    return figura


@st.cache_data(show_spinner="A carregar os anúncios...")
def dados():
    return dd.carregar_dados()


@st.cache_resource(show_spinner="A carregar o modelo...")
def modelo():
    return dd.carregar_modelo()


@st.cache_data
def opcoes():
    return dd.opcoes_modelo(modelo())


@st.cache_data
def intervalo():
    return dd.intervalo_erro()


def mostrar_indicadores(ind: dict) -> None:
    colunas = st.columns(4)
    colunas[0].metric("Anúncios", dd.fmt_num(ind["n"]))
    if ind["n"] == 0:
        return
    colunas[1].metric("Preço mediano", f"{dd.fmt_num(ind['preco'])} €")
    colunas[2].metric("Preço mediano por m²", f"{dd.fmt_num(ind['preco_m2'])} €/m²")
    colunas[3].metric("Área mediana", f"{dd.fmt_num(ind['area'])} m²")


# ==========================================
# NAVEGAÇÃO
# ==========================================

st.sidebar.title("🏠 HouseScope-PT")
pagina = st.sidebar.radio("Página", ["Visão geral", "Exploração", "Previsão de preço"])
st.sidebar.divider()
st.sidebar.caption(
    "Projeto de Ciência de Dados — Universidade da Beira Interior.\n\n"
    "Dados: anúncios imobiliários históricos (compra, residencial) e INE."
)

anuncios = dados()


# ==========================================
# PÁGINA 1 — VISÃO GERAL
# ==========================================

if pagina == "Visão geral":
    st.title("Visão geral do mercado imobiliário")
    st.info(AVISO_PRECOS)

    recente = dd.filtrar(anuncios, dd.PERIODO_RECENTE, [], [])
    st.subheader(f"Indicadores de {dd.PERIODO_RECENTE[0]}–{dd.PERIODO_RECENTE[1]}")
    mostrar_indicadores(dd.indicadores(recente))

    coluna_a, coluna_b = st.columns(2)

    with coluna_a:
        volume = dd.por_ano(anuncios)
        volume["cobertura"] = np.where(volume["anuncios"] >= 1000, "≥ 1.000 anúncios", "< 1.000 anúncios")
        figura = px.bar(volume, x="ano", y="anuncios", color="cobertura", log_y=True,
                        color_discrete_map={"≥ 1.000 anúncios": AZUL, "< 1.000 anúncios": CINZA},
                        title="Anúncios por ano (escala logarítmica)",
                        labels={"ano": "Ano", "anuncios": "Anúncios"})
        st.plotly_chart(estilo(figura, eixo_x="ano", eixo_y="log", passo_anos=5))
        st.caption("Os anos com menos de 1.000 anúncios não são usados nas análises temporais.")

    with coluna_b:
        distribuicao = recente.assign(log_preco_m2=np.log10(recente["preco_m2"]))
        figura = px.histogram(distribuicao, x="log_preco_m2", nbins=60, color_discrete_sequence=[AZUL],
                              title=f"Distribuição do preço por m² ({dd.PERIODO_RECENTE[0]}–{dd.PERIODO_RECENTE[1]})",
                              labels={"log_preco_m2": "Preço por m² (€/m², escala logarítmica)"})
        marcas = [100, 300, 1000, 3000, 10000]
        figura.update_xaxes(tickvals=np.log10(marcas), ticktext=[dd.fmt_num(m) for m in marcas])
        figura.update_yaxes(title="Anúncios")
        st.plotly_chart(estilo(figura, eixo_x="categoria"))

    st.subheader("Apartamentos e moradias")
    for tipo in ["apartamento", "moradia"]:
        ind = dd.indicadores(recente[recente["grupo_tipo"] == tipo])
        st.markdown(f"**{tipo.capitalize()}s**")
        sub = st.columns(4)
        sub[0].metric("Anúncios", dd.fmt_num(ind["n"]))
        sub[1].metric("Preço mediano", f"{dd.fmt_num(ind['preco'])} €")
        sub[2].metric("Preço mediano por m²", f"{dd.fmt_num(ind['preco_m2'])} €/m²")
        sub[3].metric("Área mediana", f"{dd.fmt_num(ind['area'])} m²")


# ==========================================
# PÁGINA 2 — EXPLORAÇÃO
# ==========================================

elif pagina == "Exploração":
    st.title("Exploração por período, distrito e tipo de imóvel")
    st.info(AVISO_PRECOS)

    filtro_a, filtro_b, filtro_c = st.columns([1.2, 2, 1.2])
    anos = filtro_a.slider("Período", dd.ANO_MIN, dd.ANO_MAX, dd.PERIODO_RECENTE)
    distritos = filtro_b.multiselect("Distritos", sorted(anuncios["distrito"].unique()),
                                     placeholder="Todos os distritos")
    tipos = filtro_c.multiselect("Tipo de imóvel", ["apartamento", "moradia", "outro"],
                                 default=["apartamento", "moradia"])

    selecao = dd.filtrar(anuncios, anos, distritos, tipos)
    mostrar_indicadores(dd.indicadores(selecao))

    if len(selecao) < 100:
        st.warning("Há menos de 100 anúncios com estes filtros. Os resultados não são fiáveis.")
        st.stop()

    coluna_a, coluna_b = st.columns(2)

    with coluna_a:
        tabela = dd.por_distrito(selecao)
        figura = px.bar(tabela, x="preco_m2_mediano", y="distrito", orientation="h",
                        color_discrete_sequence=[AZUL],
                        hover_data={"anuncios": ":,.0f", "preco_mediano": ":,.0f"},
                        title="Preço mediano por m², por distrito",
                        labels={"preco_m2_mediano": "€/m² mediano", "distrito": "",
                                "anuncios": "Anúncios", "preco_mediano": "Preço mediano (€)"})
        figura.update_layout(height=max(300, 28 * len(tabela) + 100))
        st.plotly_chart(estilo(figura, eixo_y="categoria"))
        st.caption("Só se mostram distritos com pelo menos 100 anúncios.")

    with coluna_b:
        tabela = dd.evolucao_por_tipo(selecao)
        if tabela["ano"].nunique() < 2:
            st.info("Escolha um período com pelo menos dois anos para ver a evolução.")
        else:
            figura = px.line(tabela, x="ano", y="preco_m2_mediano", color="grupo_tipo", markers=True,
                             color_discrete_map=CORES_TIPO, hover_data={"anuncios": ":,.0f"},
                             title="Evolução do preço mediano por m²",
                             labels={"ano": "Ano", "preco_m2_mediano": "€/m² mediano",
                                     "grupo_tipo": "Tipo", "anuncios": "Anúncios"})
            figura.for_each_trace(lambda t: t.update(name=t.name.capitalize()))
            st.plotly_chart(estilo(figura, eixo_x="ano"))
            st.caption("Só se mostram anos com pelo menos 100 anúncios de cada tipo.")

    # Boxplots pré-calculados: caixa Q1–Q3 e bigodes P5–P95, como na EDA
    resumo = dd.resumo_tipologia(selecao)
    if not resumo.empty:
        figura = go.Figure()
        for tipo, cor in CORES_TIPO.items():
            parte = resumo[resumo["grupo_tipo"] == tipo]
            if parte.empty:
                continue
            figura.add_trace(go.Box(
                x=parte["tipologia"], q1=parte["q1"], median=parte["mediana"], q3=parte["q3"],
                lowerfence=parte["p5"], upperfence=parte["p95"],
                name=tipo.capitalize(), marker_color=cor, fillcolor=cor, line={"color": cor},
            ))
        figura.update_layout(boxmode="group", title="Preço pedido por tipologia",
                             xaxis_title="Tipologia", yaxis_title="Preço (€, escala logarítmica)")
        figura.update_yaxes(type="log")
        st.plotly_chart(estilo(figura, eixo_x="categoria", eixo_y="log"))
        st.caption("Caixas do 1.º ao 3.º quartil; linhas do percentil 5 ao 95. "
                   "Só se mostram tipologias com pelo menos 100 anúncios.")


# ==========================================
# PÁGINA 3 — PREVISÃO
# ==========================================

else:
    st.title("Previsão do preço pedido")
    st.warning(
        "**Protótipo académico.** O modelo (Histogram Gradient Boosting, treinado pelo Rodrigo Ventura) "
        "estima o **preço pedido num anúncio**, não o valor de mercado nem o preço de venda. "
        "No teste com anúncios de 2023, o erro percentual mediano foi de **30%**."
    )

    opc = opcoes()

    # Distrito e município ficam fora do formulário, para a lista de municípios
    # se atualizar assim que o distrito muda
    coluna_a, coluna_b = st.columns(2)
    distrito = coluna_a.selectbox("Distrito", opc["distritos"], index=opc["distritos"].index("Porto"))
    municipio = coluna_b.selectbox("Município", opc["municipios_por_distrito"].get(distrito, [distrito]))

    with st.form("formulario_previsao"):
        coluna_a, coluna_b, coluna_c = st.columns(3)
        tipo = coluna_a.selectbox("Tipo de imóvel", opc["tipos"])
        area = coluna_a.number_input("Área (m²)", min_value=10, max_value=1000, value=100, step=5)
        quartos = coluna_b.number_input("Número de quartos", min_value=0, max_value=10, value=2, step=1)
        ano = coluna_b.selectbox("Ano do anúncio", list(range(2012, dd.ULTIMO_ANO_MODELO + 1))[::-1])
        mes = coluna_c.selectbox("Mês do anúncio", list(range(1, 13)), index=5)
        submetido = st.form_submit_button("Estimar preço", type="primary")

    if submetido:
        preco = dd.prever(modelo(), area, quartos, ano, mes, tipo, distrito, municipio)
        baixo, alto = intervalo()

        st.subheader("Resultado")
        colunas = st.columns(3)
        colunas[0].metric("Preço pedido estimado", f"{dd.fmt_num(preco)} €")
        colunas[1].metric("Por m²", f"{dd.fmt_num(preco / area)} €/m²")
        colunas[2].metric("Intervalo indicativo",
                          f"{dd.fmt_num(preco * baixo / 1000)}–{dd.fmt_num(preco * alto / 1000)} mil €")

        st.caption(
            f"Intervalo indicativo: no teste de 2023, metade dos preços reais ficou entre "
            f"{dd.fmt_num(baixo * 100)}% e {dd.fmt_num(alto * 100)}% do valor previsto."
        )

        # Comparação com os anúncios reais do mesmo distrito e ano
        referencia = anuncios[(anuncios["distrito"] == distrito) & (anuncios["ano"] == ano)]
        if len(referencia) >= 100:
            st.info(
                f"Referência: em {ano}, o preço mediano pedido no distrito de {distrito} foi de "
                f"**{dd.fmt_num(referencia['preco_m2'].median())} €/m²** "
                f"({dd.fmt_num(len(referencia))} anúncios)."
            )

        avisos = []
        if municipio in opc["municipios_infrequentes"]:
            avisos.append(f"**{municipio}** tem poucos anúncios nos dados de treino; o modelo trata-o "
                          "como uma categoria genérica, por isso a estimativa reflete sobretudo o distrito.")
        if municipio == distrito:
            avisos.append(f"Nos dados, o município **{distrito}** inclui muitos anúncios de outros municípios "
                          "do mesmo distrito (problema de localização documentado na EDA).")
        for aviso in avisos:
            st.warning(aviso)

    with st.expander("Como funciona o modelo"):
        st.markdown(
            "- **Variáveis:** área, quartos, ano, mês, tipo de habitação, distrito e município.\n"
            "- **Treino:** anúncios residenciais de compra até 2022 (treino + validação).\n"
            f"- **Anos:** o modelo não extrapola tendências, por isso só se pode escolher até {dd.ULTIMO_ANO_MODELO}.\n"
            "- **Desempenho no teste (2023):** MAE de 172.654 €, R² de 0,545 e erro percentual mediano de 30%.\n"
            "- O modelo foi carregado de `models/hgb_modelo_final.joblib`, sem ser treinado de novo."
        )
