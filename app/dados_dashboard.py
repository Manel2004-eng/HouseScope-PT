"""
HouseScope-PT - Lógica de dados do dashboard (Ricardo Oliveira)

Funções de preparação de dados e de previsão usadas pelo dashboard
(app/dashboard.py). Não dependem do Streamlit, por isso podem ser
testadas separadamente:

    python app/dados_dashboard.py

Reutiliza o carregamento da EDA (src/eda/load_data.py) e o modelo
treinado pelo Rodrigo (models/hgb_modelo_final.joblib), sem treinar
nenhum modelo novo.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src" / "eda"))

import config  # noqa: E402
from load_data import carregar_compra  # noqa: E402

# Período usado por defeito nas comparações (o mesmo da EDA)
ANO_MIN, ANO_MAX = 2012, 2023
PERIODO_RECENTE = (2020, 2023)

# Último ano dos dados de treino do modelo final (treino + validação)
ULTIMO_ANO_MODELO = 2022

TIPOS_PRINCIPAIS = [
    "apartamento", "moradia", "moradia isolada", "moradia geminada",
    "moradia em banda", "duplex", "penthouse", "habitação",
]


# ==========================================
# FORMATAÇÃO
# ==========================================

def fmt_num(valor: float, casas: int = 0) -> str:
    """Formata um número à portuguesa (1.234,5)."""
    texto = f"{valor:,.{casas}f}"
    return texto.replace(",", "X").replace(".", ",").replace("X", ".")


def nome_tipologia(quartos: float) -> str | None:
    if pd.isna(quartos):
        return None
    quartos = int(quartos)
    return f"T{quartos}" if quartos < 5 else "T5+"


# ==========================================
# DADOS DOS ANÚNCIOS
# ==========================================

def carregar_dados() -> pd.DataFrame:
    """Anúncios de compra com as colunas auxiliares usadas no dashboard."""
    dados = carregar_compra()
    dados["tipologia"] = dados["quartos"].map(nome_tipologia)
    return dados


def filtrar(dados: pd.DataFrame, anos: tuple[int, int], distritos: list[str],
            tipos: list[str]) -> pd.DataFrame:
    """Aplica os filtros escolhidos pelo utilizador."""
    mascara = dados["ano"].between(anos[0], anos[1])
    if distritos:
        mascara &= dados["distrito"].isin(distritos)
    if tipos:
        mascara &= dados["grupo_tipo"].isin(tipos)
    return dados[mascara]


def indicadores(dados: pd.DataFrame) -> dict:
    """Indicadores-resumo de um conjunto de anúncios."""
    if dados.empty:
        return {"n": 0, "preco": None, "preco_m2": None, "area": None}
    return {
        "n": len(dados),
        "preco": dados["preco"].median(),
        "preco_m2": dados["preco_m2"].median(),
        "area": dados["area"].median(),
    }


def por_ano(dados: pd.DataFrame) -> pd.DataFrame:
    """Número de anúncios por ano."""
    return dados.groupby("ano").size().rename("anuncios").reset_index()


def por_distrito(dados: pd.DataFrame, minimo: int = config.MIN_ANUNCIOS_GRUPO) -> pd.DataFrame:
    """Preço mediano por m² por distrito, só para distritos com anúncios suficientes."""
    tabela = (dados.groupby("distrito")
              .agg(anuncios=("preco", "size"),
                   preco_m2_mediano=("preco_m2", "median"),
                   preco_mediano=("preco", "median"))
              .reset_index())
    return tabela[tabela["anuncios"] >= minimo].sort_values("preco_m2_mediano")


def evolucao_por_tipo(dados: pd.DataFrame, minimo: int = config.MIN_ANUNCIOS_GRUPO) -> pd.DataFrame:
    """Preço mediano por m² por ano e tipo de imóvel (apartamento/moradia)."""
    tabela = (dados[dados["grupo_tipo"] != "outro"]
              .groupby(["ano", "grupo_tipo"])
              .agg(anuncios=("preco", "size"), preco_m2_mediano=("preco_m2", "median"))
              .reset_index())
    return tabela[tabela["anuncios"] >= minimo]


def por_tipologia(dados: pd.DataFrame, minimo: int = config.MIN_ANUNCIOS_GRUPO) -> pd.DataFrame:
    """Anúncios das tipologias (e tipos) com volume suficiente, para os boxplots."""
    base = dados.dropna(subset=["tipologia"])
    base = base[base["grupo_tipo"] != "outro"]
    contagem = base.groupby(["tipologia", "grupo_tipo"])["preco"].transform("size")
    return base[contagem >= minimo]


def resumo_tipologia(dados: pd.DataFrame, minimo: int = config.MIN_ANUNCIOS_GRUPO) -> pd.DataFrame:
    """
    Estatísticas do preço por tipologia e tipo, para boxplots pré-calculados:
    caixa do 1.º ao 3.º quartil e bigodes do percentil 5 ao 95 (como na EDA).
    """
    base = por_tipologia(dados, minimo)
    tabela = (base.groupby(["tipologia", "grupo_tipo"])["preco"]
              .quantile([0.05, 0.25, 0.5, 0.75, 0.95])
              .unstack()
              .rename(columns={0.05: "p5", 0.25: "q1", 0.5: "mediana", 0.75: "q3", 0.95: "p95"})
              .reset_index())
    tabela["ordem"] = tabela["tipologia"].str[1].astype(int)
    return tabela.sort_values("ordem")


# ==========================================
# MODELO DE PREVISÃO (do Rodrigo)
# ==========================================

def carregar_modelo():
    """Carrega o modelo final treinado pelo Rodrigo."""
    return joblib.load(config.FICHEIRO_MODELO)


def opcoes_modelo(modelo) -> dict:
    """
    Opções válidas para o formulário de previsão, tiradas do próprio modelo:
    distritos e municípios conhecidos, e municípios que o modelo trata como
    'infrequentes' (agrupados numa categoria genérica).
    """
    codificador = modelo.named_steps["preprocessamento"].named_transformers_["categoricas"]
    tipos, distritos, municipios = (list(c) for c in codificador.categories_)
    infrequentes_municipio = codificador.infrequent_categories_[2]
    infrequentes = set(infrequentes_municipio) if infrequentes_municipio is not None else set()

    # Municípios de cada distrito, ordenados pelo número de anúncios de treino
    treino = pd.concat([
        pd.read_csv(config.PASTA_PROCESSED / "ml" / "treino.csv.gz", usecols=["distrito", "municipio"]),
        pd.read_csv(config.PASTA_PROCESSED / "ml" / "validacao.csv.gz", usecols=["distrito", "municipio"]),
    ])
    contagem = treino.groupby(["distrito", "municipio"]).size().reset_index(name="n")
    municipios_por_distrito = {
        distrito: grupo.sort_values("n", ascending=False)["municipio"].tolist()
        for distrito, grupo in contagem.groupby("distrito")
    }

    return {
        "distritos": sorted(distritos),
        "municipios_por_distrito": municipios_por_distrito,
        "tipos": [t for t in TIPOS_PRINCIPAIS if t in tipos],
        "municipios_infrequentes": infrequentes,
    }


def intervalo_erro() -> tuple[float, float]:
    """
    Intervalo indicativo a partir dos erros no conjunto de teste (2023):
    em metade dos anúncios de teste, o preço real ficou entre estes
    múltiplos da previsão (percentis 25 e 75 do rácio real/previsto).
    """
    resultados = pd.read_csv(config.FICHEIRO_RESULTADOS_TESTE, usecols=["preco", "previsao"])
    racio = resultados["preco"] / resultados["previsao"]
    return racio.quantile(0.25), racio.quantile(0.75)


def prever(modelo, area: float, quartos: int, ano: int, mes: int,
           tipo: str, distrito: str, municipio: str) -> float:
    """Previsão do preço pedido, no mesmo formato que src/predict_price.py."""
    imovel = pd.DataFrame([{
        "area": area,
        "quartos": quartos,
        "ano": ano,
        "mes": mes,
        "tipo_habitacao_normalizado": tipo,
        "distrito": distrito,
        "municipio": municipio,
    }])
    return float(modelo.predict(imovel)[0])


# ==========================================
# TESTE RÁPIDO
# ==========================================

if __name__ == "__main__":
    dados = carregar_dados()
    recente = filtrar(dados, PERIODO_RECENTE, [], [])
    print("Indicadores 2020–2023:", {k: (fmt_num(v) if v else v) for k, v in indicadores(recente).items()})
    print("\nDistritos (2020–2023):")
    print(por_distrito(recente).tail(5).to_string(index=False))

    modelo = carregar_modelo()
    opcoes = opcoes_modelo(modelo)
    print(f"\nDistritos no modelo: {len(opcoes['distritos'])}; tipos: {opcoes['tipos']}")
    print("Municípios de Lisboa (primeiros 5):", opcoes["municipios_por_distrito"]["Lisboa"][:5])

    baixo, alto = intervalo_erro()
    preco = prever(modelo, 100, 2, 2022, 6, "apartamento", "Porto", "Porto")
    print(f"\nExemplo (apartamento T2, 100 m², Porto, 2022): {fmt_num(preco)} €")
    print(f"Intervalo indicativo: {fmt_num(preco * baixo)} € a {fmt_num(preco * alto)} €")
