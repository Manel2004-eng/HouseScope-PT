"""
HouseScope-PT - Carregamento e preparação dos dados para a EDA (Ricardo Oliveira)

Funções reutilizadas pelo notebook de análise exploratória e pelo dashboard.
Não repete o pré-processamento do Rodrigo: apenas lê os datasets já
processados e acrescenta colunas auxiliares para a análise.

Teste rápido (a partir da raiz do projeto):

    python src/eda/load_data.py
"""
import sys
from pathlib import Path

import pandas as pd

# Permite "import config" quando o ficheiro é executado diretamente
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config  # noqa: E402


# ==========================================
# FUNÇÕES AUXILIARES
# ==========================================

def agrupar_tipo(tipo: str) -> str:
    """Agrupa o tipo de habitação normalizado em apartamento, moradia ou outro."""
    if not isinstance(tipo, str):
        return "outro"

    tipo = tipo.strip().lower()

    if tipo in config.TIPOS_APARTAMENTO:
        return "apartamento"

    if tipo.startswith(config.PREFIXOS_ANDAR):
        return "outro"

    if any(palavra in tipo for palavra in config.PALAVRAS_MORADIA):
        return "moradia"

    return "outro"


def anos_com_volume(dados: pd.DataFrame, minimo: int = config.MIN_ANUNCIOS_ANO) -> list[int]:
    """Devolve os anos com pelo menos `minimo` anúncios."""
    contagem = dados["ano"].value_counts()
    return sorted(contagem[contagem >= minimo].index.tolist())


# ==========================================
# CARREGAMENTO DOS DATASETS
# ==========================================

def carregar_compra() -> pd.DataFrame:
    """
    Carrega o dataset de anúncios residenciais de compra preparado pelo Rodrigo
    (anuncios_ml_compra_experimental.csv.gz) e acrescenta colunas para a EDA.

    Este dataset já tem os filtros aplicados (compra, residencial, preço entre
    10 mil € e 10 M €, área entre 10 e 1000 m², um registo por anúncio).
    """
    dados = pd.read_csv(config.FICHEIRO_COMPRA, low_memory=False)

    dados["data"] = pd.to_datetime(dados["data"], errors="coerce")

    # Preço por m² recalculado a partir do preço e da área
    dados["preco_m2"] = dados["preco"] / dados["area"]

    # Tipo agrupado: apartamento / moradia / outro
    dados["grupo_tipo"] = dados["tipo_habitacao_normalizado"].map(agrupar_tipo)

    # Indicador do problema de localização identificado na EDA:
    # o município registado é igual ao nome do distrito
    dados["municipio_igual_distrito"] = dados["municipio"] == dados["distrito"]

    # Confirmação de que os filtros do Rodrigo estão aplicados
    assert dados["preco"].between(config.PRECO_MIN, config.PRECO_MAX).all()
    assert dados["area"].between(config.AREA_MIN, config.AREA_MAX).all()

    return dados


def carregar_complemento(colunas: list[str] | None = None) -> pd.DataFrame:
    """
    Carrega o dataset processado completo (todas as operações e categorias).
    Usado para a visão geral e a análise de qualidade dos dados.

    `colunas` permite ler só as colunas necessárias, para poupar memória.
    """
    return pd.read_csv(config.FICHEIRO_COMPLEMENTO, usecols=colunas, low_memory=False)


# ==========================================
# TESTE RÁPIDO
# ==========================================

if __name__ == "__main__":
    compra = carregar_compra()

    print("Dataset de compra:", compra.shape)
    print("\nAnúncios por grupo de tipo:")
    print(compra["grupo_tipo"].value_counts().to_string())

    print("\nAnos com pelo menos", config.MIN_ANUNCIOS_ANO, "anúncios:")
    print(anos_com_volume(compra))

    print("\nPreço por m² (mediana): {:.0f} €/m²".format(compra["preco_m2"].median()))

    complemento = carregar_complemento(["id_anuncio", "ano", "tipo_venda"])
    print("\nDataset completo:", complemento.shape)