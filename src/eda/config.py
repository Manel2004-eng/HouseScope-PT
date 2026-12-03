"""
HouseScope-PT - Configuração da análise exploratória (Ricardo Oliveira)

Caminhos e filtros usados na EDA e no dashboard, definidos num só sítio.
Os filtros de preço e área são os mesmos usados pelo Rodrigo
(src/analyze_price_evolution.py e dataset experimental de ML), para que
os resultados sejam comparáveis.
"""
from pathlib import Path

# ==========================================
# CAMINHOS
# ==========================================

# Raiz do projeto, calculada a partir da localização deste ficheiro
# (src/eda/config.py -> sobe dois níveis). Assim funciona a partir de
# scripts, do notebook ou do Streamlit.
RAIZ = Path(__file__).resolve().parents[2]

PASTA_PROCESSED = RAIZ / "data" / "processed"
FICHEIRO_COMPLEMENTO = PASTA_PROCESSED / "anuncios_processados_complemento.csv.gz"
FICHEIRO_COMPRA = PASTA_PROCESSED / "anuncios_ml_compra_experimental.csv.gz"
FICHEIRO_RESULTADOS_TESTE = PASTA_PROCESSED / "ml" / "resultados_teste.csv.gz"

FICHEIRO_MODELO = RAIZ / "models" / "hgb_modelo_final.joblib"

PASTA_FIGURAS = RAIZ / "reports" / "figures"
PASTA_TABELAS = RAIZ / "reports" / "tables"

# ==========================================
# FILTROS (iguais aos do Rodrigo)
# ==========================================

PRECO_MIN = 10_000        # €
PRECO_MAX = 10_000_000    # €
AREA_MIN = 10             # m²
AREA_MAX = 1_000          # m²

# ==========================================
# REGRAS DA ANÁLISE
# ==========================================

# Número mínimo de anúncios para um ano entrar nas análises temporais.
# Há anos com muito poucos anúncios (ex.: 2007 tem 9), cujas medianas
# não são representativas.
MIN_ANUNCIOS_ANO = 1_000

# Número mínimo de anúncios para um distrito/município entrar
# em rankings e comparações.
MIN_ANUNCIOS_GRUPO = 100

# Agrupamento dos tipos de habitação em três grupos para comparação.
# Rótulos considerados apartamento:
TIPOS_APARTAMENTO = {
    "apartamento",
    "duplex",
    "triplex",
    "penthouse",
    "loft",
    "estudio",
}

# Palavras que identificam uma moradia (inclui rótulos em ES/EN/FR
# presentes nos dados, como "vivienda" ou "detached house").
PALAVRAS_MORADIA = ("moradia", "casa", "vivienda", "house", "maison")

# Rótulos que contêm palavras de moradia mas descrevem um piso/andar
# de uma moradia, e por isso ficam em "outro".
PREFIXOS_ANDAR = ("andar", "piso", "apartment floor")