# ==========================================
# HouseScope-PT
# Analise exploratoria das localizacoes
# Rodrigo Ventura
# ==========================================

import pandas as pd

# Carregar o dataset experimental
dados = pd.read_csv(
    "data/processed/anuncios_ml_compra_experimental.csv.gz"
)

print("\n======================================")
print("QUALIDADE DAS LOCALIZACOES")
print("======================================")

print("\nTotal de anuncios:", len(dados))

# 1. Valores em falta
print("\nVALORES EM FALTA")

for coluna in ["distrito", "municipio", "freguesia"]:
    print(
        coluna,
        ":",
        dados[coluna].isna().sum()
    )

# 2. Quantidade de categorias
print("\nCATEGORIAS DISTINTAS")

for coluna in ["distrito", "municipio", "freguesia"]:
    print(
        coluna,
        ":",
        dados[coluna].nunique()
    )

# 3. Municipios mais frequentes
print("\n20 MUNICIPIOS MAIS FREQUENTES")

print(
    dados["municipio"]
    .value_counts()
    .head(20)
    .to_string()
)

# 4. Distritos mais frequentes
print("\nDISTRITOS MAIS FREQUENTES")

print(
    dados["distrito"]
    .value_counts()
    .head(25)
    .to_string()
)

# 5. Municipios associados a varios distritos
print("\nMUNICIPIOS ASSOCIADOS A VARIOS DISTRITOS")

distritos_por_municipio = (
    dados.groupby("municipio")["distrito"]
    .nunique()
)

suspeitos = distritos_por_municipio[
    distritos_por_municipio > 1
]

print("Municipios suspeitos:", len(suspeitos))
print(suspeitos.sort_values(ascending=False).head(30))

# 6. Analisar especificamente Viseu
print("\nEXEMPLO: MUNICIPIO VISEU")

viseu = dados[
    (dados["distrito"] == "Viseu")
    & (dados["municipio"] == "Viseu")
]

print("Registos:", len(viseu))

print("\nFreguesias mais frequentes:")

print(
    viseu["freguesia"]
    .value_counts()
    .head(30)
    .to_string()
)

print("\nAnalise concluida!")