# ==========================================
# HouseScope-PT
# Verificar localizacoes no dataset original
# Rodrigo Ventura
# ==========================================

import pandas as pd

# 1. Carregar os dados originais
print("A carregar o dataset original...")

original = pd.read_csv(
    "data/external/habitacaopt_dataset_anuncios_complemento.csv.gz",
    usecols=[
        "id_anuncio",
        "distrito",
        "municipio",
        "freguesia"
    ]
)

# 2. Carregar os dados utilizados no ML
print("A carregar o dataset de ML...")

ml = pd.read_csv(
    "data/processed/anuncios_ml_compra_experimental.csv.gz"
)

# 3. Escolher exemplos suspeitos
ids_exemplo = [
    1092024,
    1235772
]

# 4. Consultar os dados originais
print("\n======================================")
print("LOCALIZACOES NO DATASET ORIGINAL")
print("======================================")

exemplos_original = original[
    original["id_anuncio"].isin(ids_exemplo)
]

print(
    exemplos_original
    .drop_duplicates()
    .to_string(index=False)
)

# 5. Consultar os dados preparados para ML
print("\n======================================")
print("LOCALIZACOES NO DATASET ML")
print("======================================")

exemplos_ml = ml[
    ml["id_anuncio"].isin(ids_exemplo)
]

print(
    exemplos_ml[
        [
            "id_anuncio",
            "distrito",
            "municipio",
            "freguesia"
        ]
    ].to_string(index=False)
)

print("\nVerificacao concluida!")