# ==========================================
# HouseScope-PT
# Investigacao de conflitos de localizacao
# Rodrigo Ventura
# ==========================================

import pandas as pd

print("\nA carregar o dataset original...")

dados = pd.read_csv(
    "data/external/habitacaopt_dataset_anuncios_complemento.csv.gz",
    usecols=[
        "id_anuncio",
        "data",
        "distrito",
        "municipio",
        "freguesia"
    ]
)

# Remover repeticoes completamente iguais
dados = dados.drop_duplicates()

print("Registos analisados:", len(dados))

# Contar localizacoes diferentes por identificador
localizacoes = dados.groupby("id_anuncio").agg(
    distritos=("distrito", "nunique"),
    municipios=("municipio", "nunique"),
    freguesias=("freguesia", "nunique")
)

# Identificar conflitos
conflitos_distrito = localizacoes["distritos"] > 1
conflitos_municipio = localizacoes["municipios"] > 1
conflitos_freguesia = localizacoes["freguesias"] > 1

conflitos_qualquer = (
    conflitos_distrito
    | conflitos_municipio
    | conflitos_freguesia
)

print("\n======================================")
print("CONFLITOS DE LOCALIZACAO")
print("======================================")

print("Identificadores distintos:", len(localizacoes))

print(
    "IDs associados a varios distritos:",
    conflitos_distrito.sum()
)

print(
    "IDs associados a varios municipios:",
    conflitos_municipio.sum()
)

print(
    "IDs associados a varias freguesias:",
    conflitos_freguesia.sum()
)

print(
    "IDs com pelo menos um conflito:",
    conflitos_qualquer.sum()
)

print(
    "Percentagem de IDs com conflitos:",
    round(conflitos_qualquer.mean() * 100, 2),
    "%"
)

# Mostrar exemplos de identificadores
# associados a mais de um distrito
ids_exemplo = localizacoes[
    conflitos_distrito
].head(5).index

print("\n======================================")
print("EXEMPLOS DE CONFLITOS ENTRE DISTRITOS")
print("======================================")

exemplos = dados[
    dados["id_anuncio"].isin(ids_exemplo)
]

print(
    exemplos[
        [
            "id_anuncio",
            "data",
            "distrito",
            "municipio",
            "freguesia"
        ]
    ]
    .sort_values(["id_anuncio", "data"])
    .drop_duplicates()
    .head(30)
    .to_string(index=False)
)

print("\nInvestigacao concluida!")