# ==========================================
# HouseScope-PT
# Impacto dos conflitos de localizacao
# nos erros do modelo de Machine Learning
# Rodrigo Ventura
# ==========================================

import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# 1. CARREGAR OS DADOS
# ==========================================

print("\nA carregar os dados...")

original = pd.read_csv(
    "data/external/habitacaopt_dataset_anuncios_complemento.csv.gz",
    usecols=[
        "id_anuncio",
        "distrito",
        "municipio",
        "freguesia"
    ]
)

resultados = pd.read_csv(
    "data/processed/ml/resultados_teste.csv.gz"
)

print("Registos de teste:", len(resultados))


# ==========================================
# 2. IDENTIFICAR IDs COM CONFLITOS
# ==========================================

localizacoes = original.groupby("id_anuncio").agg(
    distritos=("distrito", "nunique"),
    municipios=("municipio", "nunique"),
    freguesias=("freguesia", "nunique")
)

conflitos = (
    (localizacoes["distritos"] > 1)
    | (localizacoes["municipios"] > 1)
    | (localizacoes["freguesias"] > 1)
)

ids_conflituosos = set(
    localizacoes.index[conflitos]
)

resultados["conflito_localizacao"] = (
    resultados["id_anuncio"].isin(ids_conflituosos)
)

print(
    "Anuncios com historico de conflitos:",
    resultados["conflito_localizacao"].sum()
)


# ==========================================
# 3. FUNCAO PARA AVALIAR CADA GRUPO
# ==========================================

def avaliar(nome, dados):

    reais = dados["preco"]
    previstos = dados["previsao"]

    mae = mean_absolute_error(reais, previstos)

    rmse = np.sqrt(
        mean_squared_error(reais, previstos)
    )

    r2 = r2_score(reais, previstos)

    erro_percentual = (
        (reais - previstos).abs() / reais
    ) * 100

    print(f"\n{nome}")
    print("Registos:", len(dados))
    print("MAE:", round(mae, 2), "€")
    print("RMSE:", round(rmse, 2), "€")
    print("R²:", round(r2, 4))
    print(
        "Erro percentual mediano:",
        round(erro_percentual.median(), 2),
        "%"
    )


# ==========================================
# 4. AVALIAR OS GRUPOS
# ==========================================

avaliar(
    "TODOS OS ANUNCIOS",
    resultados
)

avaliar(
    "COM HISTORICO DE CONFLITOS",
    resultados[
        resultados["conflito_localizacao"]
    ]
)

avaliar(
    "SEM HISTORICO DE CONFLITOS",
    resultados[
        ~resultados["conflito_localizacao"]
    ]
)

print("\nAnalise concluida!")