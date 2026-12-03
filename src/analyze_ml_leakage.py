# ==========================================
# HouseScope-PT
# Analise de coincidencias e erros do modelo
# Rodrigo Ventura
# ==========================================

import pandas as pd
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Carregar os dados

treino = pd.read_csv("data/processed/ml/treino.csv.gz")
validacao = pd.read_csv("data/processed/ml/validacao.csv.gz")
teste = pd.read_csv("data/processed/ml/teste.csv.gz")

resultados = pd.read_csv(
    "data/processed/ml/resultados_teste.csv.gz"
)

# 2. Definir o treino final

treino_final = pd.concat(
    [treino, validacao],
    ignore_index=True
)

colunas = [
    "tipo_habitacao_normalizado",
    "area",
    "quartos",
    "distrito",
    "municipio",
    "freguesia"
]

# 3. Identificar coincidencias

assinaturas_treino = pd.util.hash_pandas_object(
    treino_final[colunas],
    index=False
)

assinaturas_teste = pd.util.hash_pandas_object(
    teste[colunas],
    index=False
)

coincidencias = assinaturas_teste.isin(
    assinaturas_treino
).to_numpy()

# 4. Consultar as colunas disponíveis
print("\nColunas do ficheiro de resultados:")
print(resultados.columns.tolist())

# 5. Confirmar alinhamento dos dados
print("\nRegistos do teste:", len(teste))
print("Registos dos resultados:", len(resultados))

assert len(teste) == len(resultados), (
    "O número de registos não coincide."
)

# 6. Identificar os nomes das colunas
# Ajustar caso o ficheiro utilize outros nomes.

coluna_real = "preco"
coluna_prevista = "previsao"

if coluna_prevista not in resultados.columns:
    print("\nERRO: A coluna 'previsao' nao existe.")
    print("Verifica os nomes apresentados acima.")
    raise SystemExit(1)

# Garantir que as previsões estão na mesma ordem
if "id_anuncio" not in resultados.columns:
    raise ValueError(
        "O ficheiro de resultados nao contem id_anuncio."
    )

assert (
    teste["id_anuncio"].astype(str).to_numpy()
    == resultados["id_anuncio"].astype(str).to_numpy()
).all(), "A ordem dos anuncios nao coincide."

# 7. Calcular métricas por grupo

def avaliar_grupo(nome, mascara):

    reais = resultados.loc[mascara, coluna_real]
    previstos = resultados.loc[mascara, coluna_prevista]

    if len(reais) < 2:
        print(f"\n{nome}: dados insuficientes")
        return

    mae = mean_absolute_error(reais, previstos)

    rmse = np.sqrt(
        mean_squared_error(reais, previstos)
    )

    r2 = r2_score(reais, previstos)

    erro_percentual = (
        (reais - previstos).abs() / reais
    ) * 100

    print(f"\n{nome}")
    print("Registos:", len(reais))
    print("MAE:", round(mae, 2), "€")
    print("RMSE:", round(rmse, 2), "€")
    print("R²:", round(r2, 4))
    print(
        "Erro percentual mediano:",
        round(erro_percentual.median(), 2),
        "%"
    )


# 8. Apresentar os resultados

avaliar_grupo(
    "TODOS OS ANUNCIOS",
    np.ones(len(teste), dtype=bool)
)

avaliar_grupo(
    "ANUNCIOS COM COINCIDENCIAS",
    coincidencias
)

avaliar_grupo(
    "ANUNCIOS SEM COINCIDENCIAS",
    ~coincidencias
)

print("\nAnalise concluida!")