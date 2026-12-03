# ==========================================
# HouseScope-PT
# Analise de coincidencias sem considerar preco
# Rodrigo Ventura
# ==========================================

import pandas as pd

# 1. Carregar os datasets
treino = pd.read_csv("data/processed/ml/treino.csv.gz")
validacao = pd.read_csv("data/processed/ml/validacao.csv.gz")
teste = pd.read_csv("data/processed/ml/teste.csv.gz")

print("\n======================================")
print("DATASETS")
print("======================================")

print("Treino:", len(treino))
print("Validacao:", len(validacao))
print("Teste:", len(teste))

# 2. Definir caracteristicas sem o preco
colunas = [
    "tipo_habitacao_normalizado",
    "area",
    "quartos",
    "distrito",
    "municipio",
    "freguesia"
]

# 3. Funcao para verificar coincidencias
def verificar_coincidencias(referencia, analisar, nome):

    # Criar assinaturas das caracteristicas
    assinaturas_ref = pd.util.hash_pandas_object(
        referencia[colunas],
        index=False
    )

    assinaturas_analisar = pd.util.hash_pandas_object(
        analisar[colunas],
        index=False
    )

    # Identificar correspondencias
    coincidencias = assinaturas_analisar.isin(
        assinaturas_ref
    )

    quantidade = int(coincidencias.sum())

    percentagem = (
        quantidade / len(analisar) * 100
        if len(analisar) > 0 else 0
    )

    print(f"\n{nome}")
    print("Registos coincidentes:", quantidade)
    print("Percentagem:", round(percentagem, 2), "%")

    return coincidencias


# 4. Comparar treino e validacao
verificar_coincidencias(
    treino,
    validacao,
    "TREINO / VALIDACAO"
)

# 5. Comparar treino e teste
verificar_coincidencias(
    treino,
    teste,
    "TREINO / TESTE"
)

# 6. Comparar validacao e teste
verificar_coincidencias(
    validacao,
    teste,
    "VALIDACAO / TESTE"
)

# 7. Comparar treino final com teste
treino_final = pd.concat(
    [treino, validacao],
    ignore_index=True
)

coincidencias_finais = verificar_coincidencias(
    treino_final,
    teste,
    "TREINO FINAL / TESTE"
)

# 8. Mostrar exemplos
print("\n======================================")
print("EXEMPLOS DE COINCIDENCIAS")
print("======================================")

exemplos = teste.loc[
    coincidencias_finais,
    ["id_anuncio", "data", "preco"] + colunas
]

print(exemplos.head(10).to_string(index=False))

print("\nVerificacao concluida!")