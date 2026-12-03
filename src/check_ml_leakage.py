# ==========================================
# HouseScope-PT
# Verificacao de possiveis duplicados
# Rodrigo Ventura
# ==========================================

import pandas as pd

# 1. Carregar os datasets
treino = pd.read_csv("data/processed/ml/treino.csv.gz")
validacao = pd.read_csv("data/processed/ml/validacao.csv.gz")
teste = pd.read_csv("data/processed/ml/teste.csv.gz")

print("Treino:", len(treino))
print("Validacao:", len(validacao))
print("Teste:", len(teste))

# 2. Caracteristicas utilizadas na comparacao
colunas = [
    "tipo_habitacao_normalizado",
    "area",
    "preco",
    "quartos",
    "distrito",
    "municipio",
    "freguesia"
]

# 3. Funcao para encontrar correspondencias exatas
def verificar_coincidencias(referencia, analisar, nome):
    assinaturas_ref = pd.util.hash_pandas_object(
        referencia[colunas], index=False
    )

    assinaturas_analisar = pd.util.hash_pandas_object(
        analisar[colunas], index=False
    )

    coincidencias = assinaturas_analisar.isin(assinaturas_ref)

    print(f"\n{nome}")
    print("Registos coincidentes:", coincidencias.sum())
    print(
        "Percentagem:",
        round(coincidencias.mean() * 100, 2),
        "%"
    )

    return coincidencias


# 4. Comparar os conjuntos
verificar_coincidencias(
    treino, validacao, "TREINO / VALIDACAO"
)

verificar_coincidencias(
    treino, teste, "TREINO / TESTE"
)

verificar_coincidencias(
    validacao, teste, "VALIDACAO / TESTE"
)

# 5. Comparar o teste com todos os dados de treino final
treino_final = pd.concat(
    [treino, validacao],
    ignore_index=True
)

verificar_coincidencias(
    treino_final, teste, "TREINO FINAL / TESTE"
)

print("\nVerificacao concluida!")