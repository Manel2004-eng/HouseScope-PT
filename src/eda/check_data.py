"""
HouseScope-PT - Verificação dos datasets processados (Ricardo Oliveira)

Confirma que os ficheiros recebidos do Rodrigo existem, conta as linhas
e mostra as colunas. Executar a partir da raiz do projeto:

    python src/eda/check_data.py
"""
from pathlib import Path

import pandas as pd

BASE = Path("data/processed")

# Número de registos esperado, segundo a documentação do Rodrigo
FICHEIROS = {
    "anuncios_processados_complemento.csv.gz": 1_363_086,
    "anuncios_ml_compra_experimental.csv.gz": 467_544,
    "ml/treino.csv.gz": 343_197,
    "ml/validacao.csv.gz": 99_170,
    "ml/teste.csv.gz": 25_177,
    "ml/resultados_teste.csv.gz": 25_177,
}


def contar_linhas(caminho: Path) -> int:
    """Conta as linhas por blocos, para não esgotar a memória."""
    total = 0
    for bloco in pd.read_csv(caminho, chunksize=200_000, low_memory=False):
        total += len(bloco)
    return total


def main() -> None:
    print(f"Pasta base: {BASE.resolve()}\n")

    for nome, esperado in FICHEIROS.items():
        caminho = BASE / nome
        print("=" * 70)
        print(nome)

        if not caminho.exists():
            print("  [ERRO] Ficheiro não encontrado")
            continue

        tamanho_mb = caminho.stat().st_size / 1024**2
        amostra = pd.read_csv(caminho, nrows=5, low_memory=False)
        n = contar_linhas(caminho)
        estado = "OK" if n == esperado else "DIFERENTE DO ESPERADO"

        print(f"  Tamanho: {tamanho_mb:.1f} MB")
        print(f"  Linhas:  {n:,} (esperado {esperado:,}) -> {estado}")
        print(f"  Colunas ({len(amostra.columns)}):")
        for coluna in amostra.columns:
            print(f"    - {coluna} ({amostra[coluna].dtype})")

    print("=" * 70)
    modelo = Path("models/hgb_modelo_final.joblib")
    print(f"Modelo: {'existe' if modelo.exists() else 'NÃO ENCONTRADO'} ({modelo})")


if __name__ == "__main__":
    main()