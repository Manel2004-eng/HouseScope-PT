"""
HouseScope-PT - Inspeção dos ficheiros do INE recolhidos pelo Manuel (Ricardo Oliveira)

Mostra quantos ficheiros existem, se o conteúdo muda entre recolhas,
que períodos e regiões contêm e como são os registos.
Executar a partir da raiz do projeto:

    python src/eda/inspect_ine.py
"""
import json
from collections import Counter
from pathlib import Path

PASTA_INE = Path("data/raw/ine")


def main() -> None:
    ficheiros = sorted(PASTA_INE.glob("ine_*.json"))
    print(f"Ficheiros encontrados: {len(ficheiros)}")
    if not ficheiros:
        return

    # As recolhas repetidas têm o mesmo conteúdo?
    assinaturas = Counter()
    for ficheiro in ficheiros:
        with open(ficheiro, encoding="utf-8") as f:
            assinaturas[json.load(f).get("assinatura_conteudo")] += 1
    print(f"Primeiro ficheiro: {ficheiros[0].name}")
    print(f"Último ficheiro:   {ficheiros[-1].name}")
    print(f"Conteúdos diferentes (assinaturas): {len(assinaturas)}")

    # Analisar o ficheiro mais recente
    with open(ficheiros[-1], encoding="utf-8") as f:
        conteudo = json.load(f)

    for indicador in conteudo["dados"]:
        print("\n" + "=" * 70)
        for chave, valor in indicador.items():
            if chave != "Dados":
                print(f"{chave}: {valor}")

        dados = indicador["Dados"]
        print(f"\nPeríodos disponíveis ({len(dados)}): {list(dados)}")

        for periodo, registos in list(dados.items())[:2]:
            print(f"\nPeríodo {periodo}: {len(registos)} registos")
            print("Campos de um registo:", list(registos[0].keys()))
            for registo in registos[:5]:
                print("  ", registo)

            regioes = Counter(r.get("geodsg") for r in registos)
            print(f"Regiões distintas: {len(regioes)}")
            print("Exemplos de regiões:", list(regioes)[:25])

            for campo in registos[0]:
                if campo.startswith("dim_") and campo.endswith("_t"):
                    print(f"Valores de {campo}:", sorted({r.get(campo) for r in registos}))


if __name__ == "__main__":
    main()