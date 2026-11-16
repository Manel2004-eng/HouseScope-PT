# ==========================================
# BIBLIOTECAS NECESSÁRIAS
# ==========================================

import pandas as pd
import json
import logging
from datetime import datetime
from pathlib import Path


# ==========================================
# 1. CONFIGURAÇÃO DO LOGGING
# ==========================================

# Criar a pasta onde serão guardados os logs
pasta_logs = Path("logs")
pasta_logs.mkdir(parents=True, exist_ok=True)

# Configurar o sistema de logging
logging.basicConfig(
    filename="logs/import_historical.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    encoding="utf-8"
)

logging.info("Início da importação do dataset complementar")


# ==========================================
# 2. DEFINIR OS CAMINHOS
# ==========================================

# Ficheiro CSV comprimido que vamos processar
ficheiro_csv = Path(
    "data/external/habitacaopt_dataset_anuncios_arquivopt.csv.gz"
)

# Pasta onde vamos guardar os JSON
pasta_destino = Path("data/raw/arquivopt")

# Criar a pasta, caso ainda não exista
pasta_destino.mkdir(parents=True, exist_ok=True)


# ==========================================
# 3. CONFIGURAR O PROCESSAMENTO
# ==========================================

# Número de anúncios processados de cada vez
tamanho_bloco = 10000

# Contadores para acompanhar o progresso
total_anuncios = 0
total_blocos = 0

print("======================================")
print("       HouseScope PT")
print("   Importação de dados históricos")
print("======================================")

print("\nA iniciar o processamento...")

logging.info(f"Ficheiro de origem: {ficheiro_csv}")
logging.info(f"Tamanho dos blocos: {tamanho_bloco}")


# ==========================================
# 4. LER O DATASET POR BLOCOS
# ==========================================

try:

    # Ler o CSV em blocos de 10 000 linhas
    blocos = pd.read_csv(
        ficheiro_csv,
        compression="gzip",
        chunksize=tamanho_bloco,
        nrows=100000
    )

    # Percorrer cada bloco de dados
    for numero_bloco, dados in enumerate(blocos, start=1):

        # Número de anúncios presentes neste bloco
        numero_anuncios = len(dados)

        # Data e hora da importação
        data_importacao = datetime.now().astimezone().isoformat()

        # Converter os dados para uma lista de dicionários
        # Valores NaN são convertidos para null
        anuncios = json.loads(
            dados.to_json(
                orient="records",
                force_ascii=False
            )
        )

        # Organizar os dados e os respetivos metadados
        resultado = {
            "fonte": "Habitacao.NET - Arquivo.pt",
            "ficheiro_origem": ficheiro_csv.name,
            "data_importacao": data_importacao,
            "numero_bloco": numero_bloco,
            "total_anuncios": numero_anuncios,
            "anuncios": anuncios
        }

        # Criar um nome diferente para cada bloco
        nome_ficheiro = f"anuncios_{numero_bloco:04d}.json"

        ficheiro_json = pasta_destino / nome_ficheiro

        # Guardar o bloco em JSON
        with open(ficheiro_json, "w", encoding="utf-8") as ficheiro:

            json.dump(
                resultado,
                ficheiro,
                ensure_ascii=False,
                indent=4,
                allow_nan=False
            )

        # Atualizar os contadores
        total_anuncios += numero_anuncios
        total_blocos += 1

        # Mostrar o progresso no terminal
        print(
            f"Bloco {numero_bloco} concluído | "
            f"{numero_anuncios} anúncios | "
            f"Total: {total_anuncios}"
        )

        # Registar o progresso nos logs
        logging.info(
            f"Bloco {numero_bloco} guardado | "
            f"{numero_anuncios} anúncios | "
            f"Total acumulado: {total_anuncios}"
        )


    # ==========================================
    # 5. RESUMO FINAL
    # ==========================================

    print("\n======================================")
    print("       IMPORTAÇÃO CONCLUÍDA")
    print("======================================")

    print("Total de anúncios:", total_anuncios)
    print("Total de blocos:", total_blocos)
    print("Pasta de destino:", pasta_destino)

    logging.info(
        f"Importação concluída com sucesso | "
        f"Total de anúncios: {total_anuncios} | "
        f"Total de blocos: {total_blocos}"
    )


# ==========================================
# 6. TRATAMENTO DE ERROS
# ==========================================

except Exception as erro:

    # Mostrar o erro no terminal
    print("\nErro durante o processamento:", erro)

    # Guardar o erro nos logs
    logging.exception("Erro durante a importação")

    # Terminar com código de erro
    raise