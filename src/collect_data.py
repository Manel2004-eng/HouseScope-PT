# ==========================================
# HouseScope PT
# Recolha de indicadores imobiliários do INE
# ==========================================

import requests
import json
import logging
import hashlib

from datetime import datetime
from pathlib import Path


# ==========================================
# 1. CONFIGURAR AS PASTAS
# ==========================================

# Pasta para guardar as respostas da API
pasta_destino = Path("data/raw/ine")

# Pasta para guardar os logs
pasta_logs = Path("logs")

# Criar as pastas, caso não existam
pasta_destino.mkdir(parents=True, exist_ok=True)
pasta_logs.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CONFIGURAR O LOGGING
# ==========================================

logging.basicConfig(
    filename="logs/collection.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    encoding="utf-8"
)

logging.info("Início da recolha de dados do INE")


# ==========================================
# 3. CONFIGURAR A API
# ==========================================

# Endereço oficial da API
url = "https://www.ine.pt/ine/json_indicador/pindica.jsp"

# Indicador de preços medianos da habitação
parametros = {
    "op": 2,
    "varcd": "0011371",
    "lang": "PT"
}


# ==========================================
# 4. RECOLHER OS DADOS
# ==========================================

try:

    print("A contactar a API do INE...")

    # Fazer o pedido HTTP
    resposta = requests.get(
        url,
        params=parametros,
        timeout=30
    )

    # Verificar se o pedido foi bem-sucedido
    resposta.raise_for_status()

    # Converter a resposta para JSON
    dados = resposta.json()

    # Verificar se a resposta tem o formato esperado
    if not isinstance(dados, list) or not dados:
        raise ValueError("Resposta vazia ou com formato inesperado")

    if "Dados" not in dados[0]:
        raise ValueError("Resposta sem o campo 'Dados'")

    print("Dados recebidos com sucesso!")

    logging.info("Pedido HTTP realizado com sucesso")


    # ==========================================
    # 5. PREPARAR OS METADADOS
    # ==========================================

    # Data e hora da execução
    agora = datetime.now().astimezone()

    data_recolha = agora.isoformat()

    # Criar um identificador único para o ficheiro
    data_ficheiro = agora.strftime("%Y%m%d_%H%M%S_%f")

    # Calcular uma assinatura dos valores estatísticos
    # Excluímos DataExtracao porque muda a cada pedido
    conteudo_comparacao = []

    for indicador in dados:

        conteudo_comparacao.append({
            "IndicadorCod": indicador.get("IndicadorCod"),
            "DataUltimoAtualizacao": indicador.get("DataUltimoAtualizacao"),
            "UltimoPref": indicador.get("UltimoPref"),
            "Dados": indicador.get("Dados")
        })

    texto_comparacao = json.dumps(
        conteudo_comparacao,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False
    )

    assinatura = hashlib.sha256(
        texto_comparacao.encode("utf-8")
    ).hexdigest()

    # Estrutura final
    resultado = {
        "fonte": "Instituto Nacional de Estatística",
        "indicador": parametros["varcd"],
        "data_recolha": data_recolha,
        "assinatura_conteudo": assinatura,
        "dados": dados
    }


    # ==========================================
    # 6. GUARDAR EM JSON
    # ==========================================

    nome_ficheiro = f"ine_{data_ficheiro}.json"

    ficheiro_json = pasta_destino / nome_ficheiro

    with open(ficheiro_json, "x", encoding="utf-8") as ficheiro:

        json.dump(
            resultado,
            ficheiro,
            ensure_ascii=False,
            indent=4,
            allow_nan=False
        )

    print("JSON guardado com sucesso!")
    print("Ficheiro:", ficheiro_json)

    logging.info(f"JSON guardado: {ficheiro_json}")
    logging.info(f"Assinatura dos dados: {assinatura}")
    logging.info("Recolha concluída com sucesso")


# ==========================================
# 7. TRATAMENTO DE ERROS
# ==========================================

except (requests.RequestException, ValueError, OSError) as erro:

    print("Erro durante a recolha:", erro)

    logging.exception("Erro durante a recolha")

    raise