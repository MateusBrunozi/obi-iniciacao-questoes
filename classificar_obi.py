"""
Classificador de Questões da OBI pela Taxonomia de Bloom Revisada
=================================================================
Classifica cada questão nos 6 níveis da Taxonomia de Bloom
(Anderson & Krathwohl, 2001):
  1. Lembrar
  2. Compreender
  3. Aplicar
  4. Analisar
  5. Avaliar
  6. Criar

Requisitos:
  - LM Studio rodando localmente com modelo carregado
  - API do LM Studio ativa em http://localhost:1234
  - pip install pandas requests tqdm

Uso:
  python classificar_obi.py
  python classificar_obi.py --input OBI.csv --output OBI_bloom.csv
  python classificar_obi.py --host http://localhost:1234 --model gemma-3
  python classificar_obi.py --limite 10   # modo teste
"""

import argparse
import json
import re
import sys
import time

import pandas as pd
import requests
from tqdm import tqdm

# ── Configurações padrão ──────────────────────────────────────────────────────
DEFAULT_HOST   = "http://localhost:1234"
DEFAULT_MODEL  = "google/gemma-3-4b"
DEFAULT_INPUT  = "OBI.csv"
DEFAULT_OUTPUT = "OBI_bloom.csv"
DEFAULT_RETRIES = 3

NIVEIS_BLOOM = [
    "Lembrar",
    "Compreender",
    "Aplicar",
    "Analisar",
    "Avaliar",
    "Criar",
]

# ── Prompt ────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """Você é um especialista em educação e classificação de questões segundo a Taxonomia de Bloom Revisada (Anderson & Krathwohl, 2001).

Sua tarefa é analisar uma questão da OBI (Olimpíada Brasileira de Informática) e classificá-la em EXATAMENTE UM dos seis níveis da Taxonomia de Bloom listados abaixo.

## Os 6 Níveis (do mais baixo ao mais alto):

### 1. Lembrar
Recuperar informações da memória. Reconhecer ou recordar fatos, termos, conceitos básicos.
- **Verbos indicadores**: identificar, listar, reconhecer, nomear, definir, memorizar, repetir
- **Na OBI**: Questões que pedem para identificar um elemento específico, reconhecer uma definição, ou localizar uma informação diretamente fornecida no enunciado sem necessidade de processamento.

### 2. Compreender
Demonstrar entendimento de fatos e ideias. Interpretar, exemplificar, classificar, resumir, inferir, comparar, explicar.
- **Verbos indicadores**: interpretar, explicar, classificar, resumir, traduzir, parafrasear, descrever
- **Na OBI**: Questões que pedem para interpretar uma tabela, diagrama ou sequência; explicar o resultado de um processo simples; traduzir informação de uma forma para outra; compreender regras dadas.

### 3. Aplicar
Usar informação em situações novas. Executar procedimentos, implementar métodos conhecidos.
- **Verbos indicadores**: executar, implementar, usar, calcular, resolver, aplicar, demonstrar
- **Na OBI**: Questões que pedem para aplicar um conjunto de regras dado a uma situação específica; executar um algoritmo ou procedimento passo a passo; calcular um resultado seguindo um método definido.

### 4. Analisar
Decompor informação em partes, encontrar padrões, identificar relações e estruturas.
- **Verbos indicadores**: diferenciar, organizar, comparar, deduzir, examinar, decompor, distinguir
- **Na OBI**: Questões que exigem decompor um problema em subproblemas; analisar restrições múltiplas simultaneamente; identificar relações de causa-efeito; examinar a estrutura lógica de argumentos; deduzir conclusões a partir de múltiplas premissas.

### 5. Avaliar
Fazer julgamentos baseados em critérios. Verificar, criticar, justificar decisões.
- **Verbos indicadores**: julgar, justificar, validar, criticar, avaliar, verificar, defender, argumentar
- **Na OBI**: Questões que pedem para determinar se uma solução é válida ou ótima; verificar a correção de uma afirmação; justificar por que uma alternativa é impossível; comparar estratégias e decidir qual é melhor com base em critérios.

### 6. Criar
Produzir algo novo. Gerar, planejar, projetar soluções originais.
- **Verbos indicadores**: projetar, construir, planejar, produzir, inventar, formular, elaborar
- **Na OBI**: Questões que exigem formular uma estratégia completamente nova; projetar um algoritmo original; combinar elementos de formas inéditas para resolver um problema que não tem procedimento pré-definido.

## Critérios de desempate (quando a questão parece estar entre dois níveis):
- Classifique pelo **nível cognitivo MAIS ALTO** exigido para resolver a questão corretamente.
- Se a questão exige aplicar regras E analisar restrições, classifique como "Analisar".
- Se a questão exige apenas seguir um procedimento mecânico, classifique como "Aplicar", mesmo que o procedimento seja complexo.
- "Lembrar" deve ser usado APENAS quando a resposta pode ser obtida por recall direto, sem processamento.

## Formato de resposta:
Retorne EXCLUSIVAMENTE um objeto JSON válido com a seguinte estrutura:
{"nivel_bloom": "<nível>", "justificativa": "<justificativa breve em 1-2 frases>"}

Onde <nível> deve ser EXATAMENTE um destes valores: "Lembrar", "Compreender", "Aplicar", "Analisar", "Avaliar", "Criar".
NÃO inclua nenhum texto fora do JSON. NÃO use blocos de código markdown."""


def montar_pergunta(row: pd.Series) -> str:
    """Monta o texto completo da questão a partir de uma linha do DataFrame."""
    partes = []

    contexto = str(row.get("contexto", "")).strip()
    if contexto and contexto.lower() not in ("nan", ""):
        partes.append(f"Contexto:\n{contexto}")

    enunciado = str(row.get("enunciado", "")).strip()
    if enunciado:
        partes.append(f"Enunciado:\n{enunciado}")

    alternativas = []
    for letra in ["A", "B", "C", "D", "E"]:
        val = str(row.get(f"alternativa_{letra}", "")).strip()
        if val and val.lower() not in ("nan", ""):
            alternativas.append(f"  {letra}) {val}")
    if alternativas:
        partes.append("Alternativas:\n" + "\n".join(alternativas))

    return "\n\n".join(partes)


def limpar_json(texto: str) -> str:
    """Remove blocos de markdown e extrai o JSON puro da resposta."""
    # Remove blocos ```json ... ```
    texto = re.sub(r"```json\s*", "", texto)
    texto = re.sub(r"```\s*", "", texto)
    texto = texto.strip()

    # Tenta extrair JSON se houver texto extra
    match = re.search(r"\{.*\}", texto, re.DOTALL)
    if match:
        return match.group(0)

    return texto


def normalizar_nivel(nivel: str) -> str:
    """Mapeia a resposta do modelo para um nível de Bloom válido."""
    nivel_lower = nivel.lower().strip()

    mapeamento = {
        "lembrar":    "Lembrar",
        "remember":   "Lembrar",
        "recordar":   "Lembrar",
        "memorizar":  "Lembrar",
        "conhecimento": "Lembrar",

        "compreender":   "Compreender",
        "compreensão":   "Compreender",
        "compreensao":   "Compreender",
        "understand":    "Compreender",
        "entender":      "Compreender",
        "interpretar":   "Compreender",

        "aplicar":       "Aplicar",
        "aplicação":     "Aplicar",
        "aplicacao":     "Aplicar",
        "apply":         "Aplicar",

        "analisar":      "Analisar",
        "análise":       "Analisar",
        "analise":       "Analisar",
        "analyze":       "Analisar",

        "avaliar":       "Avaliar",
        "avaliação":     "Avaliar",
        "avaliacao":     "Avaliar",
        "evaluate":      "Avaliar",
        "julgar":        "Avaliar",

        "criar":         "Criar",
        "criação":       "Criar",
        "criacao":       "Criar",
        "create":        "Criar",
        "síntese":       "Criar",
        "sintese":       "Criar",
    }

    # Correspondência exata
    if nivel_lower in mapeamento:
        return mapeamento[nivel_lower]

    # Correspondência parcial (por substring)
    for chave, valor in mapeamento.items():
        if chave in nivel_lower:
            return valor

    return None


def classificar_questao(texto: str, host: str, model: str,
                        max_retries: int = 3, timeout: int = 90) -> dict:
    """Envia a questão ao LM Studio e retorna nível de Bloom + justificativa."""
    url = f"{host}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": f"Classifique a seguinte questão da OBI segundo a Taxonomia de Bloom:\n\n{texto}"},
        ],
        "temperature": 0.1,
        "max_tokens": 300,
    }

    for tentativa in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            resposta_bruta = data["choices"][0]["message"]["content"].strip()

            # Limpa e faz parse do JSON
            json_limpo = limpar_json(resposta_bruta)
            resultado = json.loads(json_limpo)

            nivel = resultado.get("nivel_bloom", "").strip()
            justificativa = resultado.get("justificativa", "").strip()

            # Normaliza o nível
            nivel_normalizado = normalizar_nivel(nivel)

            if nivel_normalizado:
                return {
                    "nivel_bloom": nivel_normalizado,
                    "justificativa": justificativa,
                    "erro": "",
                }

            # Se não normalizou, tenta de novo
            if tentativa < max_retries - 1:
                time.sleep(2)
                continue

            return {
                "nivel_bloom": f"NÃO_RECONHECIDO: {nivel}",
                "justificativa": justificativa,
                "erro": f"Nível não reconhecido: {nivel}",
            }

        except requests.exceptions.ConnectionError:
            print("\n[ERRO] Não foi possível conectar ao LM Studio.")
            print(f"       Verifique se o servidor está rodando em {host}")
            sys.exit(1)

        except requests.exceptions.Timeout:
            if tentativa < max_retries - 1:
                print(f"\n   ⏱️  Timeout na tentativa {tentativa + 1}, tentando novamente...")
                time.sleep(2)
                continue
            return {
                "nivel_bloom": "ERRO_TIMEOUT",
                "justificativa": "",
                "erro": "Timeout após todas as tentativas",
            }

        except (json.JSONDecodeError, KeyError) as e:
            if tentativa < max_retries - 1:
                time.sleep(2)
                continue
            return {
                "nivel_bloom": f"ERRO_PARSE",
                "justificativa": resposta_bruta if 'resposta_bruta' in dir() else "",
                "erro": f"Erro ao parsear JSON: {e}",
            }

        except Exception as e:
            if tentativa < max_retries - 1:
                time.sleep(2)
                continue
            return {
                "nivel_bloom": "ERRO",
                "justificativa": "",
                "erro": str(e),
            }

    return {
        "nivel_bloom": "ERRO",
        "justificativa": "",
        "erro": "Falha após todas as tentativas",
    }


def verificar_lm_studio(host: str, model: str) -> None:
    """Testa a conexão com o LM Studio antes de começar."""
    print(f"🔌 Verificando conexão com LM Studio em {host}...")
    try:
        resp = requests.get(f"{host}/v1/models", timeout=5)
        resp.raise_for_status()
        modelos = [m["id"] for m in resp.json().get("data", [])]
        print(f"   Modelos disponíveis: {modelos}")
        if not any(model.lower() in m.lower() for m in modelos):
            print(f"   ⚠️  Atenção: modelo '{model}' não encontrado na lista acima.")
            print(f"      Verifique o nome exato e ajuste --model se necessário.")
        else:
            print(f"   ✅ Modelo '{model}' encontrado.")
    except requests.exceptions.ConnectionError:
        print(f"\n[ERRO] LM Studio não está acessível em {host}")
        print("       Certifique-se de que:")
        print("       1. O LM Studio está aberto")
        print("       2. O servidor local está iniciado (aba 'Local Server')")
        print("       3. Um modelo está carregado")
        sys.exit(1)
    print()


def carregar_progresso(output_path: str) -> pd.DataFrame | None:
    """Tenta carregar um CSV de saída existente para retomar de onde parou."""
    try:
        df_existente = pd.read_csv(output_path)
        if "nivel_bloom" in df_existente.columns:
            # Conta quantas já foram classificadas (sem erro)
            classificadas = df_existente["nivel_bloom"].notna() & (df_existente["nivel_bloom"] != "")
            n = classificadas.sum()
            if n > 0:
                print(f"   📋 Encontrado progresso anterior: {n} questões já classificadas.")
                return df_existente
    except (FileNotFoundError, pd.errors.EmptyDataError):
        pass
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Classifica questões da OBI pela Taxonomia de Bloom via LM Studio"
    )
    parser.add_argument("--input",   default=DEFAULT_INPUT,   help="CSV de entrada (padrão: OBI.csv)")
    parser.add_argument("--output",  default=DEFAULT_OUTPUT,  help="CSV de saída (padrão: OBI_bloom.csv)")
    parser.add_argument("--host",    default=DEFAULT_HOST,    help=f"Host do LM Studio (padrão: {DEFAULT_HOST})")
    parser.add_argument("--model",   default=DEFAULT_MODEL,   help=f"Nome do modelo (padrão: {DEFAULT_MODEL})")
    parser.add_argument("--delay",   type=float, default=0.3, help="Segundos entre requisições (padrão: 0.3)")
    parser.add_argument("--retries", type=int,   default=DEFAULT_RETRIES, help="Tentativas por questão (padrão: 3)")
    parser.add_argument("--limite",  type=int,   default=None, help="Processar apenas N primeiras questões (teste)")
    parser.add_argument("--retomar", action="store_true", help="Retoma classificação de onde parou (se output existir)")
    args = parser.parse_args()

    # Verifica conexão
    verificar_lm_studio(args.host, args.model)

    # Carrega dados
    print(f"📂 Carregando {args.input}...")
    df = pd.read_csv(args.input)
    total_original = len(df)
    print(f"   {total_original} questões carregadas.\n")

    if args.limite:
        df = df.head(args.limite)
        print(f"⚠️  Modo teste: processando apenas {args.limite} questões.\n")

    # Verifica se há progresso anterior
    inicio = 0
    if args.retomar:
        df_anterior = carregar_progresso(args.output)
        if df_anterior is not None and len(df_anterior) == len(df):
            # Encontra a primeira linha sem classificação
            for i, row in df_anterior.iterrows():
                nivel = str(row.get("nivel_bloom", "")).strip()
                if not nivel or nivel == "nan" or "ERRO" in nivel:
                    inicio = i
                    break
            else:
                inicio = len(df)

            if inicio > 0:
                df["nivel_bloom"] = df_anterior["nivel_bloom"]
                df["justificativa_bloom"] = df_anterior["justificativa_bloom"]
                print(f"   ▶️  Retomando a partir da questão {inicio + 1}.\n")

    # Inicializa colunas se necessário
    if "nivel_bloom" not in df.columns:
        df["nivel_bloom"] = ""
    if "justificativa_bloom" not in df.columns:
        df["justificativa_bloom"] = ""

    # Classifica cada questão
    erros = 0
    a_processar = len(df) - inicio

    if a_processar <= 0:
        print("✅ Todas as questões já foram classificadas!")
    else:
        print(f"🤖 Classificando {a_processar} questões pela Taxonomia de Bloom...\n")

        for idx in tqdm(range(inicio, len(df)), total=a_processar,
                        desc="Progresso", unit="questão", initial=0):
            row = df.iloc[idx]
            texto = montar_pergunta(row)
            resultado = classificar_questao(texto, args.host, args.model, args.retries)

            df.at[idx, "nivel_bloom"] = resultado["nivel_bloom"]
            df.at[idx, "justificativa_bloom"] = resultado["justificativa"]

            if resultado["erro"]:
                erros += 1

            # Salva progresso a cada 50 questões
            if (idx - inicio + 1) % 50 == 0:
                df.to_csv(args.output, index=False)

            time.sleep(args.delay)

    # Salva resultado final
    df.to_csv(args.output, index=False)

    # Resumo
    print(f"\n{'='*60}")
    print("✅ Classificação por Taxonomia de Bloom concluída!")
    print(f"   Arquivo salvo: {args.output}")
    print(f"   Total processado: {len(df)} questões")
    print(f"   Erros/não reconhecidos: {erros}")
    print()
    print("📊 Distribuição por Nível de Bloom:")
    print(f"{'─'*45}")

    contagem = df["nivel_bloom"].value_counts()

    # Ordena pelos níveis de Bloom na ordem correta
    for nivel in NIVEIS_BLOOM:
        n = contagem.get(nivel, 0)
        barra = "█" * int(n / len(df) * 30)
        print(f"   {nivel:<12} {n:>5} ({n/len(df)*100:5.1f}%) {barra}")

    # Mostra erros se houver
    for cat, n in contagem.items():
        if cat not in NIVEIS_BLOOM:
            print(f"   ⚠️  {cat}: {n}")

    print(f"{'='*60}")


if __name__ == "__main__":
    main()
