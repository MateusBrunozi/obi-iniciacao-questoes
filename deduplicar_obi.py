"""
Deduplicador Semântico de Questões da OBI (adaptado para Taxonomia de Bloom)
=============================================================================
Remove questões com enunciados semanticamente muito parecidos,
MAS mantém duplicatas se elas tiverem níveis de Bloom diferentes.

Como funciona:
  1. Gera embeddings dos enunciados via LM Studio
  2. Calcula similaridade de cosseno entre todos os pares
  3. Agrupa pares com similaridade acima do threshold
  4. Dentro de cada grupo, mantém uma por nível de Bloom distinto

Requisitos:
  pip install pandas requests numpy tqdm

Uso:
  python deduplicar_obi.py
  python deduplicar_obi.py --input OBI_bloom.csv --output OBI_bloom_dedup.csv
  python deduplicar_obi.py --threshold 0.92
  python deduplicar_obi.py --sem-embeddings   # usa similaridade de texto (sem LM Studio)
"""

import argparse
import re
import sys
from itertools import combinations

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

# ── Configurações padrão ──────────────────────────────────────────────────────
DEFAULT_HOST       = "http://localhost:1234"
DEFAULT_MODEL_EMB  = "text-embedding-nomic-embed-text-v1.5"
DEFAULT_INPUT      = "OBI_bloom.csv"
DEFAULT_OUTPUT     = "OBI_bloom_dedup.csv"
DEFAULT_THRESHOLD  = 0.90

COL_NIVEL     = "nivel_bloom"
COL_ENUNCIADO = "enunciado"
COL_CONTEXTO  = "contexto"


# ─────────────────────────────────────────────────────────────────────────────
# Embeddings via LM Studio
# ─────────────────────────────────────────────────────────────────────────────

def gerar_embeddings(textos: list[str], host: str, model: str, batch: int = 16) -> np.ndarray:
    """Gera embeddings para uma lista de textos via LM Studio."""
    url = f"{host}/v1/embeddings"
    todos = []

    for i in tqdm(range(0, len(textos), batch), desc="Gerando embeddings", unit="batch"):
        lote = textos[i : i + batch]
        payload = {"model": model, "input": lote}
        try:
            resp = requests.post(url, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
            vecs = [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]
            todos.extend(vecs)
        except requests.exceptions.ConnectionError:
            print(f"\n[ERRO] Não foi possível conectar ao LM Studio em {host}")
            print("       Rode com --sem-embeddings para usar similaridade de texto simples.")
            sys.exit(1)
        except Exception as e:
            print(f"\n[ERRO] Falha no batch {i//batch + 1}: {e}")
            todos.extend([[0.0] * 768] * len(lote))

    return np.array(todos, dtype=np.float32)


def similaridade_cosseno_matriz(matriz: np.ndarray) -> np.ndarray:
    """Calcula matriz de similaridade de cosseno NxN."""
    normas = np.linalg.norm(matriz, axis=1, keepdims=True)
    normas[normas == 0] = 1e-9
    normalizada = matriz / normas
    return normalizada @ normalizada.T


# ─────────────────────────────────────────────────────────────────────────────
# Fallback: similaridade de texto (sem embeddings)
# ─────────────────────────────────────────────────────────────────────────────

def normalizar_texto(texto: str) -> set[str]:
    """Remove pontuação, lowercase, tokeniza em palavras."""
    texto = texto.lower()
    texto = re.sub(r"[^\w\s]", " ", texto)
    tokens = set(texto.split())
    stopwords = {"a","o","e","de","do","da","em","um","uma","para","com","que",
                 "os","as","dos","das","na","no","é","se","por","ao","são","foi"}
    return tokens - stopwords


def jaccard(t1: str, t2: str) -> float:
    """Similaridade de Jaccard entre dois textos."""
    s1, s2 = normalizar_texto(t1), normalizar_texto(t2)
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def similaridade_texto_matriz(textos: list[str]) -> np.ndarray:
    """Calcula matriz de similaridade de Jaccard NxN."""
    n = len(textos)
    mat = np.eye(n, dtype=np.float32)
    for i, j in tqdm(combinations(range(n), 2),
                     total=n*(n-1)//2,
                     desc="Calculando similaridade de texto",
                     unit="par"):
        sim = jaccard(textos[i], textos[j])
        mat[i, j] = sim
        mat[j, i] = sim
    return mat


# ─────────────────────────────────────────────────────────────────────────────
# Lógica de deduplicação
# ─────────────────────────────────────────────────────────────────────────────

def encontrar_grupos_duplicatas(sim_matrix: np.ndarray, threshold: float) -> list[list[int]]:
    """Agrupa índices cujos pares têm similaridade >= threshold (union-find)."""
    n = len(sim_matrix)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    for i in range(n):
        for j in range(i + 1, n):
            if sim_matrix[i, j] >= threshold:
                union(i, j)

    grupos: dict[int, list[int]] = {}
    for i in range(n):
        raiz = find(i)
        grupos.setdefault(raiz, []).append(i)

    return list(grupos.values())


def selecionar_representantes(grupo: list[int], df: pd.DataFrame) -> list[int]:
    """
    Dado um grupo de duplicados, mantém um por nível de Bloom distinto.
    Se tiverem o mesmo nível → mantém apenas o primeiro.
    Se tiverem níveis diferentes → mantém todos.
    """
    if len(grupo) == 1:
        return grupo

    tem_nivel = COL_NIVEL in df.columns

    if tem_nivel:
        niveis_vistos = {}
        manter = []
        for idx in sorted(grupo):
            nivel = str(df.iloc[idx].get(COL_NIVEL, "SEM_NIVEL")).strip()
            if nivel not in niveis_vistos:
                niveis_vistos[nivel] = idx
                manter.append(idx)
        return manter
    else:
        return [min(grupo)]


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Remove questões semanticamente duplicadas do CSV da OBI (Bloom)"
    )
    parser.add_argument("--input",     default=DEFAULT_INPUT,   help="CSV de entrada")
    parser.add_argument("--output",    default=DEFAULT_OUTPUT,  help="CSV de saída")
    parser.add_argument("--host",      default=DEFAULT_HOST,    help="Host do LM Studio")
    parser.add_argument("--model-emb", default=DEFAULT_MODEL_EMB, help="Modelo de embedding")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="Limiar de similaridade (0.0–1.0). Padrão: 0.90")
    parser.add_argument("--sem-embeddings", action="store_true",
                        help="Usar similaridade de texto (Jaccard) em vez de embeddings")
    parser.add_argument("--batch",     type=int, default=16,
                        help="Tamanho do batch para embeddings (padrão: 16)")
    args = parser.parse_args()

    # Carrega dados
    print(f"📂 Carregando {args.input}...")
    df = pd.read_csv(args.input)
    n_original = len(df)
    print(f"   {n_original} questões carregadas.")

    tem_nivel = COL_NIVEL in df.columns
    if not tem_nivel:
        print("   ⚠️  Coluna 'nivel_bloom' não encontrada — deduplicando sem considerar nível.")
    print()

    # Prepara textos para comparação
    def texto_para_comparar(row):
        ctx = str(row.get(COL_CONTEXTO, "")).strip()
        enun = str(row.get(COL_ENUNCIADO, "")).strip()
        prefixo_ctx = ctx[:200] if ctx and ctx.lower() != "nan" else ""
        return f"{prefixo_ctx} {enun}".strip()

    textos = [texto_para_comparar(row) for _, row in df.iterrows()]

    # Calcula matriz de similaridade
    print("🔢 Calculando similaridade entre questões...")
    if args.sem_embeddings:
        print("   Modo: similaridade de texto (Jaccard) — sem LM Studio\n")
        sim_matrix = similaridade_texto_matriz(textos)
    else:
        print(f"   Modo: embeddings semânticos via LM Studio ({args.model_emb})\n")
        embeddings = gerar_embeddings(textos, args.host, args.model_emb, args.batch)
        sim_matrix = similaridade_cosseno_matriz(embeddings)

    # Encontra grupos de duplicatas
    print(f"\n🔍 Agrupando duplicatas (threshold: {args.threshold})...")
    grupos = encontrar_grupos_duplicatas(sim_matrix, args.threshold)

    grupos_com_dup = [g for g in grupos if len(g) > 1]
    print(f"   Grupos com possíveis duplicatas: {len(grupos_com_dup)}")

    # Seleciona representantes de cada grupo
    indices_manter = []
    removidas_info = []

    for grupo in grupos:
        manter = selecionar_representantes(grupo, df)
        indices_manter.extend(manter)

        removidos = [i for i in grupo if i not in manter]
        for rem in removidos:
            row_rem = df.iloc[rem]
            row_ref = df.iloc[manter[0]]
            removidas_info.append({
                "id_removido":     row_rem.get("id", rem),
                "enunciado_removido": str(row_rem.get(COL_ENUNCIADO, ""))[:80],
                "nivel_bloom_removido": row_rem.get(COL_NIVEL, "N/A"),
                "id_mantido":      row_ref.get("id", manter[0]),
                "similaridade":    round(float(sim_matrix[rem, manter[0]]), 4),
            })

    indices_manter = sorted(set(indices_manter))
    df_final = df.iloc[indices_manter].reset_index(drop=True)

    # Salva resultado principal
    df_final.to_csv(args.output, index=False)

    # Salva log de removidas
    log_path = args.output.replace(".csv", "_removidas.csv")
    if removidas_info:
        pd.DataFrame(removidas_info).to_csv(log_path, index=False)
        print(f"   Log de removidas: {log_path}")

    # Resumo
    n_final     = len(df_final)
    n_removidas = n_original - n_final

    print(f"\n{'='*55}")
    print("✅ Deduplicação concluída!")
    print(f"   Questões originais : {n_original}")
    print(f"   Questões removidas : {n_removidas}")
    print(f"   Questões mantidas  : {n_final}")
    print(f"   Arquivo salvo      : {args.output}")

    if tem_nivel and n_removidas > 0:
        mantidas_por_nivel = df_final[COL_NIVEL].value_counts()
        print("\n📊 Distribuição final por Nível de Bloom:")
        niveis_ordem = ["Lembrar", "Compreender", "Aplicar", "Analisar", "Avaliar", "Criar"]
        for nivel in niveis_ordem:
            n = mantidas_por_nivel.get(nivel, 0)
            print(f"   {nivel:<12} {n}")
        for nivel, n in mantidas_por_nivel.items():
            if nivel not in niveis_ordem:
                print(f"   ⚠️  {nivel}: {n}")

    if n_removidas > 0:
        print(f"\n💡 Revise o log de removidas em '{log_path}' para conferir.")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()
