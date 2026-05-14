"""
Baselines para comparación con el pipeline CNN1D+BPE+FastText.

CORRECCIONES respecto a versión original:
- Usan los mismos negativos fijos pre-generados (NEGATIVOS_TEST)
- Item-CF con similitud coseno real (no suma de co-ocurrencias)
- TF-IDF fortalecido (10K features, stopwords, n-gramas 1-2)
- Métricas estratificadas (global + no-recompras)
"""
import pickle
import json
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent))
from config import (
    HISTORIAL_PATH, PRODUCT_IDS_PATH, DATA_PROC, RESULTS,
    NEGATIVOS_TEST, SEQ_LEN, TOP_K
)


def calcular_metricas_loo(scores_per_user, target_positions, recompras_mask, K=TOP_K):
    """
    Calcula HR@K, MRR@K, NDCG@K dados los scores por usuario.
    
    Args:
        scores_per_user: array (N, 100) con scores de cada candidato por usuario.
                         El positivo está en la posición target_positions[i].
        target_positions: array (N,) indicando posición del positivo (usualmente 99).
        recompras_mask: array bool (N,) — True si test es recompra.
    
    Returns:
        dict con métricas global y no-recompras.
    """
    n_total = len(scores_per_user)
    
    # Calcular ranks vectorizadamente
    # Rank = 1 + cantidad de candidatos con score >= positivo
    positivos_scores = scores_per_user[np.arange(n_total), target_positions]  # (N,)
    ranks = (scores_per_user >= positivos_scores[:, None]).sum(axis=1)  # (N,)
    
    within_k = ranks <= K
    
    # Métricas globales
    hits = within_k.sum()
    mrr = np.where(within_k, 1.0 / ranks, 0).sum()
    ndcg = np.where(within_k, 1.0 / np.log2(ranks + 1), 0).sum()
    
    # Métricas sobre no-recompras
    mask_nr = ~recompras_mask
    n_nr = mask_nr.sum()
    if n_nr > 0:
        within_k_nr = within_k & mask_nr
        hits_nr = within_k_nr.sum()
        mrr_nr = np.where(within_k_nr, 1.0 / ranks, 0).sum()
        ndcg_nr = np.where(within_k_nr, 1.0 / np.log2(ranks + 1), 0).sum()
    else:
        hits_nr = mrr_nr = ndcg_nr = 0
    
    return {
        "HR@10":   float(hits / n_total),
        "MRR@10":  float(mrr / n_total),
        "NDCG@10": float(ndcg / n_total),
        "n_usuarios": int(n_total),
        "HR@10_no_recompra":   float(hits_nr / max(n_nr, 1)),
        "MRR@10_no_recompra":  float(mrr_nr / max(n_nr, 1)),
        "NDCG@10_no_recompra": float(ndcg_nr / max(n_nr, 1)),
        "n_no_recompra": int(n_nr)
    }


# ── BASELINE 1: Popularidad Global ──
def evaluar_popularidad(historial, pid2idx, negativos_dict):
    """
    POP: rankea candidatos por frecuencia global en train.
    """
    print("\n=== BASELINE 1: POPULARIDAD GLOBAL ===")
    
    # Calcular frecuencia global en train
    print("Calculando frecuencias globales...")
    freq = defaultdict(int)
    for _, row in historial.iterrows():
        for pid in row['train']:
            freq[pid] += 1
    
    # Score por usuario: frecuencia de cada candidato
    print("Evaluando...")
    all_scores = []
    target_positions = []
    recompras = []
    
    for _, row in tqdm(historial.iterrows(), total=len(historial)):
        user_id = int(row['user_id'])
        positivo = row['test']
        
        if positivo not in pid2idx or user_id not in negativos_dict:
            continue
        
        negs = negativos_dict[user_id]
        candidatos = list(negs) + [positivo]  # positivo en posición 99
        scores = np.array([freq[c] for c in candidatos], dtype=np.float32)
        
        all_scores.append(scores)
        target_positions.append(99)
        recompras.append(positivo in set(row['train']))
    
    all_scores = np.array(all_scores)
    target_positions = np.array(target_positions)
    recompras_mask = np.array(recompras, dtype=bool)
    
    return calcular_metricas_loo(all_scores, target_positions, recompras_mask)


# ── BASELINE 2: TF-IDF + Coseno (fortalecido) ──
def evaluar_tfidf(historial, pid2idx, negativos_dict, products):
    """
    TF-IDF + cosine similarity, version FORTALECIDA:
    - 10,000 features (vs 5K original)
    - Stopwords en inglés
    - Unigramas + bigramas
    """
    print("\n=== BASELINE 2: TF-IDF + COSINE (FORTALECIDO) ===")
    
    # Vectorizar nombres de productos
    print("Vectorizando con TF-IDF (max_features=10000, stopwords, ngrams 1-2)...")
    tfidf = TfidfVectorizer(
        max_features=10000,
        lowercase=True,
        stop_words='english',
        ngram_range=(1, 2)
    )
    
    nombres = products['product_name'].str.lower().tolist()
    tfidf_matrix = tfidf.fit_transform(nombres).toarray().astype(np.float32)
    tfidf_norm = normalize(tfidf_matrix, axis=1)
    
    # Mapeo product_id → índice en tfidf_matrix
    pid2tfidf = {row['product_id']: idx for idx, row in products.iterrows()}
    
    print(f"  Vocabulario TF-IDF: {len(tfidf.vocabulary_):,}")
    print(f"  Matriz: {tfidf_matrix.shape}")
    
    print("Evaluando...")
    all_scores = []
    target_positions = []
    recompras = []
    
    for _, row in tqdm(historial.iterrows(), total=len(historial)):
        user_id = int(row['user_id'])
        positivo = row['test']
        
        if positivo not in pid2idx or positivo not in pid2tfidf or user_id not in negativos_dict:
            continue
        
        # Perfil = promedio TF-IDF de últimos 10 productos
        seq = row['train'][-SEQ_LEN:]
        vecs = [tfidf_norm[pid2tfidf[p]] for p in seq if p in pid2tfidf]
        if not vecs:
            continue
        perfil = np.mean(vecs, axis=0)
        perfil = perfil / (np.linalg.norm(perfil) + 1e-8)
        
        # Candidatos: 99 negs + 1 positivo
        negs = negativos_dict[user_id]
        candidatos = list(negs) + [positivo]
        
        # Asegurar que todos los candidatos están en tfidf
        candidatos_validos_idx = []
        positivo_pos = None
        for i, p in enumerate(candidatos):
            if p in pid2tfidf:
                candidatos_validos_idx.append(pid2tfidf[p])
                if p == positivo:
                    positivo_pos = len(candidatos_validos_idx) - 1
        
        if positivo_pos is None or len(candidatos_validos_idx) < 50:
            continue
        
        cand_vecs = tfidf_norm[candidatos_validos_idx]
        scores = cand_vecs @ perfil
        
        # Padding si hay menos de 100 candidatos (caso raro)
        if len(scores) < 100:
            scores = np.concatenate([scores, np.full(100 - len(scores), -1e9, dtype=np.float32)])
            positivo_pos_final = positivo_pos
        else:
            positivo_pos_final = positivo_pos
        
        all_scores.append(scores[:100])
        target_positions.append(positivo_pos_final)
        recompras.append(positivo in set(row['train']))
    
    all_scores = np.array(all_scores)
    target_positions = np.array(target_positions)
    recompras_mask = np.array(recompras, dtype=bool)
    
    return calcular_metricas_loo(all_scores, target_positions, recompras_mask)


# ── BASELINE 3: Item-Item CF con coseno real (PRE-COMPUTADO) ──
def evaluar_itemcf_coseno(historial, pid2idx, negativos_dict):
    """
    Item-Item Collaborative Filtering con COSINE SIMILARITY REAL.
    
    Estrategia EFICIENTE:
    - Pre-calcula similitudes item-item SOLO para los items que aparecen 
      como candidatos (negs + positivos) o en historial
    - Usa scipy sparse para producto matricial eficiente
    
    Matemáticamente correcto: score(c|hist) = sum_i in hist cos(item_i, item_c)
    Equivalente a: score(c|hist) = <sum_i in hist item_i_norm, item_c_norm>
    """
    print("\n=== BASELINE 3: ITEM-CF (COSENO REAL, OPTIMIZADO) ===")
    
    # Construir matriz user-item sparse
    print("Construyendo matriz user-item...")
    user_list = []
    item_list = []
    
    for user_idx, (_, row) in enumerate(tqdm(historial.iterrows(), total=len(historial))):
        for pid in set(row['train']):
            if pid in pid2idx:
                user_list.append(user_idx)
                item_list.append(pid2idx[pid] - 1)
    
    n_users = len(historial)
    n_items = max(pid2idx.values())
    
    data = np.ones(len(user_list), dtype=np.float32)
    M = csr_matrix((data, (user_list, item_list)), shape=(n_users, n_items))
    print(f"  Matriz user-item: {M.shape}, nnz: {M.nnz:,}")
    
    # Normalizar columnas (cada item como vector unitario en espacio usuarios)
    print("Normalizando columnas...")
    M_norm = normalize(M, axis=0, norm='l2')  # csr_matrix
    M_norm_csc = M_norm.tocsc()  # csc para indexar columnas rápido
    
    # Evaluación usando operaciones sparse
    print("Evaluando...")
    all_scores = []
    target_positions = []
    recompras = []
    
    for _, row in tqdm(historial.iterrows(), total=len(historial)):
        user_id = int(row['user_id'])
        positivo = row['test']
        
        if positivo not in pid2idx or user_id not in negativos_dict:
            continue
        
        # Items en historial
        seq = row['train'][-SEQ_LEN:]
        seq_items_idx = [pid2idx[p] - 1 for p in seq if p in pid2idx]
        if not seq_items_idx:
            continue
        
        # Perfil = suma de vectores item del historial (en espacio usuarios)
        # M_norm_csc[:, seq_items_idx] es (n_users, len(seq_items_idx))
        perfil_sparse = M_norm_csc[:, seq_items_idx].sum(axis=1)  # (n_users, 1)
        perfil = np.asarray(perfil_sparse).flatten()  # (n_users,)
        
        # Candidatos
        negs = negativos_dict[user_id]
        candidatos = list(negs) + [positivo]
        cand_idx = [pid2idx[p] - 1 for p in candidatos]
        
        # Score = <perfil, vector_candidato>
        # M_norm_csc[:, cand_idx] es (n_users, 100)
        cand_matrix = M_norm_csc[:, cand_idx]
        # Score = perfil @ cand_matrix → (100,)
        scores = cand_matrix.T @ perfil  # (100,)
        
        all_scores.append(scores.astype(np.float32))
        target_positions.append(99)
        recompras.append(positivo in set(row['train']))
    
    all_scores = np.array(all_scores)
    target_positions = np.array(target_positions)
    recompras_mask = np.array(recompras, dtype=bool)
    
    return calcular_metricas_loo(all_scores, target_positions, recompras_mask)


def ejecutar_pipeline_completo():
    """Ejecuta los tres baselines y guarda resultados."""
    print("=" * 70)
    print("EVALUACIÓN DE BASELINES CON METODOLOGÍA RIGUROSA")
    print("=" * 70)
    
    # Cargar datos
    print("\nCargando datos...")
    historial = pd.read_pickle(HISTORIAL_PATH)
    producto_ids = np.load(PRODUCT_IDS_PATH)
    pid2idx = {int(pid): i+1 for i, pid in enumerate(producto_ids)}
    products = pd.read_csv(DATA_PROC / "products_filtrado.csv")
    
    with open(NEGATIVOS_TEST, 'rb') as f:
        neg_test = pickle.load(f)
    
    print(f"  Usuarios: {len(historial):,}")
    print(f"  Productos: {len(producto_ids):,}")
    print(f"  Negativos test: {len(neg_test):,}")
    
    resultados = {}
    
    # POP
    t0 = time.time()
    resultados["POP"] = evaluar_popularidad(historial, pid2idx, neg_test)
    resultados["POP"]["tiempo_segundos"] = time.time() - t0
    
    # TF-IDF
    t0 = time.time()
    resultados["TF-IDF"] = evaluar_tfidf(historial, pid2idx, neg_test, products)
    resultados["TF-IDF"]["tiempo_segundos"] = time.time() - t0
    
    # Item-CF
    t0 = time.time()
    resultados["Item-CF_coseno"] = evaluar_itemcf_coseno(historial, pid2idx, neg_test)
    resultados["Item-CF_coseno"]["tiempo_segundos"] = time.time() - t0
    
    # Imprimir tabla
    print("\n" + "=" * 70)
    print("RESULTADOS DE BASELINES (sobre test, negativos fijos)")
    print("=" * 70)
    print(f"\n{'Modelo':<25} {'HR@10':>8} {'MRR@10':>8} {'NDCG@10':>9} {'HR@10 nr':>10}")
    print("-" * 70)
    for nombre, m in resultados.items():
        print(f"{nombre:<25} {m['HR@10']:>8.4f} {m['MRR@10']:>8.4f} "
              f"{m['NDCG@10']:>9.4f} {m['HR@10_no_recompra']:>10.4f}")
    
    # Guardar
    out = RESULTS / "resultados_baselines.json"
    with open(out, 'w') as f:
        json.dump(resultados, f, indent=2)
    print(f"\n✅ Resultados guardados: {out}")
    
    return resultados


if __name__ == "__main__":
    resultados = ejecutar_pipeline_completo()
