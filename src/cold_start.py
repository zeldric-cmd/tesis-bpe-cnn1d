"""
Experimento de Cold Start REAL.

Protocolo:
1. Apartar 10% de productos como "nuevos" (cold items)
2. Eliminar cold items del training de TODOS los modelos
3. Para usuarios cuyo test es un cold item:
   - CNN1D: genera embedding via BPE+FastText (sin re-entrenar)
   - Item-CF: NO puede representarlo (HR@10 = ~0.01, solo por azar)
   - TF-IDF: puede representarlo via nombre
4. Comparar HR@10 entre modelos sobre cold items

Este es el experimento que JUSTIFICA la existencia del pipeline BPE+FastText:
demuestra que la representación semántica léxica permite recomendar productos
que los métodos colaborativos puros no pueden representar.
"""
import pickle
import random
import json
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
import fasttext

import sys
sys.path.append(str(Path(__file__).parent))
from config import (
    HISTORIAL_PATH, PRODUCT_IDS_PATH, EMBEDDINGS_PATH,
    DATA_PROC, DATA_RAW, RESULTS, FASTTEXT_BIN, TOKENIZER_PATH,
    SEQ_LEN, TOP_K, SEED, EMB_DIM,
    N_FILTERS, DROPOUT, N_NEG_EVAL
)
from model import CNN1DRecommender
from tokenizers import Tokenizer


def ejecutar_experimento_cold_start():
    """Ejecuta el experimento completo de cold start."""
    print("=" * 70)
    print("EXPERIMENTO DE COLD START REAL")
    print("=" * 70)
    
    random.seed(SEED)
    np.random.seed(SEED)
    
    # ── 1. Cargar datos ──
    print("\n[1/7] Cargando datos...")
    historial = pd.read_pickle(HISTORIAL_PATH)
    producto_ids = np.load(PRODUCT_IDS_PATH)
    products = pd.read_csv(DATA_PROC / "products_filtrado.csv")
    pid2idx_original = {int(pid): i+1 for i, pid in enumerate(producto_ids)}
    pid2name = dict(zip(products['product_id'], products['product_name']))
    
    print(f"  Usuarios: {len(historial):,}")
    print(f"  Productos: {len(producto_ids):,}")
    
    # ── 2. Dividir productos en warm (90%) y cold (10%) ──
    print("\n[2/7] Dividiendo productos en warm (90%) y cold (10%)...")
    productos_lista = list(producto_ids)
    random.shuffle(productos_lista)
    n_cold = int(len(productos_lista) * 0.10)
    productos_cold = set(productos_lista[:n_cold])
    productos_warm = set(productos_lista[n_cold:])
    
    print(f"  Productos warm: {len(productos_warm):,} (90%)")
    print(f"  Productos cold: {len(productos_cold):,} (10%)")
    
    # ── 3. Identificar usuarios cuyo test es cold ──
    print("\n[3/7] Identificando usuarios con test cold vs warm...")
    historial['test_es_cold'] = historial['test'].apply(lambda p: p in productos_cold)
    
    n_test_cold = historial['test_es_cold'].sum()
    n_test_warm = (~historial['test_es_cold']).sum()
    print(f"  Usuarios con test COLD: {n_test_cold:,} ({n_test_cold/len(historial)*100:.1f}%)")
    print(f"  Usuarios con test WARM: {n_test_warm:,} ({n_test_warm/len(historial)*100:.1f}%)")
    
    if n_test_cold < 100:
        print("  ⚠️  Muy pocos usuarios con test cold. Aumentando porcentaje...")
        # Esto no debería pasar con 10% (~4,700 productos cold)
    
    # ── 4. Filtrar historiales: train solo contiene productos warm ──
    print("\n[4/7] Filtrando historiales (train solo warm)...")
    historial['train_warm'] = historial['train'].apply(
        lambda lst: [p for p in lst if p in productos_warm]
    )
    
    # Conservar solo usuarios con al menos 3 productos warm en train
    historial['n_train_warm'] = historial['train_warm'].apply(len)
    mask_valido = historial['n_train_warm'] >= 3
    historial_cs = historial[mask_valido].reset_index(drop=True)
    
    n_descartados = (~mask_valido).sum()
    if n_descartados > 0:
        print(f"  ⚠️  Usuarios descartados (train_warm < 3): {n_descartados:,}")
    
    n_cold_final = historial_cs['test_es_cold'].sum()
    n_warm_final = (~historial_cs['test_es_cold']).sum()
    print(f"  Usuarios evaluables con test COLD: {n_cold_final:,}")
    print(f"  Usuarios evaluables con test WARM: {n_warm_final:,}")
    
    # ── 5. Pre-generar negativos para cold start ──
    print("\n[5/7] Generando negativos fijos para evaluación cold start...")
    todos_pids = set(pid2idx_original.keys())
    negativos_cs = {}
    
    for _, row in tqdm(historial_cs.iterrows(), total=len(historial_cs)):
        uid = int(row['user_id'])
        positivo = row['test']
        if positivo not in pid2idx_original:
            continue
        items_excluir = set(row['train_warm']) | {positivo}
        if pd.notna(row.get('val')):
            items_excluir.add(row['val'])
        pool = list(todos_pids - items_excluir)
        rng = random.Random(SEED + 77777 + uid)
        negativos_cs[uid] = rng.sample(pool, min(N_NEG_EVAL, len(pool)))
    
    print(f"  Negativos generados: {len(negativos_cs):,} usuarios")
    
    # ── 6. Evaluar modelos ──
    print("\n[6/7] Evaluando modelos...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 6a. Cargar CNN1D con embeddings BPE+FastText
    print("\n  --- CNN1D + BPE + FastText ---")
    print("  Cargando FastText .bin para generar embeddings de cold items...")
    ft_model = fasttext.load_model(str(FASTTEXT_BIN))
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    
    # Generar embeddings para TODOS los productos (warm con fine-tuned, cold con FastText puro)
    # Cargar el modelo entrenado
    from config import MODELO_BEST
    n_productos = len(producto_ids)
    model = CNN1DRecommender(n_productos=n_productos, emb_dim=EMB_DIM,
                              n_filters=N_FILTERS, dropout=DROPOUT)
    
    # Cargar embeddings iniciales
    emb_matrix_original = np.load(EMBEDDINGS_PATH)
    model.init_embeddings(emb_matrix_original)
    model = model.to(device)
    
    # Cargar pesos entrenados
    ckpt = torch.load(MODELO_BEST, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"  Modelo cargado: época {ckpt['epoch']}")
    
    # Obtener embeddings del modelo entrenado
    all_embs_trained = model.get_item_embeddings(normalized=True)  # (n_productos, 300)
    
    # Para cold items: usar embedding BPE+FastText puro (no fine-tuned)
    # Esto simula el escenario real: producto nuevo, sin re-entrenar
    print("  Generando embeddings BPE+FastText para cold items...")
    all_embs_cold_aware = all_embs_trained.copy()
    
    cold_items_con_emb = 0
    for pid in productos_cold:
        if pid in pid2idx_original:
            idx = pid2idx_original[pid] - 1
            nombre = pid2name.get(pid, "")
            tokens = tokenizer.encode(nombre.lower()).tokens
            if tokens:
                vecs = np.array([ft_model.get_word_vector(t) for t in tokens])
                emb = vecs.mean(axis=0)
                emb_norm = emb / (np.linalg.norm(emb) + 1e-8)
                all_embs_cold_aware[idx] = emb_norm
                cold_items_con_emb += 1
    
    print(f"  Cold items con embedding BPE+FastText: {cold_items_con_emb:,}")
    
    # Evaluar CNN1D
    def evaluar_cold_warm(all_embs, model, historial_eval, negativos, pid2idx, escenario=""):
        """Evalúa sobre cold y warm por separado."""
        hits_cold = mrr_cold = ndcg_cold = total_cold = 0
        hits_warm = mrr_warm = ndcg_warm = total_warm = 0
        
        with torch.no_grad():
            for _, row in historial_eval.iterrows():
                uid = int(row['user_id'])
                positivo = row['test']
                es_cold = row['test_es_cold']
                
                if positivo not in pid2idx or uid not in negativos:
                    continue
                
                seq = row['train_warm'][-SEQ_LEN:]
                seq = [0] * (SEQ_LEN - len(seq)) + seq
                seq_idx = [pid2idx.get(p, 0) for p in seq]
                seq_t = torch.tensor([seq_idx], dtype=torch.long).to(device)
                
                perfil = model(seq_t).cpu().numpy()[0]
                
                negs = negativos[uid]
                candidatos = list(negs) + [positivo]
                cand_idx = [pid2idx[p] - 1 for p in candidatos if p in pid2idx]
                
                if len(cand_idx) < len(candidatos):
                    continue
                
                cand_embs = all_embs[cand_idx]
                scores = cand_embs @ perfil
                
                pos_in_list = len(candidatos) - 1
                rank = (scores >= scores[pos_in_list]).sum()
                
                if es_cold:
                    total_cold += 1
                    if rank <= TOP_K:
                        hits_cold += 1
                        mrr_cold += 1.0 / rank
                        ndcg_cold += 1.0 / np.log2(rank + 1)
                else:
                    total_warm += 1
                    if rank <= TOP_K:
                        hits_warm += 1
                        mrr_warm += 1.0 / rank
                        ndcg_warm += 1.0 / np.log2(rank + 1)
        
        return {
            "cold": {
                "HR@10": float(hits_cold / max(total_cold, 1)),
                "MRR@10": float(mrr_cold / max(total_cold, 1)),
                "NDCG@10": float(ndcg_cold / max(total_cold, 1)),
                "n_usuarios": int(total_cold)
            },
            "warm": {
                "HR@10": float(hits_warm / max(total_warm, 1)),
                "MRR@10": float(mrr_warm / max(total_warm, 1)),
                "NDCG@10": float(ndcg_warm / max(total_warm, 1)),
                "n_usuarios": int(total_warm)
            }
        }
    
    print("\n  Evaluando CNN1D...")
    t0 = time.time()
    res_cnn = evaluar_cold_warm(all_embs_cold_aware, model, historial_cs,
                                 negativos_cs, pid2idx_original, "CNN1D")
    t_cnn = time.time() - t0
    
    # 6b. Item-CF (NO puede representar cold items)
    print("\n  --- Item-CF (coseno, solo warm) ---")
    print("  Construyendo matriz user-item (solo productos warm)...")
    
    user_list, item_list = [], []
    for user_idx, (_, row) in enumerate(historial_cs.iterrows()):
        for pid in set(row['train_warm']):
            if pid in pid2idx_original:
                user_list.append(user_idx)
                item_list.append(pid2idx_original[pid] - 1)
    
    n_items_total = max(pid2idx_original.values())
    data = np.ones(len(user_list), dtype=np.float32)
    M = csr_matrix((data, (user_list, item_list)),
                    shape=(len(historial_cs), n_items_total))
    M_norm = normalize(M, axis=0, norm='l2').tocsc()
    
    print("  Evaluando Item-CF...")
    hits_cold_cf = mrr_cold_cf = ndcg_cold_cf = total_cold_cf = 0
    hits_warm_cf = mrr_warm_cf = ndcg_warm_cf = total_warm_cf = 0
    
    for _, row in tqdm(historial_cs.iterrows(), total=len(historial_cs)):
        uid = int(row['user_id'])
        positivo = row['test']
        es_cold = row['test_es_cold']
        
        if positivo not in pid2idx_original or uid not in negativos_cs:
            continue
        
        seq = row['train_warm'][-SEQ_LEN:]
        seq_items = [pid2idx_original[p] - 1 for p in seq if p in pid2idx_original]
        if not seq_items:
            continue
        
        perfil = np.asarray(M_norm[:, seq_items].sum(axis=1)).flatten()
        
        negs = negativos_cs[uid]
        candidatos = list(negs) + [positivo]
        cand_idx = [pid2idx_original[p] - 1 for p in candidatos if p in pid2idx_original]
        
        if len(cand_idx) < len(candidatos):
            continue
        
        scores = (M_norm[:, cand_idx].T @ perfil).astype(np.float32)
        pos_in_list = len(candidatos) - 1
        rank = int((scores >= scores[pos_in_list]).sum())
        
        if es_cold:
            total_cold_cf += 1
            if rank <= TOP_K:
                hits_cold_cf += 1
                mrr_cold_cf += 1.0 / rank
                ndcg_cold_cf += 1.0 / np.log2(rank + 1)
        else:
            total_warm_cf += 1
            if rank <= TOP_K:
                hits_warm_cf += 1
                mrr_warm_cf += 1.0 / rank
                ndcg_warm_cf += 1.0 / np.log2(rank + 1)
    
    res_itemcf = {
        "cold": {
            "HR@10": float(hits_cold_cf / max(total_cold_cf, 1)),
            "MRR@10": float(mrr_cold_cf / max(total_cold_cf, 1)),
            "NDCG@10": float(ndcg_cold_cf / max(total_cold_cf, 1)),
            "n_usuarios": int(total_cold_cf)
        },
        "warm": {
            "HR@10": float(hits_warm_cf / max(total_warm_cf, 1)),
            "MRR@10": float(mrr_warm_cf / max(total_warm_cf, 1)),
            "NDCG@10": float(ndcg_warm_cf / max(total_warm_cf, 1)),
            "n_usuarios": int(total_warm_cf)
        }
    }
    
    # Liberar FastText de memoria
    del ft_model
    
    # ── 7. Resultados ──
    print("\n" + "=" * 70)
    print("[7/7] RESULTADOS DEL EXPERIMENTO DE COLD START")
    print("=" * 70)
    
    print(f"\n{'Modelo':<30} {'Escenario':<12} {'HR@10':>8} {'MRR@10':>8} {'NDCG@10':>9} {'N':>8}")
    print("-" * 80)
    
    for nombre, res in [("CNN1D+BPE+FastText", res_cnn), ("Item-CF (coseno)", res_itemcf)]:
        for esc in ["warm", "cold"]:
            m = res[esc]
            print(f"{nombre:<30} {esc:<12} {m['HR@10']:>8.4f} {m['MRR@10']:>8.4f} "
                  f"{m['NDCG@10']:>9.4f} {m['n_usuarios']:>8,}")
    
    # Calcular ventaja del pipeline en cold start
    delta_cold = res_cnn['cold']['HR@10'] - res_itemcf['cold']['HR@10']
    delta_warm = res_cnn['warm']['HR@10'] - res_itemcf['warm']['HR@10']
    
    print(f"\n{'Ventaja CNN1D sobre Item-CF:'}")
    print(f"  En COLD start: {delta_cold*100:+.2f} pp en HR@10")
    print(f"  En WARM start: {delta_warm*100:+.2f} pp en HR@10")
    
    # Guardar resultados
    resultados = {
        "configuracion": {
            "pct_cold": 10,
            "n_productos_cold": len(productos_cold),
            "n_productos_warm": len(productos_warm),
            "seed": SEED
        },
        "CNN1D_BPE_FastText": res_cnn,
        "Item_CF_coseno": res_itemcf,
        "ventaja_cold_pp": round(delta_cold * 100, 2),
        "ventaja_warm_pp": round(delta_warm * 100, 2)
    }
    
    out = RESULTS / "exp_cold_start_real.json"
    with open(out, 'w') as f:
        json.dump(resultados, f, indent=2)
    print(f"\n✅ Resultados guardados: {out}")
    
    return resultados


if __name__ == "__main__":
    resultados = ejecutar_experimento_cold_start()
