"""
Entrenamiento del modelo CNN1DRecommender con BPR Loss.

CORRECCIONES respecto a versión anterior:
- BPR Loss real (no BCE disfrazado)
- AdamW (regularización L2 correcta)
- Selección de mejor modelo por HR@10 en VALIDATION (no por train loss)
- ReduceLROnPlateau monitoreando val_HR10 (mode='max')
- Checkpoint completo (modelo + optimizer + scheduler + state)
- Early stopping efectivo
- MLflow logging completo
"""
import pickle
import random
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import mlflow
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent))
from config import (
    HISTORIAL_PATH, EMBEDDINGS_PATH, PRODUCT_IDS_PATH,
    NEGATIVOS_VAL, NEGATIVOS_TEST,
    MODELO_BEST, EXPERIMENTS, RESULTS,
    EMB_DIM, N_FILTERS, DROPOUT, SEQ_LEN,
    BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY,
    N_NEG_TRAIN, N_NEG_EVAL,
    EPOCHS, PATIENCE, EVAL_EVERY, TOP_K, SEED
)
from model import CNN1DRecommender


# ── Semillas globales para reproducibilidad ──
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Dataset PyTorch con AUGMENTACIÓN TEMPORAL ──
class InstacartDataset(Dataset):
    """
    Dataset con augmentación temporal por ventanas deslizantes.
    
    CAMBIO CLAVE respecto a versión anterior:
    - Antes: 1 muestra por usuario, target = val
    - Ahora: múltiples muestras por usuario, targets = cualquier producto
      del historial (siguiendo el orden temporal)
    
    Esto previene overfitting al target único y enseña al modelo a
    predecir el "siguiente producto" en general, no un producto específico.
    
    Práctica estándar en SASRec, BERT4Rec, GRU4Rec.
    """
    def __init__(self, historial, pid2idx, seq_len=SEQ_LEN, n_neg=N_NEG_TRAIN,
                 max_muestras_por_usuario=20):
        """
        Args:
            historial: DataFrame con columnas train, val, test
            pid2idx: mapeo product_id -> idx
            seq_len: longitud de la secuencia de entrada (10)
            n_neg: negativos por muestra (4)
            max_muestras_por_usuario: tope superior para evitar usuarios
                con historial enorme dominen el dataset (20)
        """
        self.seq_len = seq_len
        self.n_neg = n_neg
        self.pid2idx = pid2idx
        self.todos_pids = list(pid2idx.keys())
        
        self.muestras = []
        
        for _, row in historial.iterrows():
            train_seq = row['train']
            val_pid = row['val']
            
            # Secuencia completa para entrenamiento: train + val
            # (NO incluimos test — queda completamente reservado)
            full_seq = list(train_seq) + [val_pid]
            
            if len(full_seq) < 2:
                continue
            
            # Items del usuario para excluir como negativos
            items_usuario = set(full_seq) | {row['test']}
            
            # Generar ventanas deslizantes:
            # Para cada posición t en [1, len(full_seq)-1]:
            #   - input:  full_seq[max(0, t-seq_len) : t]  (con padding si es corto)
            #   - target: full_seq[t]
            
            # Limitar el número de muestras por usuario para balancear
            n_pos_validas = len(full_seq) - 1  # cantidad de targets posibles
            
            if n_pos_validas <= max_muestras_por_usuario:
                # Usar todas las ventanas
                target_indices = range(1, len(full_seq))
            else:
                # Submuestrear ventanas (siempre incluir las más recientes)
                # Tomar las últimas max_muestras_por_usuario
                target_indices = range(
                    len(full_seq) - max_muestras_por_usuario,
                    len(full_seq)
                )
            
            for t in target_indices:
                # Input: ventana deslizante hacia atrás desde posición t
                start = max(0, t - seq_len)
                window = full_seq[start:t]
                
                # Padding izquierda si es corta
                if len(window) < seq_len:
                    window = [0] * (seq_len - len(window)) + window
                
                seq_idx = [pid2idx.get(p, 0) for p in window]
                target_pid = full_seq[t]
                
                if target_pid not in pid2idx:
                    continue
                
                target_idx = pid2idx[target_pid]
                self.muestras.append((seq_idx, target_idx, items_usuario))
        
        print(f"Muestras de entrenamiento (con augmentación): {len(self.muestras):,}")
        print(f"  (vs sin augmentación: {len(historial):,} — multiplicador ~{len(self.muestras)/len(historial):.1f}x)")
    
    def __len__(self):
        return len(self.muestras)
    
    def __getitem__(self, idx):
        seq_idx, pos_idx, items_usuario = self.muestras[idx]
        
        negs = []
        while len(negs) < self.n_neg:
            neg = random.choice(self.todos_pids)
            if neg not in items_usuario:
                negs.append(self.pid2idx[neg])
        
        return (
            torch.tensor(seq_idx, dtype=torch.long),
            torch.tensor(pos_idx, dtype=torch.long),
            torch.tensor(negs, dtype=torch.long)
        )


# ── BPR Loss real ──
def bpr_loss(model, seq, pos, negs, device, l2_reg=1e-5):
    """
    Bayesian Personalized Ranking Loss.
    
    L_BPR = -log σ(score_pos - score_neg) + λ ||θ||²
    
    Diferencia clave con BCE pointwise:
    - BPR maximiza la DIFERENCIA (score_pos - score_neg)
    - BCE puntual fuerza score_pos→1 y score_neg→0 independientemente
    
    BPR está mejor alineado con las métricas de ranking (HR, MRR, NDCG).
    """
    perfil = model(seq.to(device))                       # (batch, emb_dim) ya L2-normalizado
    emb_pos = F.normalize(model.embedding(pos.to(device)), dim=-1)
    emb_neg = F.normalize(model.embedding(negs.to(device)), dim=-1)
    
    # Scores de similitud coseno
    score_pos = (perfil * emb_pos).sum(dim=-1)           # (batch,)
    score_neg = torch.bmm(emb_neg, perfil.unsqueeze(-1)).squeeze(-1)  # (batch, n_neg)
    
    # BPR: log-sigmoid de la diferencia
    diff = score_pos.unsqueeze(1) - score_neg            # (batch, n_neg)
    loss = -F.logsigmoid(diff).mean()
    
    # Regularización L2 explícita (AdamW también la aplica pero esto refuerza)
    if l2_reg > 0:
        reg = (perfil.pow(2).mean() + emb_pos.pow(2).mean() + emb_neg.pow(2).mean())
        loss = loss + l2_reg * reg
    
    return loss


# ── Evaluación con negativos fijos (BATCHED — rápida) ──
def evaluar_modelo(model, historial, columna, negativos_dict, pid2idx, device,
                   K=TOP_K, batch_size=2048):
    """
    Evaluación leave-one-out BATCHED para máxima velocidad en GPU.
    
    Para cada usuario, el target compite contra sus 99 negativos pre-generados.
    
    OPTIMIZACIÓN clave vs versión anterior:
    - Procesa usuarios en batches de 2048 (vs 1 por iteración)
    - Pre-computa embeddings del catálogo UNA vez
    - Vectoriza ranking con operaciones de torch en GPU
    - Reduce eval de 175s a ~3s por época
    
    Returns: dict con HR@K, MRR@K, NDCG@K globales y no-recompras
    """
    model.eval()
    
    with torch.no_grad():
        # Pre-computar embeddings normalizados del catálogo en GPU
        all_embs_np = model.get_item_embeddings(normalized=True)
        all_embs = torch.from_numpy(all_embs_np).to(device)  # (n_productos, emb_dim)
    
    # Pre-construir secuencias y targets para todos los usuarios válidos
    seqs_list, pos_list, negs_list, recompra_list = [], [], [], []
    
    for _, row in historial.iterrows():
        user_id = int(row['user_id'])
        positivo = row[columna]
        
        if positivo not in pid2idx or user_id not in negativos_dict:
            continue
        
        seq = row['train'][-SEQ_LEN:]
        seq = [0] * (SEQ_LEN - len(seq)) + seq
        seq_idx = [pid2idx.get(p, 0) for p in seq]
        pos_idx = pid2idx[positivo] - 1  # -1 porque all_embs excluye padding
        negs_idx = [pid2idx[n] - 1 for n in negativos_dict[user_id]]
        es_recompra = positivo in set(row['train'])
        
        seqs_list.append(seq_idx)
        pos_list.append(pos_idx)
        negs_list.append(negs_idx)
        recompra_list.append(es_recompra)
    
    n_total = len(seqs_list)
    if n_total == 0:
        return {"HR@10": 0, "MRR@10": 0, "NDCG@10": 0, "n_usuarios": 0,
                "HR@10_no_recompra": 0, "MRR@10_no_recompra": 0,
                "NDCG@10_no_recompra": 0, "n_no_recompra": 0}
    
    # Convertir a tensores
    seqs_tensor = torch.tensor(seqs_list, dtype=torch.long)
    pos_tensor = torch.tensor(pos_list, dtype=torch.long)
    negs_tensor = torch.tensor(negs_list, dtype=torch.long)
    recompra_array = np.array(recompra_list, dtype=bool)
    
    # Procesar en batches
    hits = mrr = ndcg = 0
    hits_nr = mrr_nr = ndcg_nr = 0
    total_nr = recompra_array.sum() ^ recompra_array.size  # truco: total - recompras
    total_nr = (~recompra_array).sum()
    
    with torch.no_grad():
        for i in range(0, n_total, batch_size):
            j = min(i + batch_size, n_total)
            
            batch_seqs = seqs_tensor[i:j].to(device)               # (B, seq_len)
            batch_pos = pos_tensor[i:j].to(device)                 # (B,)
            batch_negs = negs_tensor[i:j].to(device)               # (B, 99)
            batch_recompra = recompra_array[i:j]
            
            # Perfil de usuario para todo el batch
            perfiles = model(batch_seqs)                           # (B, emb_dim)
            
            # Embeddings del positivo
            emb_pos = all_embs[batch_pos]                          # (B, emb_dim)
            
            # Embeddings de negativos: (B, 99, emb_dim)
            emb_negs = all_embs[batch_negs.view(-1)].view(j - i, -1, all_embs.size(1))
            
            # Score positivo: (B,)
            score_pos = (perfiles * emb_pos).sum(dim=-1)
            
            # Scores negativos: (B, 99)
            score_negs = torch.bmm(emb_negs, perfiles.unsqueeze(-1)).squeeze(-1)
            
            # Concatenar todos los candidatos: positivo al final (índice 99)
            all_scores = torch.cat([score_negs, score_pos.unsqueeze(1)], dim=1)  # (B, 100)
            
            # Ranking: posición del positivo (índice 99 en la lista de candidatos)
            # rank = 1 + (cuántos negativos tienen score >= positivo)
            ranks = (all_scores[:, :-1] >= score_pos.unsqueeze(1)).sum(dim=1) + 1  # (B,)
            ranks = ranks.cpu().numpy()
            
            # Métricas por usuario en el batch
            within_k = ranks <= K
            hits += within_k.sum()
            mrr_batch = np.where(within_k, 1.0 / ranks, 0).sum()
            ndcg_batch = np.where(within_k, 1.0 / np.log2(ranks + 1), 0).sum()
            mrr += mrr_batch
            ndcg += ndcg_batch
            
            # Métricas no-recompras
            mask_nr = ~batch_recompra & within_k
            hits_nr += mask_nr.sum()
            mrr_nr += np.where(mask_nr, 1.0 / ranks, 0).sum()
            ndcg_nr += np.where(mask_nr, 1.0 / np.log2(ranks + 1), 0).sum()
    
    return {
        "HR@10":    float(hits / n_total),
        "MRR@10":   float(mrr / n_total),
        "NDCG@10":  float(ndcg / n_total),
        "n_usuarios": int(n_total),
        "HR@10_no_recompra":   float(hits_nr / max(total_nr, 1)),
        "MRR@10_no_recompra":  float(mrr_nr / max(total_nr, 1)),
        "NDCG@10_no_recompra": float(ndcg_nr / max(total_nr, 1)),
        "n_no_recompra": int(total_nr)
    }


def entrenar_modelo(continuar_de_checkpoint=False, max_epochs=EPOCHS):
    """
    Entrenamiento principal del modelo.
    
    Args:
        continuar_de_checkpoint: si True, carga el checkpoint existente
        max_epochs: máximo de épocas
    """
    print("=" * 70)
    print("ENTRENAMIENTO DEL MODELO CNN1DRecommender CON BPR LOSS")
    print("=" * 70)
    
    set_seed(SEED)
    
    # ── Cargar datos ──
    print("\nCargando datos...")
    historial = pd.read_pickle(HISTORIAL_PATH)
    emb_matrix = np.load(EMBEDDINGS_PATH)
    producto_ids = np.load(PRODUCT_IDS_PATH)
    pid2idx = {int(pid): i+1 for i, pid in enumerate(producto_ids)}
    n_productos = len(producto_ids)
    
    with open(NEGATIVOS_VAL, 'rb') as f:
        neg_val = pickle.load(f)
    with open(NEGATIVOS_TEST, 'rb') as f:
        neg_test = pickle.load(f)
    
    print(f"  Usuarios:   {len(historial):,}")
    print(f"  Productos:  {n_productos:,}")
    print(f"  Neg. val:   {len(neg_val):,}")
    print(f"  Neg. test:  {len(neg_test):,}")
    
    # ── Crear modelo ──
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDispositivo: {device}")
    
    model = CNN1DRecommender(
        n_productos=n_productos,
        emb_dim=EMB_DIM,
        n_filters=N_FILTERS,
        dropout=DROPOUT,
        seq_len=SEQ_LEN
    )
    model.init_embeddings(emb_matrix)
    model = model.to(device)
    print(f"Parámetros: {model.count_parameters():,}")
    
    # ── Dataset y DataLoader ──
    dataset = InstacartDataset(historial, pid2idx)
    dataloader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=True
    )
    print(f"Batches por época: {len(dataloader):,}")
    
    # ── Optimizer + Scheduler ──
    # AdamW: weight_decay separado del momento (L2 verdadera)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    # ReduceLROnPlateau monitoreando HR@10 (maximize)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5
    )
    
    # ── State de entrenamiento ──
    start_epoch = 1
    mejor_hr10 = 0.0
    paciencia = 0
    historia = {"train_loss": [], "val_HR10": [], "val_MRR10": [], "val_NDCG10": [], "lr": []}
    
    # Cargar checkpoint si existe y se pide
    if continuar_de_checkpoint and MODELO_BEST.exists():
        print(f"\nCargando checkpoint: {MODELO_BEST}")
        ckpt = torch.load(MODELO_BEST, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if 'scheduler_state_dict' in ckpt:
            scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch = ckpt.get('epoch', 0) + 1
        mejor_hr10 = ckpt.get('mejor_val_hr10', 0.0)
        print(f"  Continuando desde época {start_epoch}, mejor HR@10 val = {mejor_hr10:.4f}")
    
    # ── MLflow tracking ──
    mlflow.set_experiment("tesis-bpe-cnn1d")
    
    with mlflow.start_run(run_name=f"CNN1D_BPR_v_final"):
        mlflow.log_params({
            "loss": "BPR",
            "optimizer": "AdamW",
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "batch_size": BATCH_SIZE,
            "n_filters": N_FILTERS,
            "dropout": DROPOUT,
            "seq_len": SEQ_LEN,
            "n_neg_train": N_NEG_TRAIN,
            "n_neg_eval": N_NEG_EVAL,
            "max_epochs": max_epochs,
            "patience": PATIENCE,
            "eval_every": EVAL_EVERY,
            "seed": SEED,
            "vocab_bpe": 8000,
            "emb_dim": EMB_DIM,
            "padding": "same",
            "fasttext_modelo": "wiki-news-300d-1M-subword.bin"
        })
        
        # ── Loop de entrenamiento ──
        for epoch in range(start_epoch, max_epochs + 1):
            model.train()
            total_loss = 0
            t0 = time.time()
            
            pbar = tqdm(dataloader, desc=f"Ep {epoch:3d}/{max_epochs}", leave=False)
            for seq, pos, negs in pbar:
                optimizer.zero_grad()
                loss = bpr_loss(model, seq, pos, negs, device)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
            avg_loss = total_loss / len(dataloader)
            t_train = time.time() - t0
            
            # ── Evaluación periódica en VAL ──
            if epoch % EVAL_EVERY == 0 or epoch == 1 or epoch == max_epochs:
                t0 = time.time()
                metrics_val = evaluar_modelo(model, historial, 'val', neg_val, pid2idx, device)
                t_eval = time.time() - t0
                lr_actual = optimizer.param_groups[0]['lr']
                
                historia["train_loss"].append(avg_loss)
                historia["val_HR10"].append(metrics_val["HR@10"])
                historia["val_MRR10"].append(metrics_val["MRR@10"])
                historia["val_NDCG10"].append(metrics_val["NDCG@10"])
                historia["lr"].append(lr_actual)
                
                print(f"Ep {epoch:3d}/{max_epochs} | "
                      f"Loss {avg_loss:.4f} | "
                      f"val HR@10 {metrics_val['HR@10']:.4f} "
                      f"MRR@10 {metrics_val['MRR@10']:.4f} "
                      f"NDCG@10 {metrics_val['NDCG@10']:.4f} | "
                      f"LR {lr_actual:.2e} | "
                      f"t_tr {t_train:.1f}s t_ev {t_eval:.1f}s")
                
                mlflow.log_metrics({
                    "train_loss": avg_loss,
                    "val_HR10": metrics_val["HR@10"],
                    "val_MRR10": metrics_val["MRR@10"],
                    "val_NDCG10": metrics_val["NDCG@10"],
                    "val_HR10_no_recompra": metrics_val["HR@10_no_recompra"],
                    "lr": lr_actual,
                    "t_train": t_train,
                    "t_eval": t_eval
                }, step=epoch)
                
                # Step del scheduler con HR@10 (mode='max')
                scheduler.step(metrics_val["HR@10"])
                
                # ── Selección de mejor modelo ──
                if metrics_val["HR@10"] > mejor_hr10:
                    mejor_hr10 = metrics_val["HR@10"]
                    paciencia = 0
                    
                    # Guardar checkpoint COMPLETO
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'mejor_val_hr10': mejor_hr10,
                        'val_metrics': metrics_val,
                    }, MODELO_BEST)
                    print(f"    ✅ Mejor modelo guardado (val HR@10 = {mejor_hr10:.4f})")
                else:
                    paciencia += EVAL_EVERY
                    if paciencia >= PATIENCE:
                        print(f"\n⏹ Early stopping en época {epoch} (sin mejora por {paciencia} épocas)")
                        break
            else:
                # Épocas sin eval: solo loguear loss
                mlflow.log_metric("train_loss", avg_loss, step=epoch)
        
        # ── Evaluación final sobre TEST con el MEJOR modelo ──
        print("\n" + "=" * 70)
        print("EVALUACIÓN FINAL SOBRE TEST")
        print("=" * 70)
        
        print(f"Cargando mejor modelo (val HR@10 = {mejor_hr10:.4f})...")
        ckpt = torch.load(MODELO_BEST, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        
        print("Evaluando en TEST...")
        metrics_test = evaluar_modelo(model, historial, 'test', neg_test, pid2idx, device)
        
        print(f"\nResultados sobre TEST:")
        print(f"  HR@10:   {metrics_test['HR@10']:.4f}  (sobre {metrics_test['n_usuarios']:,} usuarios)")
        print(f"  MRR@10:  {metrics_test['MRR@10']:.4f}")
        print(f"  NDCG@10: {metrics_test['NDCG@10']:.4f}")
        print(f"\n  Métricas SOLO sobre no-recompras (predicción genuina):")
        print(f"  HR@10:   {metrics_test['HR@10_no_recompra']:.4f}  (sobre {metrics_test['n_no_recompra']:,} usuarios)")
        print(f"  MRR@10:  {metrics_test['MRR@10_no_recompra']:.4f}")
        print(f"  NDCG@10: {metrics_test['NDCG@10_no_recompra']:.4f}")
        
        mlflow.log_metrics({
            "test_HR10": metrics_test["HR@10"],
            "test_MRR10": metrics_test["MRR@10"],
            "test_NDCG10": metrics_test["NDCG@10"],
            "test_HR10_no_recompra": metrics_test["HR@10_no_recompra"],
            "test_MRR10_no_recompra": metrics_test["MRR@10_no_recompra"],
            "test_NDCG10_no_recompra": metrics_test["NDCG@10_no_recompra"],
        })
        
        # Guardar resultados finales
        resultados = {
            "modelo": "CNN1DRecommender_BPE_FastText_v_final",
            "configuracion": {
                "loss": "BPR",
                "optimizer": "AdamW",
                "lr": LEARNING_RATE,
                "batch_size": BATCH_SIZE,
                "n_filters": N_FILTERS,
                "dropout": DROPOUT,
                "epochs_max": max_epochs,
                "eval_every": EVAL_EVERY,
                "epoca_seleccionada": ckpt['epoch']
            },
            "validation": ckpt['val_metrics'],
            "test": metrics_test,
            "historia": historia
        }
        
        out = RESULTS / "resultados_modelo_final.json"
        with open(out, 'w') as f:
            json.dump(resultados, f, indent=2, default=float)
        print(f"\n✅ Resultados guardados: {out}")
    
    return resultados


if __name__ == "__main__":
    resultados = entrenar_modelo(continuar_de_checkpoint=False)
