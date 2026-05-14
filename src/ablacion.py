"""
Estudio de ablación: cuantifica la contribución individual de cada componente.

Variantes evaluadas:
1. Sin BPE:        tokenización por palabras completas (split por espacios)
2. Sin FastText:   inicialización aleatoria de embeddings
3. Kernel único:   solo conv k=5 (sin multi-escala)
4. Completo:       BPE + FastText + kernels k=3,5,7 (ya entrenado)

Protocolo:
- MISMAS condiciones: datos, negativos fijos, hiperparámetros, épocas
- MISMA semilla para reproducibilidad
- Selección de mejor modelo por HR@10 en validación
- Evaluación final en test
"""
import pickle
import random
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from tqdm import tqdm
import fasttext

import sys
sys.path.append(str(Path(__file__).parent))
from config import (
    HISTORIAL_PATH, PRODUCT_IDS_PATH, EMBEDDINGS_PATH,
    TOKENIZER_PATH, FASTTEXT_BIN,
    NEGATIVOS_VAL, NEGATIVOS_TEST,
    EXPERIMENTS, RESULTS, DATA_PROC,
    EMB_DIM, N_FILTERS, SEQ_LEN, BATCH_SIZE,
    LEARNING_RATE, WEIGHT_DECAY, TOP_K, SEED,
    N_NEG_TRAIN, N_NEG_EVAL, EVAL_EVERY
)
from training import (InstacartDataset, bpr_loss, evaluar_modelo, set_seed)
from tokenizers import Tokenizer


# ── Modelo de ablación configurable ──
class CNN1DAblacion(nn.Module):
    """
    CNN1D configurable para ablación.
    Permite variar el número y tamaño de kernels.
    """
    def __init__(self, n_productos, emb_dim=EMB_DIM, n_filters=N_FILTERS,
                 dropout=0.4, kernels=[3, 5, 7]):
        super().__init__()
        self.kernels = kernels
        self.emb_dim = emb_dim
        
        self.embedding = nn.Embedding(n_productos + 1, emb_dim, padding_idx=0)
        
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(emb_dim, n_filters, kernel_size=k, padding=k//2),
                nn.BatchNorm1d(n_filters),
                nn.ReLU(),
                nn.Dropout1d(dropout)
            ) for k in kernels
        ])
        
        self.projection = nn.Linear(n_filters * len(kernels), emb_dim)
    
    def forward(self, x, return_activations=False):
        emb = self.embedding(x).permute(0, 2, 1)
        
        h_list = [conv(emb) for conv in self.convs]
        
        activations = None
        if return_activations:
            activations = {f'conv{k}': h.detach()
                          for k, h in zip(self.kernels, h_list)}
        
        pooled = [h.mean(dim=2) for h in h_list]
        h = torch.cat(pooled, dim=1)
        out = F.normalize(self.projection(h), dim=-1)
        
        if return_activations:
            return out, activations
        return out
    
    def init_embeddings(self, embedding_matrix):
        with torch.no_grad():
            self.embedding.weight[1:] = torch.FloatTensor(embedding_matrix)
            self.embedding.weight[0].zero_()
        print(f"  Embeddings inicializados: {embedding_matrix.shape}")
    
    def get_item_embeddings(self, normalized=True):
        with torch.no_grad():
            embs = self.embedding.weight[1:].detach().cpu().numpy()
            if normalized:
                norms = (embs ** 2).sum(axis=1, keepdims=True) ** 0.5
                embs = embs / (norms + 1e-8)
        return embs
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def construir_embeddings_palabras(products, ft_model, tokenizer_path):
    """
    Variante SIN BPE: tokenización por palabras completas.
    Equivale a split() por espacios.
    """
    DIM = EMB_DIM
    embs = []
    for _, row in products.iterrows():
        palabras = row['product_name'].lower().split()
        vecs = [ft_model.get_word_vector(p) for p in palabras if p]
        if vecs:
            v = np.mean(vecs, axis=0)
        else:
            v = np.zeros(DIM, dtype=np.float32)
        embs.append(v)
    return np.array(embs, dtype=np.float32)


def construir_embeddings_aleatorio(n_productos, emb_dim=EMB_DIM, seed=SEED):
    """
    Variante SIN FastText: inicialización aleatoria.
    """
    rng = np.random.RandomState(seed)
    return rng.normal(0, 0.1, size=(n_productos, emb_dim)).astype(np.float32)


def entrenar_variante(nombre, emb_matrix, kernels, historial, pid2idx,
                       neg_val, neg_test, n_productos, device,
                       epochs=60, eval_every=5):
    """Entrena una variante del modelo y devuelve métricas en test."""
    print(f"\n{'='*60}")
    print(f"VARIANTE: {nombre}")
    print(f"{'='*60}")
    print(f"  Kernels: {kernels}")
    print(f"  Embedding shape: {emb_matrix.shape}")
    
    set_seed(SEED)
    
    # Crear modelo
    model = CNN1DAblacion(n_productos=n_productos, kernels=kernels)
    model.init_embeddings(emb_matrix)
    model = model.to(device)
    print(f"  Parámetros: {model.count_parameters():,}")
    
    # Dataset y DataLoader
    dataset = InstacartDataset(historial, pid2idx)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                             num_workers=4, pin_memory=True)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=3, factor=0.5)
    
    mejor_hr10_val = 0.0
    mejor_state = None
    paciencia = 0
    
    # Entrenamiento
    t_total = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        
        for seq, pos, negs in tqdm(dataloader,
                                    desc=f"  Ep {epoch:2d}/{epochs}",
                                    leave=False):
            optimizer.zero_grad()
            loss = bpr_loss(model, seq, pos, negs, device)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        
        if epoch % eval_every == 0 or epoch == 1 or epoch == epochs:
            metrics_val = evaluar_modelo(
                model, historial, 'val', neg_val, pid2idx, device)
            lr_actual = optimizer.param_groups[0]['lr']
            
            print(f"  Ep {epoch:2d}/{epochs} | Loss {avg_loss:.4f} | "
                  f"val HR@10 {metrics_val['HR@10']:.4f} | LR {lr_actual:.2e}")
            
            scheduler.step(metrics_val['HR@10'])
            
            if metrics_val['HR@10'] > mejor_hr10_val:
                mejor_hr10_val = metrics_val['HR@10']
                mejor_state = {k: v.clone() for k, v in model.state_dict().items()}
                paciencia = 0
                print(f"    ✅ Mejor val HR@10 = {mejor_hr10_val:.4f}")
            else:
                paciencia += eval_every
                if paciencia >= 10:
                    print(f"  ⏹ Early stopping en época {epoch}")
                    break
    
    t_entrenamiento = time.time() - t_total
    print(f"\n  Tiempo total: {t_entrenamiento/60:.1f} min")
    
    # Cargar mejor modelo y evaluar en test
    model.load_state_dict(mejor_state)
    metrics_test = evaluar_modelo(
        model, historial, 'test', neg_test, pid2idx, device)
    
    print(f"\n  Resultados en TEST:")
    print(f"    HR@10:   {metrics_test['HR@10']:.4f}")
    print(f"    MRR@10:  {metrics_test['MRR@10']:.4f}")
    print(f"    NDCG@10: {metrics_test['NDCG@10']:.4f}")
    
    # Guardar checkpoint de esta variante
    ckpt_path = EXPERIMENTS / f"ablacion_{nombre.replace(' ', '_').replace('+', 'plus')}.pt"
    torch.save({'model_state_dict': mejor_state,
                'val_hr10': mejor_hr10_val,
                'test_metrics': metrics_test,
                'nombre': nombre}, ckpt_path)
    
    return {
        "nombre": nombre,
        "kernels": kernels,
        "val_HR10": float(mejor_hr10_val),
        "test_HR10": float(metrics_test['HR@10']),
        "test_MRR10": float(metrics_test['MRR@10']),
        "test_NDCG10": float(metrics_test['NDCG@10']),
        "test_HR10_nr": float(metrics_test['HR@10_no_recompra']),
        "tiempo_min": round(t_entrenamiento / 60, 1)
    }


def ejecutar_ablacion():
    """Ejecuta el estudio de ablación completo."""
    print("=" * 70)
    print("ESTUDIO DE ABLACIÓN")
    print("=" * 70)
    
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")
    
    # Cargar datos comunes
    print("\nCargando datos...")
    historial = pd.read_pickle(HISTORIAL_PATH)
    producto_ids = np.load(PRODUCT_IDS_PATH)
    pid2idx = {int(pid): i+1 for i, pid in enumerate(producto_ids)}
    n_productos = len(producto_ids)
    products = pd.read_csv(DATA_PROC / "products_filtrado.csv")
    
    with open(NEGATIVOS_VAL, 'rb') as f:
        neg_val = pickle.load(f)
    with open(NEGATIVOS_TEST, 'rb') as f:
        neg_test = pickle.load(f)
    
    # Cargar FastText (necesario para variantes con BPE y sin BPE)
    print("Cargando FastText .bin...")
    ft_model = fasttext.load_model(str(FASTTEXT_BIN))
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    
    # Pre-construir embeddings para variantes
    print("\nConstruyendo embeddings para cada variante...")
    
    # Variante completa: BPE + FastText (ya está en disco)
    emb_bpe_ft = np.load(EMBEDDINGS_PATH)
    print(f"  BPE + FastText:    {emb_bpe_ft.shape} (cargado de disco)")
    
    # Sin BPE: palabras completas + FastText
    print("  Sin BPE (palabras completas + FastText)... ", end="")
    emb_word_ft = construir_embeddings_palabras(products, ft_model, TOKENIZER_PATH)
    print(f"{emb_word_ft.shape}")
    
    # Sin FastText: aleatorio
    emb_aleatorio = construir_embeddings_aleatorio(n_productos)
    print(f"  Sin FastText (aleatorio):  {emb_aleatorio.shape}")
    
    # Liberar FastText (ya no lo necesitamos para el entrenamiento)
    del ft_model
    torch.cuda.empty_cache() if device.type == "cuda" else None
    
    # ── Entrenar las 4 variantes ──
    EPOCHS_ABLACION = 40  # menos épocas para ablación (ya conocemos el óptimo ~60)
    EVAL_CADA = 5
    
    print(f"\nConfiguración de ablación:")
    print(f"  Épocas: {EPOCHS_ABLACION}")
    print(f"  Eval cada: {EVAL_CADA} épocas")
    print(f"  Mismos negativos fijos para todas las variantes")
    
    resultados = {}
    
    # 1. Sin BPE (palabras completas + FastText + multi-escala)
    resultados["sin_bpe"] = entrenar_variante(
        nombre="Sin BPE (palabras completas)",
        emb_matrix=emb_word_ft,
        kernels=[3, 5, 7],
        historial=historial, pid2idx=pid2idx,
        neg_val=neg_val, neg_test=neg_test,
        n_productos=n_productos, device=device,
        epochs=EPOCHS_ABLACION, eval_every=EVAL_CADA
    )
    
    # 2. Sin FastText (BPE + aleatorio + multi-escala)
    resultados["sin_fasttext"] = entrenar_variante(
        nombre="Sin FastText (aleatorio)",
        emb_matrix=emb_aleatorio,
        kernels=[3, 5, 7],
        historial=historial, pid2idx=pid2idx,
        neg_val=neg_val, neg_test=neg_test,
        n_productos=n_productos, device=device,
        epochs=EPOCHS_ABLACION, eval_every=EVAL_CADA
    )
    
    # 3. Kernel único k=5 (BPE + FastText + solo k=5)
    resultados["kernel_unico"] = entrenar_variante(
        nombre="Kernel único k=5",
        emb_matrix=emb_bpe_ft,
        kernels=[5],
        historial=historial, pid2idx=pid2idx,
        neg_val=neg_val, neg_test=neg_test,
        n_productos=n_productos, device=device,
        epochs=EPOCHS_ABLACION, eval_every=EVAL_CADA
    )
    
    # 4. Completo: BPE + FastText + multi-escala
    resultados["completo"] = entrenar_variante(
        nombre="Completo (BPE + FastText + k=3,5,7)",
        emb_matrix=emb_bpe_ft,
        kernels=[3, 5, 7],
        historial=historial, pid2idx=pid2idx,
        neg_val=neg_val, neg_test=neg_test,
        n_productos=n_productos, device=device,
        epochs=EPOCHS_ABLACION, eval_every=EVAL_CADA
    )
    
    # ── Tabla de resultados ──
    print("\n" + "=" * 70)
    print("TABLA DE ABLACIÓN")
    print("=" * 70)
    print(f"\n{'Variante':<35} {'HR@10':>8} {'MRR@10':>8} {'NDCG@10':>9} {'Tiempo':>8}")
    print("-" * 75)
    
    completo_hr = resultados["completo"]["test_HR10"]
    for key, res in resultados.items():
        delta = res['test_HR10'] - completo_hr
        delta_str = f"({delta:+.4f})" if key != "completo" else "(base)"
        print(f"{res['nombre']:<35} {res['test_HR10']:>8.4f} "
              f"{res['test_MRR10']:>8.4f} {res['test_NDCG10']:>9.4f} "
              f"{res['tiempo_min']:>6.1f}m  {delta_str}")
    
    # Guardar
    out = RESULTS / "ablacion.json"
    with open(out, 'w') as f:
        json.dump(resultados, f, indent=2)
    print(f"\n✅ Resultados guardados: {out}")
    
    return resultados


if __name__ == "__main__":
    resultados = ejecutar_ablacion()
