"""
Experimento de explicabilidad mediante activaciones CNN.

Para cada usuario de la muestra:
1. Obtiene el perfil via forward pass con return_activations=True
2. Calcula importancia por posición del historial:
   imp(t) = promedio de activaciones absolutas en conv3/5/7 para posición t
3. Normaliza para obtener distribución de importancia
4. Calcula ratio de concentración: max/min

Esto demuestra que la CNN selecciona activamente los productos más
relevantes del historial en lugar de pesar todas las posiciones igual.
"""
import json
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent))
from config import (
    HISTORIAL_PATH, EMBEDDINGS_PATH, PRODUCT_IDS_PATH,
    MODELO_BEST, RESULTS, DATA_PROC,
    EMB_DIM, N_FILTERS, DROPOUT, SEQ_LEN, SEED,
    N_FILTERS, TOP_K
)
from model import CNN1DRecommender


def calcular_importancia_usuario(model, seq_idx, device):
    """
    Calcula el vector de importancia por posición del historial.
    
    Usa return_activations=True para obtener los mapas de activación
    de los 3 bloques convolucionales (todos de tamaño seq_len=10 por padding=same).
    
    importancia[t] = promedio de |activaciones| en posición t sobre los 3 bloques
    """
    seq_t = torch.tensor([seq_idx], dtype=torch.long).to(device)
    
    with torch.no_grad():
        perfil, activations = model(seq_t, return_activations=True)
    
    # Cada activación tiene shape (1, n_filters, seq_len) = (1, 256, 10)
    # Promediamos sobre canales (dim=1) para obtener importancia por posición
    imp3 = activations['conv3'][0].abs().mean(dim=0).cpu().numpy()  # (10,)
    imp5 = activations['conv5'][0].abs().mean(dim=0).cpu().numpy()
    imp7 = activations['conv7'][0].abs().mean(dim=0).cpu().numpy()
    
    # Promedio de los 3 bloques
    importancia = (imp3 + imp5 + imp7) / 3.0  # (10,)
    
    # Normalizar para obtener distribución
    total = importancia.sum()
    if total > 1e-8:
        importancia = importancia / total
    
    return importancia, perfil.cpu().numpy()[0]


def ejecutar_explicabilidad(n_usuarios=500):
    """Ejecuta el análisis de explicabilidad sobre n_usuarios."""
    print("=" * 70)
    print(f"EXPERIMENTO DE EXPLICABILIDAD (n={n_usuarios} usuarios)")
    print("=" * 70)
    
    random.seed(SEED)
    np.random.seed(SEED)
    
    # Cargar datos
    print("\nCargando datos...")
    historial  = pd.read_pickle(HISTORIAL_PATH)
    emb_matrix = np.load(EMBEDDINGS_PATH)
    producto_ids = np.load(PRODUCT_IDS_PATH)
    pid2idx    = {int(pid): i+1 for i, pid in enumerate(producto_ids)}
    products   = pd.read_csv(DATA_PROC / "products_filtrado.csv")
    pid2name   = dict(zip(products['product_id'], products['product_name']))
    
    # Cargar modelo
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")
    
    model = CNN1DRecommender(
        n_productos=len(producto_ids),
        emb_dim=EMB_DIM, n_filters=N_FILTERS, dropout=DROPOUT
    )
    model.init_embeddings(emb_matrix)
    model = model.to(device)
    
    ckpt = torch.load(MODELO_BEST, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f"Modelo cargado: época {ckpt['epoch']}")
    
    # Pre-computar embeddings del catálogo
    all_embs = model.get_item_embeddings(normalized=True)
    
    # Muestra de usuarios
    muestra = historial.sample(n=n_usuarios, random_state=SEED)
    
    # Análisis global
    ratios = []
    importancias_promedio = np.zeros(SEQ_LEN)
    
    # Para ejemplos cualitativos
    ejemplos_cualitativos = []
    n_ejemplos = 10
    indices_ejemplo = set(range(0, n_usuarios, n_usuarios // n_ejemplos))
    
    print(f"\nAnalizando {n_usuarios} usuarios...")
    
    for i, (_, row) in enumerate(tqdm(muestra.iterrows(), total=n_usuarios)):
        # Construir secuencia
        seq = row['train'][-SEQ_LEN:]
        seq_real = list(seq)  # productos reales
        seq = [0] * (SEQ_LEN - len(seq)) + seq
        seq_idx = [pid2idx.get(p, 0) for p in seq]
        
        # Posiciones no-padding
        no_pad = [j for j, idx in enumerate(seq_idx) if idx != 0]
        if len(no_pad) < 2:
            continue
        
        # Calcular importancia
        importancia, perfil = calcular_importancia_usuario(model, seq_idx, device)
        
        # Solo considerar posiciones no-padding para el ratio
        imp_no_pad = importancia[no_pad]
        imp_max = imp_no_pad.max()
        imp_min = imp_no_pad.min()
        
        if imp_min > 1e-6:
            ratio = imp_max / imp_min
            ratios.append(ratio)
        
        # Acumular importancia promedio
        importancias_promedio += importancia
        
        # Top-3 recomendaciones
        scores = all_embs @ perfil
        top3_idx = np.argsort(-scores)[:3]
        top3_pids = [int(producto_ids[idx]) for idx in top3_idx]
        top3_nombres = [pid2name.get(p, f"ID:{p}") for p in top3_pids]
        
        # Ejemplo cualitativo
        if i in indices_ejemplo:
            pos_mas_influyente = no_pad[np.argmax(imp_no_pad)]
            prod_influyente = seq_real[pos_mas_influyente - (SEQ_LEN - len(seq_real))] \
                if pos_mas_influyente >= (SEQ_LEN - len(seq_real)) else None
            
            ejemplos_cualitativos.append({
                "usuario_idx": i,
                "historial_ultimos_5": [pid2name.get(p, f"ID:{p}")
                                         for p in seq_real[-5:]],
                "importancia_posiciones": importancia.tolist(),
                "posicion_mas_influyente": int(pos_mas_influyente + 1),
                "producto_mas_influyente": pid2name.get(prod_influyente, "")
                    if prod_influyente else "",
                "importancia_max": round(float(imp_max), 4),
                "importancia_min": round(float(imp_min), 4),
                "ratio": round(float(imp_max / max(imp_min, 1e-6)), 1),
                "top3_recomendaciones": top3_nombres
            })
    
    # Normalizar importancias promedio
    importancias_promedio /= n_usuarios
    importancias_promedio /= (importancias_promedio.sum() + 1e-8)
    
    # Estadísticas del ratio
    ratio_promedio = float(np.mean(ratios))
    ratio_mediana  = float(np.median(ratios))
    ratio_max      = float(np.max(ratios))
    ratio_p95      = float(np.percentile(ratios, 95))
    
    # ── Resultados ──
    print("\n" + "=" * 70)
    print("RESULTADOS DE EXPLICABILIDAD")
    print("=" * 70)
    
    print(f"\nRatio de concentración (max/min por usuario):")
    print(f"  Promedio:  {ratio_promedio:.1f}x")
    print(f"  Mediana:   {ratio_mediana:.1f}x")
    print(f"  P95:       {ratio_p95:.1f}x")
    print(f"  Máximo:    {ratio_max:.1f}x")
    
    print(f"\nImportancia promedio por posición del historial:")
    print(f"  (posición 1 = más reciente, posición {SEQ_LEN} = más antigua)")
    for pos in range(SEQ_LEN):
        barra = "█" * int(importancias_promedio[pos] * 200)
        print(f"  Pos {pos+1:2d}: {importancias_promedio[pos]:.4f}  {barra}")
    
    pos_max = np.argmax(importancias_promedio)
    print(f"\n  Posición más influyente en promedio: {pos_max + 1} "
          f"(imp = {importancias_promedio[pos_max]:.4f})")
    
    print(f"\nEjemplos cualitativos ({len(ejemplos_cualitativos)}):")
    for ej in ejemplos_cualitativos[:3]:
        print(f"\n  Usuario idx={ej['usuario_idx']}:")
        print(f"    Historial (últimos 5): {ej['historial_ultimos_5']}")
        print(f"    Producto más influyente (pos {ej['posicion_mas_influyente']}): "
              f"'{ej['producto_mas_influyente']}'")
        print(f"    Ratio: {ej['ratio']}x")
        print(f"    Top-3 recomendaciones: {ej['top3_recomendaciones']}")
    
    # Guardar
    resultados = {
        "n_usuarios_analizados": n_usuarios,
        "n_usuarios_validos": len(ratios),
        "ratio_concentracion": {
            "promedio": ratio_promedio,
            "mediana":  ratio_mediana,
            "p95":      ratio_p95,
            "maximo":   ratio_max
        },
        "importancia_promedio_por_posicion": importancias_promedio.tolist(),
        "posicion_mas_influyente_promedio": int(pos_max + 1),
        "ejemplos_cualitativos": ejemplos_cualitativos
    }
    
    out = RESULTS / "exp_explicabilidad.json"
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(resultados, f, indent=2, ensure_ascii=False, default=float)
    print(f"\n✅ Resultados guardados: {out}")
    
    return resultados


if __name__ == "__main__":
    resultados = ejecutar_explicabilidad(n_usuarios=500)
