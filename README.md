# Sistema de recomendación híbrido de productos comestibles
## BPE + FastText + CNN 1D

Repositorio de la tesis de maestría presentada en ESCOM-IPN (Mayo 2026).

### Resultados principales

| Modelo | HR@10 | MRR@10 | NDCG@10 |
|---|---|---|---|
| POP | 0.7426 | 0.4374 | 0.5099 |
| TF-IDF | 0.3706 | 0.2216 | 0.2561 |
| Item-CF (coseno) | 0.8806 | 0.6069 | 0.6725 |
| **CNN1D+BPE+FastText** | **0.7959** | **0.4495** | **0.5323** |

**Cold Start:** CNN1D obtiene HR@10=0.2534 vs Item-CF HR@10=0.0000 en productos nuevos.

### Estructura del proyecto
### Reproducción

```bash
conda activate tesis-rec
# Ejecutar notebooks en orden: 01 → 09
```

### Requisitos

Ver `requirements.txt`. Python 3.11, PyTorch 2.12+ cu128, FastText .bin.
