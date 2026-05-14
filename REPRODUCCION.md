# Instrucciones de Reproducción

## Requisitos previos

1. **Dataset Instacart** (descargar de Kaggle):
   - https://www.kaggle.com/c/instacart-market-basket-analysis/data
   - Colocar CSVs en `data/raw/`

2. **FastText .bin** (descargar de fasttext.cc):
```bash
   wget https://dl.fbaipublicfiles.com/fasttext/vectors-english/wiki-news-300d-1M-subword.bin.zip
   unzip wiki-news-300d-1M-subword.bin.zip -d data/raw/
```

3. **Entorno conda**:
```bash
   conda create -n tesis-rec python=3.11 -y
   conda activate tesis-rec
   pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
   pip install -r requirements.txt
   pip install -e .
```

## Ejecución (en orden)

```bash
conda activate tesis-rec
jupyter notebook
```

Ejecutar notebooks en orden:

| Notebook | Descripción | Tiempo |
|---|---|---|
| 01_preprocesamiento.ipynb | Filtrar dataset, construir historial | ~5 min |
| 02_bpe_fasttext.ipynb | Tokenizador BPE + embeddings FastText | ~3 min |
| 03_modelo_y_negativos.ipynb | Modelo CNN1D + negativos fijos | ~5 min |
| 04_entrenamiento.ipynb | Entrenamiento con BPR Loss | ~60 min |
| 05_baselines.ipynb | Evaluación de baselines | ~10 min |
| 06_cold_start.ipynb | Experimento cold start | ~8 min |
| 07_ablacion.ipynb | Estudio de ablación | ~150 min |
| 08_catalogo_mexicano.ipynb | Catálogo mexicano en español | ~3 min |
| 09_explicabilidad.ipynb | Análisis de explicabilidad | ~5 min |

## Resultados esperados

Ver `results/` después de ejecutar todos los notebooks.

## Hardware utilizado

- GPU: NVIDIA RTX 5070 Ti (16 GB VRAM)
- RAM: 64 GB DDR5
- OS: Ubuntu 24.04 (WSL2)
- CUDA: 12.8
