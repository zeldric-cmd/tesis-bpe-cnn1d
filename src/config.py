"""Configuración global del proyecto."""
import os
from pathlib import Path

# ── Rutas base ──
PROJECT_ROOT = Path(os.path.expanduser("~/tesis-bpe-cnn1d"))
DATA_RAW     = PROJECT_ROOT / "data" / "raw"
DATA_PROC    = PROJECT_ROOT / "data" / "processed"
DATA_CASO    = PROJECT_ROOT / "data" / "caso_estudio"
EXPERIMENTS  = PROJECT_ROOT / "experiments"
RESULTS      = PROJECT_ROOT / "results"
FIGURES      = PROJECT_ROOT / "figures"

# ── Archivos clave ──
FASTTEXT_BIN     = DATA_RAW / "wiki-news-300d-1M-subword.bin"
TOKENIZER_PATH   = DATA_PROC / "bpe_tokenizer.json"
EMBEDDINGS_PATH  = DATA_PROC / "producto_embeddings.npy"
PRODUCT_IDS_PATH = DATA_PROC / "producto_ids.npy"
HISTORIAL_PATH   = DATA_PROC / "historial_usuarios.pkl"
NEGATIVOS_VAL    = DATA_PROC / "negativos_val.pkl"
NEGATIVOS_TEST   = DATA_PROC / "negativos_test.pkl"
MODELO_BEST      = EXPERIMENTS / "mejor_modelo.pt"

# ── Hiperparámetros ──
SEED             = 42
VOCAB_SIZE_BPE   = 8000
EMB_DIM          = 300
N_FILTERS        = 256
KERNELS          = [3, 5, 7]
DROPOUT          = 0.4  # regularización extra para augmentación
SEQ_LEN          = 10
BATCH_SIZE       = 512
LEARNING_RATE    = 1e-3
WEIGHT_DECAY     = 1e-5
N_NEG_TRAIN      = 4
N_NEG_EVAL       = 99
EPOCHS           = 60   # óptimo identificado experimentalmente
PATIENCE         = 10  # detección rápida de overfitting
EVAL_EVERY       = 5   # ajustado para augmentación temporal

# ── Filtrado del dataset ──
MIN_ORDENES_USUARIO   = 5
MIN_APARICIONES_PROD  = 5

# ── Métricas ──
TOP_K = 10

if __name__ == "__main__":
    print("Configuración cargada:")
    print(f"  PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"  FASTTEXT_BIN existe: {FASTTEXT_BIN.exists()}")
    print(f"  Seed: {SEED}")
    print(f"  Hiperparámetros principales: epochs={EPOCHS}, batch={BATCH_SIZE}, lr={LEARNING_RATE}")
