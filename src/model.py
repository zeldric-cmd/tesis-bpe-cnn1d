"""
Modelo CNN1D multi-escala para recomendación secuencial.

CAMBIOS respecto a versión anterior:
- Conv1d con padding='same' (kernels k=3,5,7 con padding=1,2,3)
- Dropout1d en lugar de Dropout (apaga canales enteros, no celdas individuales)
- forward() acepta return_activations=True para explicabilidad
- Dropout configurable (default 0.3 para coincidir con tesis)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1DRecommender(nn.Module):
    """
    Pipeline CNN1D multi-escala con 3 bloques paralelos.
    
    Arquitectura:
        Input (batch, seq_len) — índices de productos
          ↓
        Embedding (n_productos+1, emb_dim) — padding_idx=0
          ↓
        Permute → (batch, emb_dim, seq_len)
          ↓
        [Conv1D k=3, padding=1] ─┐
        [Conv1D k=5, padding=2] ─┼─ paralelos, cada uno con BN+ReLU+Dropout1d
        [Conv1D k=7, padding=3] ─┘
          ↓ cada uno: (batch, n_filters, seq_len)
        Global Average Pooling (sobre dim temporal)
          ↓ cada uno: (batch, n_filters)
        Concat → (batch, 3*n_filters)
          ↓
        Linear → (batch, emb_dim)
          ↓
        L2-normalize
          ↓
        Output (batch, emb_dim) — perfil del usuario
    
    Parámetros aproximados con defaults: 15.6M
    """
    
    def __init__(self, n_productos, emb_dim=300, n_filters=256, 
                 dropout=0.3, seq_len=10):
        super().__init__()
        self.n_productos = n_productos
        self.emb_dim = emb_dim
        self.n_filters = n_filters
        self.seq_len = seq_len
        
        # Embedding con padding_idx=0
        self.embedding = nn.Embedding(n_productos + 1, emb_dim, padding_idx=0)
        
        # Tres bloques convolucionales paralelos con padding='same'
        # padding = (kernel_size - 1) // 2 para mantener longitud
        self.conv3 = nn.Sequential(
            nn.Conv1d(emb_dim, n_filters, kernel_size=3, padding=1),
            nn.BatchNorm1d(n_filters),
            nn.ReLU(),
            nn.Dropout1d(dropout)  # Dropout1d: apaga canales enteros
        )
        self.conv5 = nn.Sequential(
            nn.Conv1d(emb_dim, n_filters, kernel_size=5, padding=2),
            nn.BatchNorm1d(n_filters),
            nn.ReLU(),
            nn.Dropout1d(dropout)
        )
        self.conv7 = nn.Sequential(
            nn.Conv1d(emb_dim, n_filters, kernel_size=7, padding=3),
            nn.BatchNorm1d(n_filters),
            nn.ReLU(),
            nn.Dropout1d(dropout)
        )
        
        # Proyección a espacio de embeddings
        self.projection = nn.Linear(n_filters * 3, emb_dim)
    
    def forward(self, x, return_activations=False):
        """
        Args:
            x: tensor (batch, seq_len) con índices de productos
            return_activations: si True, devuelve también las activaciones
                                de los 3 bloques convolucionales para
                                el experimento de explicabilidad
        
        Returns:
            perfil: tensor (batch, emb_dim) L2-normalizado
            activations (opcional): dict con activations de conv3/5/7
        """
        # Embedding
        emb = self.embedding(x)           # (batch, seq_len, emb_dim)
        emb = emb.permute(0, 2, 1)        # (batch, emb_dim, seq_len)
        
        # Convoluciones paralelas — todas conservan seq_len gracias a padding
        h3 = self.conv3(emb)              # (batch, n_filters, seq_len)
        h5 = self.conv5(emb)              # (batch, n_filters, seq_len)
        h7 = self.conv7(emb)              # (batch, n_filters, seq_len)
        
        # Guardar activations ANTES del pooling para explicabilidad
        activations = None
        if return_activations:
            activations = {
                'conv3': h3.detach(),
                'conv5': h5.detach(),
                'conv7': h7.detach()
            }
        
        # Global Average Pooling sobre dimensión temporal
        g3 = h3.mean(dim=2)               # (batch, n_filters)
        g5 = h5.mean(dim=2)
        g7 = h7.mean(dim=2)
        
        # Concatenar y proyectar
        h = torch.cat([g3, g5, g7], dim=1)  # (batch, 3*n_filters)
        out = self.projection(h)             # (batch, emb_dim)
        out = F.normalize(out, dim=-1)       # L2 normalization
        
        if return_activations:
            return out, activations
        return out
    
    def init_embeddings(self, embedding_matrix):
        """
        Inicializa la capa de embeddings con la matriz BPE+FastText.
        
        Args:
            embedding_matrix: numpy array (n_productos, emb_dim)
        
        Nota: el índice 0 queda como padding (vector cero, no entrenable
        por padding_idx=0).
        """
        with torch.no_grad():
            self.embedding.weight[1:] = torch.FloatTensor(embedding_matrix)
            self.embedding.weight[0].zero_()
        print(f"✅ Embeddings inicializados: {embedding_matrix.shape}")
    
    def get_item_embeddings(self, normalized=True):
        """
        Obtiene los embeddings de productos (excluyendo padding).
        
        Args:
            normalized: si True, devuelve normalizados L2
        
        Returns:
            numpy array (n_productos, emb_dim)
        """
        with torch.no_grad():
            embs = self.embedding.weight[1:].detach().cpu().numpy()
            if normalized:
                norms = (embs ** 2).sum(axis=1, keepdims=True) ** 0.5
                embs = embs / (norms + 1e-8)
        return embs
    
    def count_parameters(self):
        """Cuenta parámetros entrenables."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test rápido
    n_productos = 47618
    model = CNN1DRecommender(n_productos=n_productos)
    print(f"Modelo: CNN1DRecommender")
    print(f"  n_productos: {n_productos:,}")
    print(f"  Parámetros: {model.count_parameters():,}")
    
    # Test forward
    x = torch.randint(0, n_productos+1, (4, 10))
    out = model(x)
    print(f"\nForward pass:")
    print(f"  Input shape:  {x.shape}")
    print(f"  Output shape: {out.shape}")
    print(f"  Output norm:  {out.norm(dim=-1).mean().item():.4f} (debe ser ~1.0)")
    
    # Test con activaciones
    out, acts = model(x, return_activations=True)
    print(f"\nActivaciones para explicabilidad:")
    for k, v in acts.items():
        print(f"  {k}: {v.shape}")
