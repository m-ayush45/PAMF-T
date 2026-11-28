"""
PAMF-T Model Architecture
==========================
Provenance-Aware Masked Forecasting Transformer with:
- Triple embeddings: value, missingness mask, time gap
- Transformer encoder
- Multi-quantile output heads (q10, q50, q90)
"""

import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)
    
    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        return x + self.pe[:, :x.size(1), :]


class PAMFTransformer(nn.Module):
    """
    Provenance-Aware Masked Forecasting Transformer.
    
    Architecture:
    1. Three parallel embeddings (value, mask, time_gap)
    2. Combined embedding with positional encoding
    3. Transformer encoder
    4. Multi-quantile output heads
    """
    
    def __init__(
        self,
        n_features: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 512,
        dropout: float = 0.1,
        forecast_horizon: int = 24,
        quantiles: list = [0.1, 0.5, 0.9]
    ):
        """
        Args:
            n_features: Number of input features
            d_model: Embedding dimension
            n_heads: Number of attention heads
            n_layers: Number of transformer layers
            d_ff: Feedforward dimension
            dropout: Dropout rate
            forecast_horizon: H = number of future steps
            quantiles: List of quantiles to predict
        """
        super().__init__()
        
        self.n_features = n_features
        self.d_model = d_model
        self.forecast_horizon = forecast_horizon
        self.quantiles = quantiles
        self.n_quantiles = len(quantiles)
        
        # Three parallel embeddings
        self.value_embedding = nn.Linear(n_features, d_model)
        self.mask_embedding = nn.Linear(n_features, d_model)
        self.delta_embedding = nn.Linear(n_features, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Multi-quantile output heads
        self.quantile_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, forecast_horizon)
            )
            for _ in range(self.n_quantiles)
        ])
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, X, M, delta):
        """
        Forward pass.
        
        Args:
            X: (batch, seq_len, n_features) - normalized values
            M: (batch, seq_len, n_features) - missingness masks
            delta: (batch, seq_len, n_features) - log time gaps
            
        Returns:
            predictions: dict with keys q10, q50, q90
                Each: (batch, forecast_horizon)
        """
        # Triple embeddings
        value_emb = self.value_embedding(X)  # (batch, seq_len, d_model)
        mask_emb = self.mask_embedding(M)
        delta_emb = self.delta_embedding(delta)
        
        # Combine embeddings
        combined = value_emb + mask_emb + delta_emb  # (batch, seq_len, d_model)
        
        # Add positional encoding
        combined = self.pos_encoder(combined)
        
        # Transformer encoding
        encoded = self.transformer_encoder(combined)  # (batch, seq_len, d_model)
        
        # Global pooling (mean over sequence)
        pooled = encoded.mean(dim=1)  # (batch, d_model)
        
        # Multi-quantile predictions
        predictions = {}
        for i, q in enumerate(self.quantiles):
            pred = self.quantile_heads[i](pooled)  # (batch, forecast_horizon)
            predictions[f'q{int(q*100)}'] = pred
        
        return predictions


class QuantileLoss(nn.Module):
    """
    Pinball loss for quantile regression with provenance-aware masking.
    """
    
    def __init__(self, quantiles: list = [0.1, 0.5, 0.9]):
        super().__init__()
        self.quantiles = quantiles
    
    def forward(self, predictions: dict, targets: torch.Tensor, mask: torch.Tensor):
        """
        Compute masked quantile loss.
        
        Args:
            predictions: dict with q10, q50, q90 -> (batch, H)
            targets: (batch, H) - true values (may contain NaNs)
            mask: (batch, H) - provenance mask (1=observed, 0=missing)
            
        Returns:
            loss: scalar
            loss_dict: per-quantile losses
        """
        total_loss = 0.0
        loss_dict = {}
        
        for q in self.quantiles:
            pred = predictions[f'q{int(q*100)}']  # (batch, H)
            
            # Compute residuals
            residuals = targets - pred
            
            # Pinball loss
            pinball = torch.where(
                residuals >= 0,
                q * residuals,
                (q - 1) * residuals
            )
            
            # Apply mask (ignore missing targets)
            masked_loss = (pinball * mask).sum() / (mask.sum() + 1e-8)
            
            total_loss += masked_loss
            loss_dict[f'q{int(q*100)}'] = masked_loss.item()
        
        return total_loss, loss_dict


def create_model(n_features: int, **kwargs) -> PAMFTransformer:
    """
    Factory function to create PAMF-T model.
    
    Args:
        n_features: Number of input features
        **kwargs: Model hyperparameters
        
    Returns:
        model: PAMFTransformer instance
    """
    return PAMFTransformer(n_features=n_features, **kwargs)


if __name__ == '__main__':
    # Test model
    batch_size = 16
    seq_len = 48
    n_features = 12
    
    # Create dummy data
    X = torch.randn(batch_size, seq_len, n_features)
    M = torch.bernoulli(torch.ones(batch_size, seq_len, n_features) * 0.8)
    delta = torch.abs(torch.randn(batch_size, seq_len, n_features))
    y = torch.randn(batch_size, 24)
    y_mask = torch.ones(batch_size, 24)
    
    # Create model
    model = create_model(n_features=n_features, d_model=128, n_heads=4, n_layers=4)
    
    print("Model created:")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Forward pass
    predictions = model(X, M, delta)
    
    print("\nPredictions:")
    for k, v in predictions.items():
        print(f"  {k}: {v.shape}")
    
    # Compute loss
    criterion = QuantileLoss()
    loss, loss_dict = criterion(predictions, y, y_mask)
    
    print(f"\nLoss: {loss.item():.4f}")
    print("Per-quantile losses:")
    for k, v in loss_dict.items():
        print(f"  {k}: {v:.4f}")
