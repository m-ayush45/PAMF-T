"""
PAMF-T Training Pipeline
=========================
Training loop with:
- AdamW optimizer
- Early stopping
- Learning rate scheduling
- Checkpoint saving
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from pathlib import Path
import json
from typing import Dict, Optional
from tqdm import tqdm
import time


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = 'min'):
        """
        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
            mode: 'min' or 'max'
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.early_stop = False
    
    def __call__(self, value: float) -> bool:
        """
        Check if training should stop.
        
        Returns:
            True if should stop, False otherwise
        """
        if self.mode == 'min':
            improved = value < (self.best_value - self.min_delta)
        else:
            improved = value > (self.best_value + self.min_delta)
        
        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class PAMFTTrainer:
    """Training pipeline for PAMF-T model."""
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        save_dir: str = 'checkpoints',
        experiment_name: str = 'pamft'
    ):
        """
        Args:
            model: PAMF-T model
            criterion: Loss function
            optimizer: Optimizer
            device: Device to train on
            save_dir: Directory to save checkpoints
            experiment_name: Name for this experiment
        """
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        
        # Automatic Mixed Precision (AMP) - only on CUDA
        self.use_amp = device == 'cuda' or (isinstance(device, torch.device) and device.type == 'cuda')
        self.scaler = GradScaler() if self.use_amp else None
        
        # Create save directory
        self.save_dir = Path(save_dir) / experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # History
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_rmse': [],
            'learning_rate': [],
            'epoch_time': []
        }
        
        print(f"Trainer initialized on {device}")
        if self.use_amp:
            print(f"  ⚡ Mixed Precision (AMP) ENABLED - Expect 1.5-2x speedup on modern GPUs!")
            print(f"  📊 GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}")
        else:
            if device == 'cuda':
                print(f"  ⚠️  AMP DISABLED (debugging mode or incompatible GPU)")
            else:
                print(f"  ℹ️  AMP not available on CPU - using FP32")
        print(f"Checkpoints will be saved to: {self.save_dir}")
    
    def load_pretrained(self, checkpoint_path: str, freeze_backbone: bool = False, freeze_layers: int = 2):
        """
        Load pretrained weights for fine-tuning.
        
        Args:
            checkpoint_path: Path to pretrained checkpoint
            freeze_backbone: Whether to freeze embeddings and early transformer layers
            freeze_layers: Number of transformer encoder layers to freeze (from bottom)
        """
        print(f"\n🔄 Loading pretrained weights from: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"✓ Pretrained weights loaded successfully")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
        val_loss = checkpoint.get('val_loss', 'N/A')
        val_loss_str = f"{val_loss:.4f}" if isinstance(val_loss, (int, float)) else val_loss
        print(f"  Val Loss: {val_loss_str}")
        
        if freeze_backbone:
            print(f"\n❄️  Freezing backbone for fine-tuning:")
            
            # Freeze embeddings
            for name, param in self.model.named_parameters():
                if any(x in name for x in ['value_embedding', 'mask_embedding', 'delta_embedding', 'positional_encoding']):
                    param.requires_grad = False
                    print(f"  ✓ Frozen: {name}")
            
            # Freeze first N transformer layers
            if hasattr(self.model, 'transformer_encoder'):
                for i in range(min(freeze_layers, len(self.model.transformer_encoder.layers))):
                    for param in self.model.transformer_encoder.layers[i].parameters():
                        param.requires_grad = False
                    print(f"  ✓ Frozen: Transformer layer {i}")
            
            # Count trainable parameters
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.model.parameters())
            print(f"\n  Trainable parameters: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.1f}%)")
        else:
            print(f"  ℹ️  All layers trainable (no freezing)")
    
    def train_epoch(self, train_loader, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        quantile_losses = {f'q{int(q*100)}': 0.0 for q in self.criterion.quantiles}
        n_batches = 0
        
        # Timing breakdown (only for first epoch to see overhead)
        if epoch == 1:
            batch_times = []
            forward_times = []
            backward_times = []
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}', leave=False)
        
        for batch_idx, batch in enumerate(pbar):
            if epoch == 1:
                batch_start = time.time()
            
            # Move to device
            data_start = time.time()
            X = batch['X'].to(self.device)
            M = batch['M'].to(self.device)
            delta = batch['delta'].to(self.device)
            y = batch['y'].to(self.device)
            y_mask = batch['y_mask'].to(self.device)
            
            # Forward pass with AMP
            self.optimizer.zero_grad()
            
            if epoch == 1:
                forward_start = time.time()
            
            if self.use_amp:
                # Mixed precision training
                with autocast():
                    predictions = self.model(X, M, delta)
                    loss, loss_dict = self.criterion(predictions, y, y_mask)
                
                if epoch == 1:
                    backward_start = time.time()
                
                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping (unscale first for accurate clipping)
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                # Optimizer step with scaler
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard full-precision training
                predictions = self.model(X, M, delta)
                loss, loss_dict = self.criterion(predictions, y, y_mask)
                
                if epoch == 1:
                    backward_start = time.time()
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                # Optimizer step
                self.optimizer.step()
            
            # Timing collection (first epoch only)
            if epoch == 1:
                batch_times.append(time.time() - batch_start)
                forward_times.append(backward_start - forward_start)
                backward_times.append(time.time() - backward_start)
            
            # Accumulate
            total_loss += loss.item()
            for k, v in loss_dict.items():
                quantile_losses[k] += v
            n_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        # Print timing breakdown for first epoch
        if epoch == 1 and batch_times:
            import numpy as np
            print(f"\n  First Epoch Timing Breakdown (avg per batch):")
            print(f"    Total:    {np.mean(batch_times)*1000:.1f}ms")
            print(f"    Forward:  {np.mean(forward_times)*1000:.1f}ms ({np.mean(forward_times)/np.mean(batch_times)*100:.1f}%)")
            print(f"    Backward: {np.mean(backward_times)*1000:.1f}ms ({np.mean(backward_times)/np.mean(batch_times)*100:.1f}%)")
        
        # Average losses
        avg_loss = total_loss / n_batches
        for k in quantile_losses:
            quantile_losses[k] /= n_batches
        
        return {'loss': avg_loss, **quantile_losses}
    
    @torch.no_grad()
    def validate(self, val_loader) -> Dict[str, float]:
        """Validate model."""
        self.model.eval()
        total_loss = 0.0
        quantile_losses = {f'q{int(q*100)}': 0.0 for q in self.criterion.quantiles}
        
        # For RMSE computation (on median predictions)
        all_preds = []
        all_targets = []
        all_masks = []
        
        n_batches = 0
        
        for batch in val_loader:
            # Move to device
            X = batch['X'].to(self.device)
            M = batch['M'].to(self.device)
            delta = batch['delta'].to(self.device)
            y = batch['y'].to(self.device)
            y_mask = batch['y_mask'].to(self.device)
            
            # Forward pass with AMP (inference only, no backward)
            if self.use_amp:
                with autocast():
                    predictions = self.model(X, M, delta)
                    loss, loss_dict = self.criterion(predictions, y, y_mask)
            else:
                predictions = self.model(X, M, delta)
                loss, loss_dict = self.criterion(predictions, y, y_mask)
            
            # Accumulate
            total_loss += loss.item()
            for k, v in loss_dict.items():
                quantile_losses[k] += v
            n_batches += 1
            
            # Save for RMSE
            all_preds.append(predictions['q50'].cpu())
            all_targets.append(y.cpu())
            all_masks.append(y_mask.cpu())
        
        # Average losses
        avg_loss = total_loss / n_batches
        for k in quantile_losses:
            quantile_losses[k] /= n_batches
        
        # Compute RMSE on observed values only
        preds = torch.cat(all_preds)
        targets = torch.cat(all_targets)
        masks = torch.cat(all_masks)
        
        squared_errors = ((preds - targets) ** 2) * masks
        rmse = torch.sqrt(squared_errors.sum() / masks.sum()).item()
        
        return {'loss': avg_loss, 'rmse': rmse, **quantile_losses}
    
    def fit(
        self,
        train_loader,
        val_loader,
        n_epochs: int = 50,
        early_stopping_patience: int = 10,
        scheduler_patience: int = 5,
        scheduler_factor: float = 0.5
    ):
        """
        Train model with early stopping.
        
        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            n_epochs: Maximum number of epochs
            early_stopping_patience: Patience for early stopping
            scheduler_patience: Patience for learning rate reduction
            scheduler_factor: Factor to reduce learning rate by
        """
        # Learning rate scheduler (version-safe: no verbose parameter)
        scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            patience=scheduler_patience,
            factor=scheduler_factor
        )
        
        # Early stopping
        early_stopping = EarlyStopping(patience=early_stopping_patience, mode='min')
        
        best_val_loss = float('inf')
        prev_lr = self.optimizer.param_groups[0]['lr']  # Track LR changes
        
        print(f"\nStarting training for {n_epochs} epochs...")
        print(f"Early stopping patience: {early_stopping_patience}")
        print(f"LR scheduler patience: {scheduler_patience}")
        
        for epoch in range(1, n_epochs + 1):
            start_time = time.time()
            
            # Train
            train_start = time.time()
            train_metrics = self.train_epoch(train_loader, epoch)
            train_time = time.time() - train_start
            
            # Validate
            val_start = time.time()
            val_metrics = self.validate(val_loader)
            val_time = time.time() - val_start
            
            epoch_time = time.time() - start_time
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_rmse'].append(val_metrics['rmse'])
            self.history['learning_rate'].append(current_lr)
            self.history['epoch_time'].append(epoch_time)
            
            # Print progress with timing breakdown
            print(f"\nEpoch {epoch}/{n_epochs} ({epoch_time:.1f}s = train {train_time:.1f}s + val {val_time:.1f}s)")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f}")
            print(f"  Val RMSE:   {val_metrics['rmse']:.2f}")
            print(f"  LR:         {current_lr:.2e}")
            
            # Save best model
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                self.save_checkpoint(epoch, val_metrics, 'best_model.pt')
                print(f"  ✓ Best model saved (val_loss: {best_val_loss:.4f})")
            
            # Learning rate scheduling with manual logging
            old_lr = self.optimizer.param_groups[0]['lr']
            scheduler.step(val_metrics['loss'])
            new_lr = self.optimizer.param_groups[0]['lr']
            
            # Log learning rate changes
            if new_lr != old_lr:
                print(f"  📉 Learning rate reduced: {old_lr:.2e} → {new_lr:.2e}")
            
            # Early stopping check
            if early_stopping(val_metrics['rmse']):
                print(f"\nEarly stopping triggered at epoch {epoch}")
                break
        
        print("\nTraining complete!")
        self.save_checkpoint(epoch, val_metrics, 'final_model.pt')
        self.save_history()
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], filename: str):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'history': self.history
        }
        torch.save(checkpoint, self.save_dir / filename)
    
    def save_history(self):
        """Save training history as JSON."""
        with open(self.save_dir / 'history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def load_checkpoint(self, filename: str):
        """Load model checkpoint."""
        checkpoint = torch.load(self.save_dir / filename, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
        print(f"Checkpoint loaded from epoch {checkpoint['epoch']}")
        return checkpoint


def create_trainer(
    model: nn.Module,
    criterion: nn.Module,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-5,
    device: Optional[str] = None,
    pretrained_checkpoint: Optional[str] = None,
    freeze_backbone: bool = False,
    freeze_layers: int = 2,
    **kwargs
) -> PAMFTTrainer:
    """
    Factory function to create trainer.
    
    Args:
        model: PAMF-T model
        criterion: Loss function
        learning_rate: Learning rate
        weight_decay: Weight decay for AdamW
        device: Device to train on
        pretrained_checkpoint: Path to pretrained model for fine-tuning
        freeze_backbone: Whether to freeze embeddings and early layers
        freeze_layers: Number of transformer layers to freeze
        **kwargs: Additional trainer arguments
        
    Returns:
        trainer: PAMFTTrainer instance
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create trainer first (before optimizer, to handle frozen layers)
    trainer = PAMFTTrainer(
        model=model,
        criterion=criterion,
        optimizer=None,  # Will be set after loading pretrained weights
        device=device,
        **kwargs
    )
    
    # Load pretrained weights if provided
    if pretrained_checkpoint:
        trainer.load_pretrained(
            checkpoint_path=pretrained_checkpoint,
            freeze_backbone=freeze_backbone,
            freeze_layers=freeze_layers
        )
    
    # Create optimizer (only for trainable parameters)
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    trainer.optimizer = optimizer
    
    return trainer


if __name__ == '__main__':
    from pamft_model import create_model, QuantileLoss
    from pamft_data_preprocessing import create_dataloaders
    
    # Create dataloaders
    train_loader, val_loader, test_loader, metadata = create_dataloaders(
        csv_path='air_quality_model_ready.csv',
        batch_size=64
    )
    
    # Create model
    model = create_model(
        n_features=metadata['n_features'],
        d_model=128,
        n_heads=4,
        n_layers=4
    )
    
    # Create criterion
    criterion = QuantileLoss()
    
    # Create trainer
    trainer = create_trainer(
        model=model,
        criterion=criterion,
        learning_rate=1e-4,
        experiment_name='pamft_baseline'
    )
    
    # Train
    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=50,
        early_stopping_patience=10
    )
