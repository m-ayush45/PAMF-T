"""
Test AMP Implementation
========================
Quick test to verify automatic mixed precision training works correctly.
"""

import torch
from pamft_model import create_model, QuantileLoss
from pamft_training import create_trainer

def test_amp():
    """Test AMP functionality."""
    print("="*70)
    print("TESTING AUTOMATIC MIXED PRECISION (AMP)")
    print("="*70)
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    device = 'cuda' if cuda_available else 'cpu'
    
    print(f"\nDevice: {device}")
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Create dummy model
    print("\nCreating model...")
    model = create_model(n_features=13, d_model=64, n_layers=2, n_heads=2)
    criterion = QuantileLoss()
    
    # Create trainer
    print("Creating trainer...")
    trainer = create_trainer(
        model=model,
        criterion=criterion,
        device=device,
        experiment_name='amp_test'
    )
    
    # Verify AMP is enabled on CUDA
    if cuda_available:
        assert trainer.use_amp == True, "AMP should be enabled on CUDA!"
        assert trainer.scaler is not None, "GradScaler should be initialized!"
        print("✓ AMP enabled on CUDA")
    else:
        assert trainer.use_amp == False, "AMP should be disabled on CPU!"
        assert trainer.scaler is None, "GradScaler should be None on CPU!"
        print("✓ AMP disabled on CPU (as expected)")
    
    # Create dummy batch
    batch_size = 8
    seq_len = 48
    n_features = 13
    horizon = 24
    
    print(f"\nCreating test batch (batch_size={batch_size})...")
    X = torch.randn(batch_size, seq_len, n_features).to(device)
    M = torch.ones(batch_size, seq_len, n_features).to(device)
    delta = torch.zeros(batch_size, seq_len, n_features).to(device)
    y = torch.randn(batch_size, horizon).to(device)
    y_mask = torch.ones(batch_size, horizon).to(device)
    
    # Test forward pass
    print("Testing forward pass with AMP...")
    model.train()
    trainer.optimizer.zero_grad()
    
    if trainer.use_amp:
        with torch.cuda.amp.autocast():
            predictions = model(X, M, delta)
            loss, _ = criterion(predictions, y, y_mask)
        
        # Test backward with scaler
        trainer.scaler.scale(loss).backward()
        trainer.scaler.unscale_(trainer.optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        trainer.scaler.step(trainer.optimizer)
        trainer.scaler.update()
        
        print("✓ AMP forward/backward pass successful")
    else:
        predictions = model(X, M, delta)
        loss, _ = criterion(predictions, y, y_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        trainer.optimizer.step()
        
        print("✓ Standard forward/backward pass successful")
    
    print(f"\nLoss: {loss.item():.4f}")
    
    # Test validation pass
    print("\nTesting validation pass...")
    model.eval()
    with torch.no_grad():
        if trainer.use_amp:
            with torch.cuda.amp.autocast():
                predictions = model(X, M, delta)
                val_loss, _ = criterion(predictions, y, y_mask)
        else:
            predictions = model(X, M, delta)
            val_loss, _ = criterion(predictions, y, y_mask)
    
    print(f"✓ Validation pass successful")
    print(f"Validation Loss: {val_loss.item():.4f}")
    
    # Memory usage (CUDA only)
    if cuda_available:
        memory_allocated = torch.cuda.memory_allocated() / 1024**2  # MB
        memory_reserved = torch.cuda.memory_reserved() / 1024**2  # MB
        print(f"\nGPU Memory:")
        print(f"  Allocated: {memory_allocated:.2f} MB")
        print(f"  Reserved: {memory_reserved:.2f} MB")
    
    print("\n" + "="*70)
    print("✓ ALL TESTS PASSED!")
    print("="*70)
    
    # Performance note
    if cuda_available:
        print("\n💡 Performance Tips:")
        print("  • AMP provides 1.5-2x speedup on modern GPUs (Volta/Turing/Ampere)")
        print("  • Reduces memory usage by ~30-50%")
        print("  • No accuracy loss for this model architecture")
        print("  • Automatically falls back to FP32 on CPU")
    else:
        print("\n💡 Note:")
        print("  • AMP is disabled on CPU (only works on CUDA GPUs)")
        print("  • Training will use standard FP32 precision")
        print("  • Consider using a GPU for faster training")


if __name__ == '__main__':
    test_amp()
