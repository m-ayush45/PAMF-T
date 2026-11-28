"""
Quick diagnostic script to check CUDA and AMP availability
"""
import torch
import sys

print("=" * 60)
print("CUDA & AMP Diagnostic Report")
print("=" * 60)

# Check PyTorch version
print(f"\n1. PyTorch Version: {torch.__version__}")

# Check CUDA availability
print(f"\n2. CUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"   - CUDA Version: {torch.version.cuda}")
    print(f"   - GPU Count: {torch.cuda.device_count()}")
    print(f"   - Current GPU: {torch.cuda.current_device()}")
    print(f"   - GPU Name: {torch.cuda.get_device_name(0)}")
    
    # Check compute capability
    capability = torch.cuda.get_device_capability(0)
    print(f"   - Compute Capability: {capability[0]}.{capability[1]}")
    
    # AMP recommendations
    print(f"\n3. AMP Support:")
    if capability[0] >= 7:  # Volta or newer (7.0+)
        print(f"   ✓ Excellent AMP support (Tensor Cores available)")
        print(f"   ✓ Expected speedup: 1.5-2x with large batches")
    elif capability[0] >= 6:  # Pascal (6.0+)
        print(f"   ⚠ Basic AMP support (no Tensor Cores)")
        print(f"   ⚠ Expected speedup: 1.1-1.3x (memory savings mainly)")
    else:
        print(f"   ✗ Limited AMP support")
        print(f"   ✗ Expected speedup: minimal")
    
    # Test AMP functionality
    print(f"\n4. Testing AMP Functionality:")
    try:
        from torch.cuda.amp import autocast, GradScaler
        
        # Create simple test
        x = torch.randn(32, 128, device='cuda')
        y = torch.randn(32, 1, device='cuda')
        model = torch.nn.Linear(128, 1).cuda()
        optimizer = torch.optim.Adam(model.parameters())
        scaler = GradScaler()
        
        # Test forward/backward with AMP
        with autocast():
            output = model(x)
            loss = torch.nn.functional.mse_loss(output, y)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        print(f"   ✓ AMP forward/backward pass successful")
        print(f"   ✓ GradScaler functional")
        
    except Exception as e:
        print(f"   ✗ AMP test failed: {e}")
else:
    print(f"\n3. AMP Support: Not available (CUDA required)")
    print(f"   - Training will run on CPU (slower)")
    print(f"   - AMP will be automatically disabled")

# Check if running in CPU-only mode
print(f"\n5. Recommendation:")
if not torch.cuda.is_available():
    print(f"   ⚠ Install CUDA-enabled PyTorch for GPU acceleration")
    print(f"   ⚠ Visit: https://pytorch.org/get-started/locally/")
    print(f"   ⚠ Training on CPU will be significantly slower")
else:
    print(f"   ✓ Your system is ready for GPU training with AMP")
    print(f"   ✓ Run: python quick_start.py --full-training")

print("\n" + "=" * 60)
