"""
PAMF-T Main Execution Script
=============================
Complete end-to-end pipeline for Provenance-Aware Masked Forecasting Transformer.

Usage:
    python pamft_main.py --mode train
    python pamft_main.py --mode evaluate --checkpoint checkpoints/pamft/best_model.pt
    python pamft_main.py --mode stress_test --checkpoint checkpoints/pamft/best_model.pt
    python pamft_main.py --mode full  # Train + Evaluate + Stress Test

Author: RISHABH KUMAR & AYUSH GAUTAM
Date: January 2026
"""

import argparse
import json
import torch
import numpy as np
from pathlib import Path
import time

from pamft_data_preprocessing import create_dataloaders, get_available_cities
from pamft_model import create_model, QuantileLoss
from pamft_training import create_trainer
from pamft_evaluation import PAMFTEvaluator
from pamft_stress_testing import create_stress_tester


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"✓ Random seed set to {seed}")


def train_model(args, city_name=None, training_mode=None):
    """Train PAMF-T model."""
    training_mode = training_mode or args.training_mode
    city_suffix = f" (City: {city_name})" if city_name else ""
    mode_suffix = f" [{training_mode.upper()}]" if training_mode != 'global' else ""
    
    print("\n" + "="*70)
    print(f"TRAINING PAMF-T MODEL{city_suffix}{mode_suffix}")
    print("="*70)
    
    # Set seed
    set_seed(args.seed)
    
    # Create dataloaders
    print("\n📊 Loading data...")
    train_loader, val_loader, test_loader, metadata = create_dataloaders(
        csv_path=args.data_path,
        batch_size=args.batch_size,
        input_window=args.input_window,
        forecast_horizon=args.forecast_horizon,
        city_col=args.city_col if args.city_mode == 'citywise' or training_mode == 'fine_tune' else None,
        city_name=city_name
    )
    
    print(f"\n✓ Data loaded:")
    print(f"  Features: {metadata['n_features']}")
    print(f"  Train samples: {metadata['train_samples']:,}")
    print(f"  Val samples: {metadata['val_samples']:,}")
    print(f"  Test samples: {metadata['test_samples']:,}")
    
    # Create model
    print(f"\n🏗️  Building model...")
    model = create_model(
        n_features=metadata['n_features'],
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        forecast_horizon=args.forecast_horizon
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model created with {n_params:,} parameters")
    
    # Create loss function
    criterion = QuantileLoss(quantiles=[0.1, 0.5, 0.9])
    
    # Determine learning rate (lower for fine-tuning)
    if training_mode == 'fine_tune':
        learning_rate = args.fine_tune_lr
        print(f"\n🔧 Fine-tuning mode: Using reduced learning rate {learning_rate:.2e}")
    else:
        learning_rate = args.learning_rate
    
    # Create trainer
    print(f"\n🎯 Initializing trainer...")
    # Use mode-specific experiment name
    if training_mode == 'fine_tune' and city_name:
        experiment_name = f"{args.experiment_name}/fine_tuned/{city_name}"
    elif city_name:
        experiment_name = f"{args.experiment_name}/{city_name}"
    else:
        experiment_name = f"{args.experiment_name}/global" if training_mode == 'global' else args.experiment_name
    
    trainer = create_trainer(
        model=model,
        criterion=criterion,
        learning_rate=learning_rate,
        weight_decay=args.weight_decay,
        experiment_name=experiment_name,
        pretrained_checkpoint=args.pretrained_checkpoint if training_mode == 'fine_tune' else None,
        freeze_backbone=args.freeze_backbone,
        freeze_layers=args.freeze_layers
    )
    
    # Train
    print(f"\n🚀 Starting training...")
    start_time = time.time()
    
    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        n_epochs=args.n_epochs,
        early_stopping_patience=args.early_stopping_patience
    )
    
    total_time = time.time() - start_time
    print(f"\n✓ Training completed in {total_time/60:.1f} minutes")
    
    # Save metadata
    metadata_path = Path('checkpoints') / experiment_name / 'metadata.json'
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        metadata_json = {k: v.tolist() if isinstance(v, np.ndarray) else v 
                        for k, v in metadata.items()}
        metadata_json['city_name'] = city_name  # Add city info
        json.dump(metadata_json, f, indent=2)
    
    print(f"✓ Metadata saved to {metadata_path}")
    
    return trainer, test_loader, metadata


def evaluate_model(args, test_loader=None, metadata=None):
    """Evaluate trained model."""
    # Determine city name from metadata or checkpoint path
    city_name = metadata.get('city_name') if metadata else None
    city_suffix = f" (City: {city_name})" if city_name else ""
    
    print("\n" + "="*70)
    print(f"EVALUATING PAMF-T MODEL{city_suffix}")
    print("="*70)
    
    # Load test data if not provided
    if test_loader is None or metadata is None:
        print("\n📊 Loading test data...")
        _, _, test_loader, metadata = create_dataloaders(
            csv_path=args.data_path,
            batch_size=args.batch_size,
            input_window=args.input_window,
            forecast_horizon=args.forecast_horizon,
            city_col=args.city_col if args.city_mode == 'citywise' else None,
            city_name=city_name
        )
    
    # Create model
    print(f"\n🏗️  Loading model...")
    model = create_model(
        n_features=metadata['n_features'],
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        forecast_horizon=args.forecast_horizon
    )
    
    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Model loaded from {checkpoint_path}")
        print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    else:
        print(f"⚠️  Checkpoint not found: {checkpoint_path}")
        print("   Using randomly initialized model for demonstration")
    
    # Create evaluator
    evaluator = PAMFTEvaluator(model)
    
    # Generate predictions
    print(f"\n🔮 Generating predictions...")
    predictions = evaluator.predict(test_loader)
    print(f"✓ Predictions generated for {predictions['targets'].shape[0]:,} samples")
    
    # Compute metrics
    print(f"\n📊 Computing metrics...")
    metrics = evaluator.compute_metrics(predictions)
    
    # Create comprehensive report with city-specific output directory
    if city_name:
        output_dir = Path('results') / args.experiment_name / city_name
    else:
        output_dir = Path('results') / args.experiment_name
    evaluator.create_summary_report(predictions, metrics, output_dir=output_dir)
    
    return predictions, metrics


def stress_test_model(args, test_loader=None, metadata=None):
    """Run missingness stress tests."""
    # Determine city name from metadata
    city_name = metadata.get('city_name') if metadata else None
    city_suffix = f" (City: {city_name})" if city_name else ""
    
    print("\n" + "="*70)
    print(f"STRESS-TESTING PAMF-T MODEL{city_suffix}")
    print("="*70)
    
    # Load test data if not provided
    if test_loader is None or metadata is None:
        print("\n📊 Loading test data...")
        _, _, test_loader, metadata = create_dataloaders(
            csv_path=args.data_path,
            batch_size=args.batch_size,
            input_window=args.input_window,
            forecast_horizon=args.forecast_horizon,
            city_col=args.city_col if args.city_mode == 'citywise' else None,
            city_name=city_name
        )
    
    # Create model
    print(f"\n🏗️  Loading model...")
    model = create_model(
        n_features=metadata['n_features'],
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        forecast_horizon=args.forecast_horizon
    )
    
    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Model loaded from {checkpoint_path}")
    else:
        print(f"⚠️  Checkpoint not found: {checkpoint_path}")
        print("   Using randomly initialized model for demonstration")
    
    # Create stress tester
    tester = create_stress_tester(model)
    
    # Run comprehensive stress tests
    print(f"\n🧪 Running stress tests...")
    stress_results = tester.compare_missingness_types(
        test_loader,
        severity_levels=args.stress_levels
    )
    
    # Save results with city-specific path
    if city_name:
        output_dir = Path('results') / args.experiment_name / city_name
    else:
        output_dir = Path('results') / args.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert numpy types to Python types for JSON serialization
    def convert_to_python_types(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_python_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_python_types(item) for item in obj]
        else:
            return obj
    
    stress_results_serializable = convert_to_python_types(stress_results)
    
    with open(output_dir / 'stress_test_results.json', 'w') as f:
        json.dump(stress_results_serializable, f, indent=2)
    print(f"\n✓ Stress test results saved to {output_dir / 'stress_test_results.json'}")
    
    # Visualize
    from pamft_evaluation import PAMFTEvaluator
    evaluator = PAMFTEvaluator(model)
    evaluator.plot_stress_test_results(
        stress_results,
        save_path=output_dir / 'stress_test_degradation.png'
    )
    
    return stress_results


def get_city_list(args):
    """
    Get list of cities to process based on arguments.
    
    Args:
        args: Command-line arguments
        
    Returns:
        List of city names
    """
    if args.city_name:
        # Single city specified
        return [args.city_name]
    elif args.city_list:
        # List of cities specified
        return args.city_list
    else:
        # All cities in dataset
        cities = get_available_cities(args.data_path, args.city_col)
        print(f"\nNo specific cities specified. Training on all {len(cities)} cities.")
        return cities


def main():
    parser = argparse.ArgumentParser(
        description='PAMF-T: Provenance-Aware Masked Forecasting Transformer',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Mode
    parser.add_argument('--mode', type=str, default='full',
                       choices=['train', 'evaluate', 'stress_test', 'full'],
                       help='Execution mode')
    
    # Data
    parser.add_argument('--data_path', type=str, default='air_quality_model_ready.csv',
                       help='Path to CSV data file')
    parser.add_argument('--input_window', type=int, default=48,
                       help='Input window size (hours)')
    parser.add_argument('--forecast_horizon', type=int, default=24,
                       help='Forecast horizon (hours)')
    
    # Model
    parser.add_argument('--d_model', type=int, default=128,
                       help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=4,
                       help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=4,
                       help='Number of transformer layers')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout rate')
    
    # Training
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size')
    parser.add_argument('--n_epochs', type=int, default=50,
                       help='Maximum number of epochs')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                       help='Early stopping patience')
    
    # Fine-tuning
    parser.add_argument('--training_mode', type=str, default='global',
                       choices=['global', 'citywise', 'fine_tune'],
                       help='Training mode: global, citywise (from scratch), or fine_tune (transfer learning)')
    parser.add_argument('--pretrained_checkpoint', type=str, default=None,
                       help='Path to pretrained global model for fine-tuning')
    parser.add_argument('--fine_tune_lr', type=float, default=1e-5,
                       help='Learning rate for fine-tuning (typically 0.1x of global LR)')
    parser.add_argument('--freeze_backbone', action='store_true',
                       help='Freeze embeddings and early transformer layers during fine-tuning')
    parser.add_argument('--freeze_layers', type=int, default=2,
                       help='Number of transformer layers to freeze (if freeze_backbone is enabled)')
    
    # Evaluation
    parser.add_argument('--checkpoint', type=str, default='checkpoints/pamft/best_model.pt',
                       help='Path to model checkpoint')
    
    # Stress testing
    parser.add_argument('--stress_levels', type=float, nargs='+',
                       default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
                       help='Missingness severity levels')
    
    # City-wise training
    parser.add_argument('--city_mode', type=str, default='global',
                       choices=['global', 'citywise'],
                       help='Training mode: global (all data) or citywise (per city)')
    parser.add_argument('--city_col', type=str, default='City',
                       help='Column name for city information')
    parser.add_argument('--city_name', type=str, default=None,
                       help='Train on specific city (citywise mode only)')
    parser.add_argument('--city_list', type=str, nargs='+', default=None,
                       help='Train on list of cities (citywise mode only)')
    
    # General
    parser.add_argument('--experiment_name', type=str, default='pamft',
                       help='Experiment name')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("PAMF-T: PROVENANCE-AWARE MASKED FORECASTING TRANSFORMER")
    print("="*70)
    print("\n📝 Configuration:")
    for arg, value in sorted(vars(args).items()):
        print(f"  {arg}: {value}")
    
    # Execute based on mode
    if args.mode == 'train':
        if args.training_mode == 'fine_tune':
            # Fine-tuning mode
            if not args.pretrained_checkpoint:
                print("\n❌ Error: --pretrained_checkpoint required for fine_tune mode")
                print("   Example: --pretrained_checkpoint checkpoints/pamft/global/best_model.pt")
                return
            
            cities = get_city_list(args)
            print(f"\n🔧 Fine-tuning {len(cities)} cities using pretrained model: {args.pretrained_checkpoint}")
            
            for city in cities:
                print(f"\n{'='*70}\n🏙️  Fine-tuning city: {city}\n{'='*70}")
                train_model(args, city_name=city, training_mode='fine_tune')
        
        elif args.city_mode == 'citywise' or args.training_mode == 'citywise':
            cities = get_city_list(args)
            for city in cities:
                print(f"\n{'='*70}\n🏙️  Training city: {city}\n{'='*70}")
                train_model(args, city_name=city, training_mode='citywise')
        else:
            # Global training
            train_model(args, training_mode='global')
    
    elif args.mode == 'evaluate':
        evaluate_model(args)
    
    elif args.mode == 'stress_test':
        stress_test_model(args)
    
    elif args.mode == 'full':
        # Complete pipeline
        print("\n🚀 Running full pipeline: Train → Evaluate → Stress Test")
        
        if args.training_mode == 'fine_tune':
            # Fine-tuning pipeline
            if not args.pretrained_checkpoint:
                print("\n❌ Error: --pretrained_checkpoint required for fine_tune mode")
                print("   First train a global model, then fine-tune with:")
                print("   --training_mode fine_tune --pretrained_checkpoint checkpoints/pamft/global/best_model.pt")
                return
            
            cities = get_city_list(args)
            print(f"\n🔧 Fine-tuning pipeline for {len(cities)} cities")
            
            for city in cities:
                print(f"\n{'='*70}\n🏙️  Fine-tuning city: {city}\n{'='*70}")
                
                # Fine-tune
                trainer, test_loader, metadata = train_model(args, city_name=city, training_mode='fine_tune')
                
                # Update checkpoint path
                args.checkpoint = f'checkpoints/{args.experiment_name}/fine_tuned/{city}/best_model.pt'
                
                # Evaluate
                predictions, metrics = evaluate_model(args, test_loader, metadata)
                
                # Stress test
                stress_results = stress_test_model(args, test_loader, metadata)
                
                print(f"\n✓ City {city} fine-tuning completed!")
            
            print("\n" + "="*70)
            print("🎉 ALL FINE-TUNING COMPLETED SUCCESSFULLY!")
            print("="*70)
            print(f"\n📂 Results saved to: results/{args.experiment_name}/fine_tuned/*/")
            print(f"📂 Checkpoints saved to: checkpoints/{args.experiment_name}/fine_tuned/*/")
        
        elif args.city_mode == 'citywise' or args.training_mode == 'citywise':
            # City-wise pipeline
            cities = get_city_list(args)
            print(f"\n📍 Training {len(cities)} cities: {', '.join(cities)}")
            
            for city in cities:
                print(f"\n{'='*70}\n🏙️  Processing city: {city}\n{'='*70}")
                
                # Train
                trainer, test_loader, metadata = train_model(args, city_name=city, training_mode='citywise')
                
                # Update checkpoint path to best model
                args.checkpoint = f'checkpoints/{args.experiment_name}/{city}/best_model.pt'
                
                # Evaluate
                predictions, metrics = evaluate_model(args, test_loader, metadata)
                
                # Stress test
                stress_results = stress_test_model(args, test_loader, metadata)
                
                print(f"\n✓ City {city} completed!")
            
            print("\n" + "="*70)
            print("🎉 ALL CITIES COMPLETED SUCCESSFULLY!")
            print("="*70)
            print(f"\n📂 Results saved to: results/{args.experiment_name}/*/")
            print(f"📂 Checkpoints saved to: checkpoints/{args.experiment_name}/*/")
        else:
            # Global pipeline
            # Train
            trainer, test_loader, metadata = train_model(args, training_mode='global')
            
            # Update checkpoint path to best model
            args.checkpoint = f'checkpoints/{args.experiment_name}/global/best_model.pt'
            
            # Evaluate
            predictions, metrics = evaluate_model(args, test_loader, metadata)
            
            # Stress test
            stress_results = stress_test_model(args, test_loader, metadata)
            
            print("\n" + "="*70)
            print("🎉 FULL PIPELINE COMPLETED SUCCESSFULLY!")
            print("="*70)
            print(f"\n📂 Results saved to: results/{args.experiment_name}/")
            print(f"📂 Checkpoints saved to: checkpoints/{args.experiment_name}/")
    
    print("\n✓ Done!")


if __name__ == '__main__':
    main()
