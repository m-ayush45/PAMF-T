"""
PAMF-T Configuration File
=========================
Centralized configuration for experiments.
"""

# Data Configuration
DATA_CONFIG = {
    'csv_path': 'air_quality_model_ready.csv',
    'target_col': 'PM2.5',
    'feature_cols': ['PM2.5', 'PM10', 'NO', 'NO2', 'NOx', 'NH3', 'CO', 'SO2', 'O3', 'Benzene', 'Toluene', 'Xylene'],
    'input_window': 48,        # hours
    'forecast_horizon': 24,    # hours
    'train_ratio': 0.7,
    'val_ratio': 0.15,
    # test_ratio = 0.15 (implicit)
    
    # City-wise training configuration
    'city_mode': 'global',     # 'global' or 'citywise'
    'city_name': None,         # Train on specific city (if citywise mode)
    'city_list': None,         # Train on list of cities (if citywise mode)
    'city_col': 'City',        # Column name for city information
}

# Model Configuration
MODEL_CONFIG = {
    'd_model': 128,            # Embedding dimension
    'n_heads': 4,              # Number of attention heads
    'n_layers': 4,             # Number of transformer layers
    'd_ff': 512,               # Feedforward dimension
    'dropout': 0.1,            # Dropout rate
    'quantiles': [0.1, 0.5, 0.9],  # Quantiles to predict
}

# Training Configuration
TRAINING_CONFIG = {
    'batch_size': 64,
    'n_epochs': 50,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'early_stopping_patience': 10,
    'scheduler_patience': 5,
    'scheduler_factor': 0.5,
    'gradient_clip': 1.0,
    
    # Fine-tuning configuration
    'training_mode': 'global',         # 'global', 'citywise', or 'fine_tune'
    'pretrained_checkpoint': None,     # Path to pretrained global model
    'fine_tune_lr': 1e-5,              # Lower learning rate for fine-tuning (0.1x global)
    'freeze_backbone': False,          # Freeze embeddings and early transformer layers
    'freeze_layers': 2,                # Number of transformer layers to freeze (if freeze_backbone=True)
}

# Stress Testing Configuration
STRESS_TEST_CONFIG = {
    'severity_levels': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    'block_size': 12,          # hours for block outage
    'missingness_types': ['mcar', 'block', 'feature'],
}

# Evaluation Configuration
EVALUATION_CONFIG = {
    'exceedance_threshold': 100.0,  # µg/m³
    'n_visualization_samples': 200,
    'confidence_levels': [0.5, 0.8, 0.9, 0.95],
}

# Paths Configuration
PATHS_CONFIG = {
    'checkpoint_dir': 'checkpoints',
    'results_dir': 'results',
    'experiment_name': 'pamft',
}

# General Configuration
GENERAL_CONFIG = {
    'random_seed': 42,
    'device': 'cuda',  # 'cuda' or 'cpu'
    'num_workers': 0,  # For DataLoader
}

# Experiment Variants
EXPERIMENTS = {
    'baseline': {
        'description': 'Standard PAMF-T configuration',
        'model': MODEL_CONFIG.copy(),
        'training': TRAINING_CONFIG.copy(),
    },
    
    'large_model': {
        'description': 'Larger model capacity',
        'model': {**MODEL_CONFIG, 'd_model': 256, 'n_layers': 6, 'n_heads': 8},
        'training': TRAINING_CONFIG.copy(),
    },
    
    'quick_test': {
        'description': 'Fast training for testing',
        'model': {**MODEL_CONFIG, 'd_model': 64, 'n_layers': 2},
        'training': {**TRAINING_CONFIG, 'n_epochs': 5, 'batch_size': 32},
    },
}


def get_config(experiment_name='baseline'):
    """
    Get configuration for a specific experiment.
    
    Args:
        experiment_name: Name of experiment variant
        
    Returns:
        config: Complete configuration dictionary
    """
    if experiment_name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment: {experiment_name}. Available: {list(EXPERIMENTS.keys())}")
    
    exp = EXPERIMENTS[experiment_name]
    
    config = {
        'data': DATA_CONFIG.copy(),
        'model': exp['model'],
        'training': exp['training'],
        'stress_test': STRESS_TEST_CONFIG.copy(),
        'evaluation': EVALUATION_CONFIG.copy(),
        'paths': {**PATHS_CONFIG, 'experiment_name': experiment_name},
        'general': GENERAL_CONFIG.copy(),
        'description': exp['description'],
    }
    
    return config


if __name__ == '__main__':
    import json
    
    print("Available Experiments:")
    print("=" * 60)
    
    for name, exp in EXPERIMENTS.items():
        print(f"\n{name}:")
        print(f"  Description: {exp['description']}")
        print(f"  Model: d_model={exp['model']['d_model']}, n_layers={exp['model']['n_layers']}")
        print(f"  Training: epochs={exp['training']['n_epochs']}, batch_size={exp['training']['batch_size']}")
    
    print("\n" + "=" * 60)
    print("\nBaseline Configuration:")
    print("=" * 60)
    
    config = get_config('baseline')
    print(json.dumps(config, indent=2, default=str))
