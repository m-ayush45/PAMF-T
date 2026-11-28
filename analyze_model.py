import pickle
import pandas as pd
import numpy as np

# Load the model
try:
    model = pickle.load(open('car_price_model.pkl', 'rb'))
    print('Model Type:', type(model))
    print('Model Details:')
    print(model)
    
    # Check if it's a pipeline
    if hasattr(model, 'steps'):
        print('\nModel Pipeline Steps:')
        for i, step in enumerate(model.steps):
            print(f'Step {i}: {step[0]} - {type(step[1])}')
    
    # Check feature names
    if hasattr(model, 'feature_names_in_'):
        print('\nFeature Names:')
        print(model.feature_names_in_)
    
    # Check if we can get the final estimator
    if hasattr(model, 'named_steps'):
        print('\nNamed Steps:')
        for name, step in model.named_steps.items():
            print(f'{name}: {type(step)}')
    
    # Test prediction with sample data
    print('\nTesting prediction with sample data...')
    sample_data = pd.DataFrame({
        'name': ['Hyundai Santro Xing'],
        'company': ['Hyundai'],
        'year': [2007],
        'kms_driven': [45000],
        'fuel_type': ['Petrol']
    })
    
    try:
        prediction = model.predict(sample_data)
        print(f'Sample prediction: {prediction[0]:.2f}')
    except Exception as e:
        print(f'Prediction error: {e}')
        
except Exception as e:
    print(f'Error loading model: {e}')