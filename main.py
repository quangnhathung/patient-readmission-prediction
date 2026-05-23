from src.train_xgboost import run_training_pipeline

if __name__ == '__main__':
    CONFIG = {
        "data_path":    "data/raw/diabetic_data.csv",
        "models_dir":   "models",
        "viz_dir":      "visualizations",
        "n_splits_cv":  5,         
        "n_trials_xgb": 50,        
        "n_trials_lgb": 50,        
        "random_state": 42,
        "test_size":    0.2,
        "valid_size":   0.15,      
        "beta":         2.0,       
        "use_gpu":      True,      
    }
    run_training_pipeline(CONFIG)