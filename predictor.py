import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

class ForexPredictor:
    def __init__(self, n_estimators=100, max_depth=20):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        self.is_trained = False
    
    def build_model(self, n_features):
        """
        RandomForest est prêt à l'emploi
        """
        print(f"✓ Modèle RandomForest prêt ({n_features} features)")
        return self.model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=None, batch_size=None):
        """
        Entraîne le modèle RandomForest
        """
        print("\nEntraînement RandomForest...")
        self.model.fit(X_train, y_train.ravel())
        self.is_trained = True
        
        # Validation
        train_pred = self.model.predict(X_train)
        val_pred = self.model.predict(X_val)
        
        train_mse = mean_squared_error(y_train, train_pred)
        val_mse = mean_squared_error(y_val, val_pred)
        
        print(f"  Train MSE: {train_mse:.6f}")
        print(f"  Val MSE: {val_mse:.6f}")
        
        return {'history': {'loss': [train_mse], 'val_loss': [val_mse]}}
    
    def predict(self, X):
        """
        Fait des prédictions
        """
        return self.model.predict(X).reshape(-1, 1)
    
    def save(self, filepath='models/forex_predictor'):
        """
        Sauvegarde le modèle
        """
        os.makedirs(filepath, exist_ok=True)
        joblib.dump(self.model, f'{filepath}/model.pkl')
        print(f"✓ Modèle sauvegardé dans {filepath}")
    
    def load(self, filepath='models/forex_predictor'):
        """
        Charge le modèle
        """
        model_path = f'{filepath}/model.pkl'
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
            self.is_trained = True
            print(f"✓ Modèle chargé depuis {filepath}")
            return True
        return False
    
    def get_feature_importance(self, feature_names):
        """
        Retourne l'importance des features
        """
        importance = self.model.feature_importances_
        return sorted(zip(feature_names, importance), key=lambda x: x[1], reverse=True)
