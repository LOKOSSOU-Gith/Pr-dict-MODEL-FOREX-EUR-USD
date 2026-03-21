import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

class FeatureEngineer:
    def __init__(self, sequence_length=60):
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.target_scaler = MinMaxScaler(feature_range=(0, 1))
    
    def add_technical_indicators(self, df):
        """
        Ajoute des indicateurs techniques
        """
        # Important: on travaille sur une copie pour éviter les effets de bord
        # et les warnings Pandas (Copy-on-Write / chained assignment).
        df = df.copy()
        
        # Moving Averages
        df.loc[:, 'sma_20'] = df['close'].rolling(window=20).mean()
        df.loc[:, 'sma_50'] = df['close'].rolling(window=50).mean()
        df.loc[:, 'ema_12'] = df['close'].ewm(span=12).mean()
        df.loc[:, 'ema_26'] = df['close'].ewm(span=26).mean()
        
        # MACD
        df.loc[:, 'macd'] = df['ema_12'] - df['ema_26']
        df.loc[:, 'macd_signal'] = df['macd'].ewm(span=9).mean()
        df.loc[:, 'macd_histogram'] = df['macd'] - df['macd_signal']
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df.loc[:, 'rsi'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        df.loc[:, 'bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df.loc[:, 'bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df.loc[:, 'bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df.loc[:, 'bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        df.loc[:, 'bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Volatility
        df.loc[:, 'returns'] = df['close'].pct_change()
        df.loc[:, 'volatility'] = df['returns'].rolling(window=20).std()
        
        # Price features
        df.loc[:, 'high_low_pct'] = (df['high'] - df['low']) / df['low']
        df.loc[:, 'close_open_pct'] = (df['close'] - df['open']) / df['open']
        
        # Lag features
        for i in range(1, 6):
            df.loc[:, f'close_lag_{i}'] = df['close'].shift(i)
            if 'volume' in df.columns:
                df.loc[:, f'volume_lag_{i}'] = df['volume'].shift(i)
        
        return df
    
    def prepare_features(self, df, target_col='close'):
        """
        Prépare les features pour l'entraînement
        """
        df = self.add_technical_indicators(df)
        df = df.dropna()
        
        feature_cols = [
            'open', 'high', 'low', 'close', 'volume',
            'sma_20', 'sma_50', 'ema_12', 'ema_26',
            'macd', 'macd_signal', 'macd_histogram',
            'rsi', 'bb_upper', 'bb_lower', 'bb_position',
            'volatility', 'high_low_pct', 'close_open_pct',
            'close_lag_1', 'close_lag_2', 'close_lag_3',
            'volume_lag_1', 'volume_lag_2'
        ]
        
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        X = df[feature_cols].values
        y = df[target_col].values.reshape(-1, 1)
        
        return X, y, df.index, feature_cols
    
    def create_sequences(self, X, y, sequence_length=None):
        """
        Pour RandomForest: retourne les données telles quelles (pas de séquences)
        """
        return X, y
    
    def fit_transform(self, X, y):
        """
        Fit et transforme les données
        """
        X_scaled = self.scaler.fit_transform(X)
        y_scaled = self.target_scaler.fit_transform(y)
        return X_scaled, y_scaled
    
    def transform(self, X, y=None):
        """
        Transforme de nouvelles données
        """
        X_scaled = self.scaler.transform(X)
        if y is not None:
            y_scaled = self.target_scaler.transform(y)
            return X_scaled, y_scaled
        return X_scaled
    
    def inverse_transform_target(self, y_scaled):
        """
        Inverse la transformation du target
        """
        return self.target_scaler.inverse_transform(y_scaled)
