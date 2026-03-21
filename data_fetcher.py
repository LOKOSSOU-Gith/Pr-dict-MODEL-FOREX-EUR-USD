from twelvedata import TDClient
import pandas as pd
import numpy as np
from dotenv import load_dotenv
import os

load_dotenv()

class TwelveDataClient:
    def __init__(self, api_key=None):
        # La clé peut venir:
        # - d'un paramètre api_key (prioritaire)
        # - ou d'une variable d'environnement TWELVE_DATA_API_KEY (Render/.env)
        self.api_key = api_key or os.getenv('TWELVE_DATA_API_KEY')
        if not self.api_key:
            raise ValueError("API key required. Set TWELVE_DATA_API_KEY environment variable.")
        # Client officiel TwelveData
        self.client = TDClient(apikey=self.api_key)
    
    def get_forex_data(self, symbol="EUR/USD", interval="1h", outputsize=5000):
        """
        Récupère les données forex historiques

        Retour:
        - DataFrame indexé par datetime (UTC)
        - Colonnes typiques: open/high/low/close et parfois volume (selon la source)
        """
        try:
            ts = self.client.time_series(
                symbol=symbol,
                interval=interval,
                outputsize=outputsize,
                timezone="UTC"
            )
            df = ts.as_pandas()
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            return df
        except Exception as e:
            print(f"Erreur lors de la récupération des données: {e}")
            return None
    
    def get_latest_price(self, symbol="EUR/USD"):
        """
        Récupère le dernier prix
        """
        try:
            data = self.client.quote(symbol=symbol)
            return data.as_json()
        except Exception as e:
            print(f"Erreur: {e}")
            return None
