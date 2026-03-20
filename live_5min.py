import os
import time
import logging
import threading
from datetime import datetime, timedelta
import numpy as np
from sklearn.model_selection import train_test_split
from data_fetcher import TwelveDataClient
from feature_engineer import FeatureEngineer
from predictor import ForexPredictor
import joblib

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('live_5min.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class LiveTrader5Min:
    """
    Système de trading en direct avec prédictions et entraînement continu sur 5 minutes
    """
    def __init__(self, symbol="EUR/USD", prediction_minutes=5):
        self.symbol = symbol
        self.interval = "5min"  # Intervalle 5 minutes
        self.prediction_minutes = prediction_minutes
        self.is_running = False
        self.last_prediction = None
        self.last_training_time = None
        self.best_error = float('inf')
        
        # Charger ou créer le feature engineer
        if os.path.exists('models_5min/feature_engineer.pkl'):
            self.engineer = joblib.load('models_5min/feature_engineer.pkl')
            logger.info("[OK] Feature engineer 5min charge")
        else:
            self.engineer = FeatureEngineer()
            logger.info("[OK] Nouveau feature engineer 5min cree")
        
        # Charger ou créer le modèle
        self.predictor = ForexPredictor(n_estimators=100, max_depth=20)
        if os.path.exists('models_5min/forex_predictor/model.pkl'):
            self.predictor.load('models_5min/forex_predictor')
            logger.info("[OK] Modele 5min charge")
        else:
            logger.info("[!] Aucun modele 5min trouve, entrainement necessaire")
    
    def train_model(self):
        """
        Entraîne le modèle avec les dernières données 5min
        """
        logger.info("\n" + "=" * 50)
        logger.info("ENTRAINEMENT 5MIN EN COURS...")
        logger.info("=" * 50)
        
        try:
            api_key = os.getenv('TWELVE_DATA_API_KEY')
            if not api_key:
                logger.error("[!] Cle API non trouvee")
                return False
            
            client = TwelveDataClient(api_key)
            # Récupérer plus de données pour 5min (plus de points nécessaires)
            df = client.get_forex_data(symbol=self.symbol, interval=self.interval, outputsize=5000)
            
            if df is None or len(df) < 200:
                logger.error(f"[!] Pas assez de donnees 5min: {len(df) if df is not None else 0} points")
                return False
            
            logger.info(f"[OK] {len(df)} points 5min recuperes")
            logger.info(f"    Periode: {df.index[0]} a {df.index[-1]}")
            
            # Préparer les features
            X, y, dates, feature_cols = self.engineer.prepare_features(df)
            
            if len(X) < 100:
                logger.error(f"[!] Pas assez de samples apres feature engineering: {len(X)}")
                return False
            
            logger.info(f"[OK] {len(feature_cols)} features, {len(X)} samples")
            
            # Normaliser
            X_scaled, y_scaled = self.engineer.fit_transform(X, y)
            
            # Pas besoin de séquences pour RandomForest
            X_seq, y_seq = self.engineer.create_sequences(X_scaled, y_scaled)
            
            # Split
            test_size = min(0.15, 500 / len(X_seq))  # Max 500 samples pour test
            val_size = min(0.15, 500 / len(X_seq))
            
            X_temp, X_test, y_temp, y_test = train_test_split(
                X_seq, y_seq, test_size=test_size, shuffle=False
            )
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_size, shuffle=False
            )
            
            logger.info(f"[OK] Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
            
            # Entraîner
            self.predictor.build_model(n_features=X_train.shape[1])
            self.predictor.train(X_train, y_train, X_val, y_val)
            
            # Évaluer
            y_pred_scaled = self.predictor.predict(X_test)
            y_pred = self.engineer.inverse_transform_target(y_pred_scaled)
            y_actual = self.engineer.inverse_transform_target(y_test)
            
            # Erreur en pips (1 pip = 0.0001 pour EUR/USD)
            mae_pips = np.mean(np.abs(y_pred - y_actual)) * 10000
            logger.info(f"[OK] Erreur test: {mae_pips:.2f} pips")
            
            # Sauvegarder si meilleur
            if mae_pips < self.best_error:
                logger.info(f"[OK] Nouveau meilleur modele! ({self.best_error:.2f} -> {mae_pips:.2f} pips)")
                self.best_error = mae_pips
                
                os.makedirs('models_5min', exist_ok=True)
                self.predictor.save('models_5min/forex_predictor')
                joblib.dump(self.engineer, 'models_5min/feature_engineer.pkl')
                joblib.dump(feature_cols, 'models_5min/feature_columns.pkl')
                logger.info("[OK] Modele 5min sauvegarde")
            
            # Top features
            importance = self.predictor.get_feature_importance(feature_cols)
            logger.info("Top 3 features:")
            for feat, imp in importance[:3]:
                logger.info(f"  {feat}: {imp:.3f}")
            
            self.last_training_time = datetime.now()
            logger.info("[OK] Entrainement 5min termine")
            return True
            
        except Exception as e:
            logger.error(f"[!] Erreur entrainement: {e}", exc_info=True)
            return False
    
    def predict_next(self):
        """
        Prédit le prix pour les 5 prochaines minutes
        """
        try:
            api_key = os.getenv('TWELVE_DATA_API_KEY')
            if not api_key:
                logger.error("[!] Cle API non trouvee")
                return None
            
            client = TwelveDataClient(api_key)
            # Récupérer suffisamment d'historique pour calculer les indicateurs
            df = client.get_forex_data(symbol=self.symbol, interval=self.interval, outputsize=100)
            
            if df is None or len(df) < 50:
                logger.warning(f"[!] Pas assez de donnees pour prediction: {len(df) if df is not None else 0} points")
                return None
            
            current_price = df['close'].iloc[-1]
            
            # Vérifier que le modèle est chargé
            if not self.predictor.is_trained:
                logger.warning("[!] Modele non entraine, impossible de predire")
                return None
            
            # Charger les colonnes de features
            if os.path.exists('models_5min/feature_columns.pkl'):
                feature_cols = joblib.load('models_5min/feature_columns.pkl')
            else:
                logger.error("[!] Colonnes de features non trouvees")
                return None
            
            # Préparer les features
            current_df = self.engineer.add_technical_indicators(df)
            current_df = current_df.dropna()
            
            if len(current_df) < 1:
                logger.warning("[!] Pas assez de donnees apres traitement")
                return None
            
            # Prendre la dernière ligne
            last_row = current_df[feature_cols].iloc[-1:].values
            last_scaled = self.engineer.scaler.transform(last_row)
            
            # Prédire
            pred_scaled = self.predictor.predict(last_scaled)[0][0]
            prediction = self.engineer.target_scaler.inverse_transform([[pred_scaled]])[0][0]
            
            # Calculer le changement et le signal de trading
            change = ((prediction - current_price) / current_price) * 100
            pips_change = (prediction - current_price) * 10000
            
            # Signal de trading
            if prediction > current_price:
                direction = "HAUSSE"
                signal = "ACHETER (BUY)"
                confidence = min(abs(pips_change) / 2, 100)  # Confiance basée sur le mouvement prédit
            else:
                direction = "BAISSE"
                signal = "VENDRE (SELL)"
                confidence = min(abs(pips_change) / 2, 100)
            
            # Force du signal
            if confidence > 70:
                strength = "FORT"
            elif confidence > 40:
                strength = "MODERE"
            else:
                strength = "FAIBLE"
            
            self.last_prediction = {
                'current_price': current_price,
                'predicted_price': prediction,
                'change_pct': change,
                'change_pips': pips_change,
                'direction': direction,
                'signal': signal,
                'strength': strength,
                'confidence': confidence,
                'timestamp': datetime.now(),
                'error_pips': self.best_error
            }
            
            return self.last_prediction
            
        except Exception as e:
            logger.error(f"[!] Erreur prediction: {e}", exc_info=True)
            return None
    
    def display_prediction(self, pred):
        """
        Affiche la prédiction de façon claire avec signal de trading
        """
        if pred is None:
            return
        
        # Couleurs et symboles
        if pred['direction'] == "HAUSSE":
            arrow = "📈 ⬆️"
            signal_color = "ACHETER"
            bg_icon = "🟢"
        else:
            arrow = "📉 ⬇️"
            signal_color = "VENDRE"
            bg_icon = "🔴"
        
        print("\n" + "=" * 60)
        print(f"   {bg_icon} SIGNAL DE TRADING 5MIN EUR/USD {bg_icon}")
        print("=" * 60)
        print(f"\n   Heure actuelle:  {pred['timestamp'].strftime('%H:%M:%S')}")
        print(f"   Prix actuel:     {pred['current_price']:.5f}")
        print(f"\n   >>> PREDICTION DANS 5 MINUTES <<<")
        print(f"   Prix prédit:     {pred['predicted_price']:.5f}")
        print(f"   Mouvement:       {pred['change_pips']:+.1f} pips ({pred['change_pct']:+.3f}%)")
        print(f"\n   {arrow}")
        print(f"   TENDANCE: {pred['direction']}")
        print(f"   SIGNAL:   {signal_color}")
        print(f"   FORCE:    {pred['strength']} ({pred['confidence']:.0f}%)")
        print(f"\n   Precision modele: ±{pred['error_pips']:.1f} pips")
        print("=" * 60)
        print(f"   CONCLUSION: Les prochaines 5 minutes seront {pred['direction'].lower()}eres")
        print("=" * 60)
    
    def run_live(self):
        """
        Boucle principale: entraînement + prédiction en continu
        """
        logger.info("\n" + "=" * 60)
        logger.info("MODE LIVE 5MIN DEMARRE")
        logger.info("Entrainement + Predictions toutes les 5 minutes")
        logger.info("=" * 60)
        
        self.is_running = True
        
        # Premier entraînement si nécessaire
        if not self.predictor.is_trained:
            logger.info("\n[1] Premier entrainement necessaire...")
            success = self.train_model()
            if not success:
                logger.error("[!] Echec entrainement initial - arret")
                return
        
        cycle = 0
        
        while self.is_running:
            try:
                cycle += 1
                now = datetime.now()
                
                print("\n" + "=" * 60)
                print(f"CYCLE #{cycle} - {now.strftime('%Y-%m-%d %H:%M:%S')}")
                print("=" * 60)
                
                # 1. Faire une prédiction
                print("\n[1] Prediction en cours...")
                pred = self.predict_next()
                if pred:
                    self.display_prediction(pred)
                    logger.info(f"[OK] Signal {pred['signal']} - {pred['direction']} de {pred['change_pips']:+.1f} pips (force: {pred['strength']})")
                else:
                    logger.warning("[!] Prediction echouee")
                
                # 2. Réentraîner toutes les 30 minutes (6 cycles de 5min)
                if self.last_training_time is None or \
                   (now - self.last_training_time).total_seconds() > 1800:  # 30 min
                    print("\n[2] Reentrainement programme (30min ecoulees)...")
                    self.train_model()
                else:
                    minutes_since_train = (now - self.last_training_time).total_seconds() / 60
                    print(f"\n[2] Prochain entrainement dans {30 - minutes_since_train:.0f} minutes")
                
                # 3. Attendre 5 minutes avant prochain cycle
                print(f"\n[3] Attente 5 minutes pour prochain cycle...")
                logger.info("Attente 5 minutes...")
                
                # Attendre mais permettre l'interruption
                for i in range(300):  # 300 secondes = 5 minutes
                    if not self.is_running:
                        break
                    time.sleep(1)
                
            except KeyboardInterrupt:
                print("\n\n[!] Arret demande par utilisateur")
                self.is_running = False
                break
            except Exception as e:
                logger.error(f"[!] Erreur cycle: {e}", exc_info=True)
                print(f"\n[!] Erreur: {e}")
                print("Reprise dans 60 secondes...")
                time.sleep(60)
        
        logger.info("\n[OK] Systeme live 5min arrete")
        print("\n" + "=" * 60)
        print("SYSTEME ARRETE")
        print("=" * 60)

def main():
    import argparse
    parser = argparse.ArgumentParser(description='Trading live 5min EUR/USD')
    parser.add_argument('--train-only', action='store_true', help='Entrainer une fois et sortir')
    args = parser.parse_args()
    
    trader = LiveTrader5Min()
    
    if args.train_only:
        trader.train_model()
    else:
        trader.run_live()

if __name__ == "__main__":
    main()
