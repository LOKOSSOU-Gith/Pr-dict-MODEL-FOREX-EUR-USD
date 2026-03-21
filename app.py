import os
import time
import logging
import threading
from datetime import datetime
from flask import Flask, jsonify
import numpy as np
from data_fetcher import TwelveDataClient
from feature_engineer import FeatureEngineer
from predictor import ForexPredictor
import joblib

app = Flask(__name__)

# Configuration du logging
# Le log est visible:
# - dans la console Render
# - et dans le fichier live_5min.log (utile en local)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('live_5min.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class LiveTraderDashboard:
    def __init__(self, symbol="EUR/USD", prediction_minutes=5):
        # Configuration "métier"
        self.symbol = symbol
        self.interval = "5min"
        self.prediction_minutes = prediction_minutes

        # Etat runtime (utilisé par le dashboard)
        self.last_prediction = None
        self.last_training_time = None
        self.best_error = float('inf')
        self.prediction_count = 0
        self.prediction_history = []
        self.max_history = 50
        self.is_running = False
        self.thread = None
        
        # Chargement du FeatureEngineer (scalers + logique indicateurs)
        if os.path.exists('models_5min/feature_engineer.pkl'):
            self.engineer = joblib.load('models_5min/feature_engineer.pkl')
            logger.info("[OK] Feature engineer charge")
        else:
            self.engineer = FeatureEngineer()
            logger.info("[OK] Nouveau feature engineer cree")
        
        # Chargement du modèle si déjà entraîné
        self.predictor = ForexPredictor(n_estimators=100, max_depth=20)
        if os.path.exists('models_5min/forex_predictor/model.pkl'):
            self.predictor.load('models_5min/forex_predictor')
            logger.info("[OK] Modele charge")
        else:
            logger.info("[!] Aucun modele trouve, entrainement necessaire")
    
    def train_model(self):
        # Entraînement complet:
        # - fetch 5min
        # - feature engineering + scaling
        # - fit RandomForest
        # - mesure MAE en pips
        logger.info("ENTRAINEMENT EN COURS...")
        
        try:
            api_key = os.getenv('TWELVE_DATA_API_KEY')
            if not api_key:
                logger.error("[!] Cle API non trouvee")
                return False
            
            client = TwelveDataClient(api_key)
            df = client.get_forex_data(symbol=self.symbol, interval=self.interval, outputsize=5000)
            
            if df is None or len(df) < 200:
                logger.error(f"[!] Pas assez de donnees: {len(df) if df is not None else 0} points")
                return False
            
            logger.info(f"[OK] {len(df)} points recuperes")
            
            X, y, dates, feature_cols = self.engineer.prepare_features(df)
            
            if len(X) < 100:
                logger.error(f"[!] Pas assez de samples: {len(X)}")
                return False
            
            logger.info(f"[OK] {len(feature_cols)} features, {len(X)} samples")
            
            from sklearn.model_selection import train_test_split
            X_scaled, y_scaled = self.engineer.fit_transform(X, y)
            X_seq, y_seq = self.engineer.create_sequences(X_scaled, y_scaled)
            
            test_size = min(0.15, 500 / len(X_seq))
            val_size = min(0.15, 500 / len(X_seq))
            
            X_temp, X_test, y_temp, y_test = train_test_split(X_seq, y_seq, test_size=test_size, shuffle=False)
            X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_size, shuffle=False)
            
            self.predictor.build_model(n_features=X_train.shape[1])
            self.predictor.train(X_train, y_train, X_val, y_val)
            
            y_pred_scaled = self.predictor.predict(X_test)
            y_pred = self.engineer.inverse_transform_target(y_pred_scaled)
            y_actual = self.engineer.inverse_transform_target(y_test)
            
            mae_pips = np.mean(np.abs(y_pred - y_actual)) * 10000
            logger.info(f"[OK] Erreur test: {mae_pips:.2f} pips")
            
            if mae_pips < self.best_error:
                logger.info(f"[OK] Nouveau meilleur modele!")
                self.best_error = mae_pips
                
                os.makedirs('models_5min', exist_ok=True)
                self.predictor.save('models_5min/forex_predictor')
                joblib.dump(self.engineer, 'models_5min/feature_engineer.pkl')
                joblib.dump(feature_cols, 'models_5min/feature_columns.pkl')
            
            self.last_training_time = datetime.now()
            logger.info("[OK] Entrainement termine")
            return True
            
        except Exception as e:
            logger.error(f"[!] Erreur entrainement: {e}", exc_info=True)
            return False
    
    def predict_next(self):
        # Prédiction ponctuelle:
        # - fetch dernières bougies 5min
        # - re-calcul indicateurs
        # - scale avec le scaler déjà fit
        # - predict 1 step (horizon 5min)
        try:
            api_key = os.getenv('TWELVE_DATA_API_KEY')
            if not api_key:
                logger.error("[!] Cle API non trouvee")
                return None
            
            client = TwelveDataClient(api_key)
            df = client.get_forex_data(symbol=self.symbol, interval=self.interval, outputsize=100)
            
            if df is None or len(df) < 50:
                logger.warning(f"[!] Pas assez de donnees: {len(df) if df is not None else 0} points")
                return None
            
            current_price = df['close'].iloc[-1]
            
            if not self.predictor.is_trained:
                logger.warning("[!] Modele non entraine")
                return None
            
            if os.path.exists('models_5min/feature_columns.pkl'):
                feature_cols = joblib.load('models_5min/feature_columns.pkl')
            else:
                logger.error("[!] Colonnes de features non trouvees")
                return None
            
            current_df = self.engineer.add_technical_indicators(df)
            current_df = current_df.dropna()
            
            if len(current_df) < 1:
                logger.warning("[!] Pas assez de donnees apres traitement")
                return None
            
            last_row = current_df[feature_cols].iloc[-1:].values
            last_scaled = self.engineer.scaler.transform(last_row)
            
            pred_scaled = self.predictor.predict(last_scaled)[0][0]
            prediction = self.engineer.target_scaler.inverse_transform([[pred_scaled]])[0][0]
            
            change = ((prediction - current_price) / current_price) * 100
            pips_change = (prediction - current_price) * 10000
            
            if prediction > current_price:
                direction = "HAUSSE"
                signal = "ACHETER"
                confidence = min(abs(pips_change) / 2, 100)
            else:
                direction = "BAISSE"
                signal = "VENDRE"
                confidence = min(abs(pips_change) / 2, 100)
            
            if confidence > 70:
                strength = "FORT"
            elif confidence > 40:
                strength = "MODERE"
            else:
                strength = "FAIBLE"
            
            self.prediction_count += 1
            pred_data = {
                'current_price': round(current_price, 5),
                'predicted_price': round(prediction, 5),
                'change_pct': round(change, 3),
                'change_pips': round(pips_change, 1),
                'direction': direction,
                'signal': signal,
                'strength': strength,
                'confidence': round(confidence, 1),
                'timestamp': datetime.now().strftime('%H:%M:%S'),
                'error_pips': round(self.best_error, 1),
                'prediction_number': self.prediction_count
            }
            
            self.last_prediction = pred_data
            self.prediction_history.insert(0, pred_data)
            if len(self.prediction_history) > self.max_history:
                self.prediction_history.pop()
            
            return pred_data
            
        except Exception as e:
            logger.error(f"[!] Erreur prediction: {e}", exc_info=True)
            return None
    
    def should_retrain(self):
        # On ré-entraine toutes les 30 minutes (pour rester proche du marché)
        if self.last_training_time is None:
            return True
        minutes_since = (datetime.now() - self.last_training_time).total_seconds() / 60
        return minutes_since > 30
    
    def auto_predict_loop(self):
        # Boucle background:
        # - ré-entraine si besoin
        # - génère une prédiction
        # - dort 5 minutes
        self.is_running = True
        logger.info("BOUCLE AUTO DEMARREE")
        
        while self.is_running:
            try:
                if self.should_retrain():
                    logger.info("Reentrainement automatique...")
                    self.train_model()
                
                pred = self.predict_next()
                if pred:
                    logger.info(f"Prediction #{pred['prediction_number']}: {pred['signal']} - {pred['direction']}")
                
                time.sleep(300)
            except Exception as e:
                logger.error(f"[!] Erreur boucle: {e}")
                time.sleep(60)
    
    def start_auto(self):
        # Démarre le thread en arrière-plan (si pas déjà lancé)
        if not self.predictor.is_trained:
            logger.info("Premier entrainement...")
            self.train_model()
        
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self.auto_predict_loop)
            self.thread.daemon = True
            self.thread.start()
            logger.info("Thread auto demarre")

# Initialiser le trader
trader = LiveTraderDashboard()
trader.start_auto()

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EUR/USD Predictor - Tableau de Bord</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            color: #fff;
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        h1 {
            text-align: center;
            font-size: 2.5rem;
            margin-bottom: 30px;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        .card {
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
            border-radius: 15px;
            padding: 25px;
            border: 1px solid rgba(255,255,255,0.2);
            transition: transform 0.3s;
        }
        .card:hover { transform: translateY(-5px); }
        .card-title {
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            opacity: 0.8;
            margin-bottom: 10px;
        }
        .card-value {
            font-size: 2rem;
            font-weight: bold;
        }
        .signal-buy {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        }
        .signal-sell {
            background: linear-gradient(135deg, #cb2d3e 0%, #ef473a 100%);
        }
        .price-up { color: #38ef7d; }
        .price-down { color: #ef473a; }
        .arrow {
            font-size: 1.5rem;
            margin-left: 10px;
        }
        .status-badge {
            display: inline-block;
            padding: 5px 15px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: bold;
        }
        .status-active { background: #38ef7d; color: #000; }
        .status-inactive { background: #ef473a; color: #fff; }
        .history-table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }
        .history-table th, .history-table td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }
        .history-table th {
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.8rem;
            letter-spacing: 1px;
        }
        .btn {
            background: rgba(255,255,255,0.2);
            border: 1px solid rgba(255,255,255,0.3);
            color: #fff;
            padding: 10px 20px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 0.9rem;
            transition: all 0.3s;
            margin: 5px;
        }
        .btn:hover {
            background: rgba(255,255,255,0.3);
        }
        .refresh-info {
            text-align: center;
            margin-top: 20px;
            opacity: 0.7;
            font-size: 0.9rem;
        }
        .loading {
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid rgba(255,255,255,0.3);
            border-radius: 50%;
            border-top-color: #fff;
            animation: spin 1s ease-in-out infinite;
        }
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 EUR/USD Predictor</h1>
        
        <div class="grid">
            <div class="card">
                <div class="card-title">💶 Prix Actuel</div>
                <div class="card-value" id="currentPrice">--</div>
            </div>
            
            <div class="card" id="signalCard">
                <div class="card-title">📈 Signal de Trading</div>
                <div class="card-value" id="signal">--</div>
                <div id="strength" style="margin-top: 10px; font-size: 1rem;"></div>
            </div>
            
            <div class="card">
                <div class="card-title">🎯 Prix Prédit (5min)</div>
                <div class="card-value" id="predictedPrice">--</div>
                <div id="changeInfo" style="margin-top: 10px; font-size: 0.9rem;"></div>
            </div>
            
            <div class="card">
                <div class="card-title">🤖 État du Modèle</div>
                <div class="card-value">
                    <span id="modelStatus" class="status-badge">--</span>
                </div>
                <div id="modelInfo" style="margin-top: 10px; font-size: 0.9rem;"></div>
            </div>
            
            <div class="card">
                <div class="card-title">📉 Erreur Moyenne</div>
                <div class="card-value" id="errorPips">--</div>
                <div style="margin-top: 10px; font-size: 0.9rem;">pips</div>
            </div>
            
            <div class="card">
                <div class="card-title">🔄 Prédictions</div>
                <div class="card-value" id="predictionCount">--</div>
                <div id="lastUpdate" style="margin-top: 10px; font-size: 0.9rem;"></div>
            </div>
        </div>
        
        <div class="card">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px;">
                <h2>📜 Historique des Prédictions</h2>
                <div>
                    <button class="btn" onclick="refreshData()">🔄 Rafraîchir</button>
                    <button class="btn" onclick="forcePredict()">⚡ Prédire maintenant</button>
                    <button class="btn" onclick="forceTrain()">🎓 Entraîner</button>
                </div>
            </div>
            <table class="history-table">
                <thead>
                    <tr>
                        <th>#</th>
                        <th>Heure</th>
                        <th>Prix</th>
                        <th>Prédiction</th>
                        <th>Signal</th>
                        <th>Force</th>
                        <th>Confiance</th>
                    </tr>
                </thead>
                <tbody id="historyTable">
                    <tr><td colspan="7" style="text-align: center;">Chargement...</td></tr>
                </tbody>
            </table>
        </div>
        
        <div class="refresh-info">
            <span class="loading"></span> Mise à jour automatique toutes les 10 secondes
        </div>
    </div>
    
    <script>
        let currentData = null;
        
        async function fetchData() {
            try {
                const response = await fetch('/api/status');
                const data = await response.json();
                currentData = data;
                updateUI(data);
            } catch (error) {
                console.error('Erreur:', error);
            }
        }
        
        function updateUI(data) {
            // Prix actuel
            if (data.last_prediction) {
                document.getElementById('currentPrice').textContent = data.last_prediction.current_price.toFixed(5);
                document.getElementById('predictedPrice').textContent = data.last_prediction.predicted_price.toFixed(5);
                
                // Signal
                const signal = data.last_prediction.signal;
                const signalCard = document.getElementById('signalCard');
                const signalEl = document.getElementById('signal');
                const strengthEl = document.getElementById('strength');
                
                signalEl.textContent = signal;
                strengthEl.textContent = `Force: ${data.last_prediction.strength} (${data.last_prediction.confidence}%)`;
                
                if (signal === 'ACHETER') {
                    signalCard.className = 'card signal-buy';
                    signalEl.innerHTML = '🟢 ACHETER <span class="arrow">⬆️</span>';
                } else {
                    signalCard.className = 'card signal-sell';
                    signalEl.innerHTML = '🔴 VENDRE <span class="arrow">⬇️</span>';
                }
                
                // Changement
                const change = data.last_prediction.change_pips;
                const changeEl = document.getElementById('changeInfo');
                const arrow = change >= 0 ? '⬆️' : '⬇️';
                changeEl.innerHTML = `${arrow} ${Math.abs(change).toFixed(1)} pips (${data.last_prediction.change_pct.toFixed(3)}%)`;
                changeEl.className = change >= 0 ? 'price-up' : 'price-down';
                
                document.getElementById('lastUpdate').textContent = `Dernière: ${data.last_prediction.timestamp}`;
            }
            
            // Statut modèle
            const statusEl = document.getElementById('modelStatus');
            if (data.model_trained) {
                statusEl.textContent = '✅ ACTIF';
                statusEl.className = 'status-badge status-active';
            } else {
                statusEl.textContent = '❌ INACTIF';
                statusEl.className = 'status-badge status-inactive';
            }
            
            document.getElementById('modelInfo').textContent = 
                data.last_training ? `Entraîné à ${data.last_training}` : 'Non entraîné';
            
            document.getElementById('errorPips').textContent = data.best_error_pips.toFixed(1);
            document.getElementById('predictionCount').textContent = data.prediction_count;
            
            // Historique
            const tbody = document.getElementById('historyTable');
            if (data.history && data.history.length > 0) {
                tbody.innerHTML = data.history.slice(0, 10).map(p => `
                    <tr>
                        <td>${p.prediction_number}</td>
                        <td>${p.timestamp}</td>
                        <td>${p.current_price.toFixed(5)}</td>
                        <td>${p.predicted_price.toFixed(5)}</td>
                        <td style="color: ${p.signal === 'ACHETER' ? '#38ef7d' : '#ef473a'}">${p.signal}</td>
                        <td>${p.strength}</td>
                        <td>${p.confidence}%</td>
                    </tr>
                `).join('');
            }
        }
        
        async function refreshData() {
            await fetchData();
        }
        
        async function forcePredict() {
            try {
                await fetch('/api/predict');
                setTimeout(fetchData, 2000);
            } catch (error) {
                console.error('Erreur:', error);
            }
        }
        
        async function forceTrain() {
            try {
                await fetch('/api/train');
                setTimeout(fetchData, 10000);
            } catch (error) {
                console.error('Erreur:', error);
            }
        }
        
        // Rafraîchir toutes les 10 secondes
        setInterval(fetchData, 10000);
        
        // Chargement initial
        fetchData();
    </script>
</body>
</html>
'''

@app.route('/')
def home():
    # Page du tableau de bord (HTML + JS)
    return HTML_TEMPLATE

@app.route('/api/status')
def status():
    # API de statut: utilisée par le JS pour rafraîchir l'UI
    return jsonify({
        'model_trained': trader.predictor.is_trained,
        'last_training': trader.last_training_time.strftime('%H:%M:%S') if trader.last_training_time else None,
        'best_error_pips': round(trader.best_error, 2),
        'prediction_count': trader.prediction_count,
        'last_prediction': trader.last_prediction,
        'history': trader.prediction_history,
        'is_running': trader.is_running
    })

@app.route('/api/predict')
def predict():
    # Force une prédiction immédiate (bouton "Prédire maintenant")
    if trader.should_retrain():
        logger.info("Reentrainement automatique...")
        trader.train_model()
    
    pred = trader.predict_next()
    if pred:
        logger.info(f"Prediction #{pred['prediction_number']}: {pred['signal']} - {pred['direction']}")
        return jsonify({'success': True, 'prediction': pred})
    else:
        return jsonify({'success': False, 'error': 'Prediction failed'}), 500

@app.route('/api/train')
def train():
    # Force un entraînement immédiat (bouton "Entraîner")
    success = trader.train_model()
    return jsonify({'success': success})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 10000))
    app.run(host='0.0.0.0', port=port, debug=False)
