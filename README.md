# EUR/USD Predictor AI 🤖📈

Système de prédiction EUR/USD en temps réel avec modèle RandomForest et API Twelve Data.

## 🎯 Fonctionnalités

- **Prédictions 5 minutes** : Prédit la tendance (haussière/baissière) pour les 5 prochaines minutes
- **Signaux de trading** : ACHETER (BUY) ou VENDRE (SELL) avec force du signal
- **Entraînement continu** : Réentraîne automatiquement le modèle toutes les 30 minutes
- **21 indicateurs techniques** : RSI, MACD, Bollinger Bands, Moving Averages, etc.
- **Précision** : ~0.3 pips d'erreur moyenne

## 🚀 Installation

```bash
# Cloner le repo
git clone https://github.com/votre-username/eurusd-predictor-ai.git
cd eurusd-predictor-ai

# Installer les dépendances
pip install -r requirements.txt

# Configurer la clé API Twelve Data
cp .env.example .env
# Éditer .env avec votre clé API
```

## 📊 Configuration

1. **Obtenir une clé API** : [twelvedata.com](https://twelvedata.com) (gratuit)
2. **Créer le fichier .env** :
```
TWELVE_DATA_API_KEY=votre_cle_api_ici
```

## 🎮 Usage

### Mode Live (Prédictions + Entraînement)

```bash
python live_5min.py
```

Le système va :
1. Prédire la tendance des 5 prochaines minutes
2. Afficher le signal (ACHETER/VENDRE)
3. Attendre 5 minutes
4. Répéter en boucle

### Entraînement unique

```bash
python live_5min.py --train-only
```

## 📈 Exemple de sortie

```
============================================================
   🟢 SIGNAL DE TRADING 5MIN EUR/USD 🟢
============================================================

   Heure actuelle:  14:34:24
   Prix actuel:     1.14816

   >>> PREDICTION DANS 5 MINUTES <<<
   Prix prédit:     1.14833
   Mouvement:       +1.7 pips (+0.015%)

   📈 ⬆️
   TENDANCE: HAUSSE
   SIGNAL:   ACHETER
   FORCE:    MODERE (45%)

   Precision modele: ±0.32 pips
============================================================
   CONCLUSION: Les prochaines 5 minutes seront haussieres
============================================================
```

## 🧠 Architecture

```
┌─────────────────────────────────────────┐
│           Twelve Data API               │
│         (Données EUR/USD 5min)        │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│          Feature Engineer               │
│  - 21 indicateurs techniques            │
│  - Normalisation                        │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│         RandomForest Model              │
│  - 100 estimateurs                      │
│  - Prédiction prix +5min                │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│        Signal Generator                 │
│  - Direction (HAUSSE/BAISSE)          │
│  - Force du signal (FAIBLE/MODERE/FORT) │
│  - Recommandation (BUY/SELL)            │
└─────────────────────────────────────────┘
```

## 📁 Structure

```
eurusd-predictor-ai/
├── live_5min.py           # Script principal
├── data_fetcher.py        # Client API Twelve Data
├── feature_engineer.py    # 21+ indicateurs techniques
├── predictor.py           # Modèle RandomForest
├── requirements.txt       # Dépendances
├── .env                   # Clé API (non versionnée)
└── README.md             # Ce fichier
```

## ⚠️ Avertissement

**Ce projet est à but éducatif uniquement.**
- Les prédictions ne garantissent pas les gains
- Le trading comporte des risques de perte
- Testez toujours sur compte démo avant trading réel

## 📝 License

MIT License - Libre d'utilisation et modification

---

⭐ **Star** ce repo si vous le trouvez utile !
