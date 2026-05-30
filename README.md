# Snow Thickness Data Assimilation Model

Un système complet de modélisation et d'assimilation de données pour estimer l'épaisseur de neige à partir de données météorologiques, topographiques et de vérités terrain (radar, UAV, LiDAR, etc.).

## Caractéristiques

- **Modèle Physique** : Calcul de l'épaisseur de neige basé sur les précipitations et la fonte saisonnière
- **Assimilation de Données** : Filtre de Kalman Étendu (EKF) et Filtre de Kalman d'Ensemble (EnKF)
- **Données d'Observation** : Support pour radar, UAV, LiDAR, stations météorologiques
- **Optimisation Spatiale** : Modélisation de la variation spatiale de l'épaisseur de neige

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation Rapide

```python
from snow_model.ensemble_kalman_filter import EnsembleKalmanFilter
from snow_model.data_loader import DataLoader

# Charger les données
loader = DataLoader()
meteo_data = loader.load_weather_data('data/meteo.csv')
observations = loader.load_observations('data/observations.nc')

# Initialiser le filtre
enkf = EnsembleKalmanFilter(n_members=100)

# Assimilation
results = enkf.run_assimilation(meteo_data, observations)
```

## Structure du Projet

```
.
├── snow_model/
│   ├── __init__.py
│   ├── physics_model.py          # Modèle physique de l'épaisseur de neige
│   ├── extended_kalman_filter.py # Filtre de Kalman Étendu
│   ├── ensemble_kalman_filter.py # Filtre de Kalman d'Ensemble
│   ├── observation_operator.py   # Opérateurs d'observation
│   ├── data_loader.py            # Chargement des données
│   └── utils.py                  # Utilitaires
├── data/                         # Répertoire des données
├── examples/                     # Exemples d'utilisation
├── tests/                        # Tests unitaires
├── requirements.txt
└── README.md
```

## Références Scientifiques

- Evensen, G. (2003). The Ensemble Kalman Filter: theoretical formulation and practical implementation
- Slater, A. G., & Clark, M. P. (2006). Snow Data Assimilation via an Ensemble Kalman Filter

## Licence

MIT
