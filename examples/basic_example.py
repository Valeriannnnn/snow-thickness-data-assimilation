"""Exemple basique d'utilisation du modèle d'assimilation de neige."""

import numpy as np
import sys
from pathlib import Path

# Ajoute le répertoire parent au chemin
sys.path.insert(0, str(Path(__file__).parent.parent))

from snow_model.physics_model import SnowPhysicsModel
from snow_model.ensemble_kalman_filter import EnsembleKalmanFilter
from snow_model.observation_operator import LidarObservationOperator
from snow_model.utils import compute_statistics, plot_1d_analysis


def main():
    """Exécute l'exemple basique."""
    print("="*60)
    print("Exemple Basique: Modèle de Neige avec Assimilation")
    print("="*60)
    
    # ====================
    # 1. Configuration
    # ====================
    n_points = 10  # Nombre de points spatiaux
    n_time = 100   # Nombre de pas de temps
    n_members = 50  # Nombre de membres d'ensemble
    
    # Crée les données météorologiques synthétiques
    print("\n1. Génération des données météorologiques...")
    time = np.arange(n_time)
    
    # Température: varie entre -10 et 10°C
    temperature = (
        5 * np.sin(2 * np.pi * time / n_time) + 
        np.random.randn(n_time) * 2
    )
    temperature = np.tile(temperature[:, np.newaxis], (1, n_points))
    
    # Précipitations: pics aléatoires
    precipitation = np.zeros((n_time, n_points))
    for i in range(10):
        peak_time = np.random.randint(0, n_time)
        precipitation[peak_time, :] = np.random.uniform(10, 30, n_points)
    
    # Élévation: augmente d'ouest en est
    elevation = np.linspace(500, 1500, n_points)
    
    forcing_data = {
        'precipitation': precipitation[0, :],
        'temperature': temperature[0, :],
        'elevation': elevation,
    }
    
    # ====================
    # 2. Modèle Physique
    # ====================
    print("\n2. Initialisation du modèle physique...")
    model = SnowPhysicsModel()
    
    # État initial
    initial_state = np.zeros(n_points) + 50  # 50 mm de neige initialement
    
    # Simule la trajectoire vraie
    print("   Simulation de la trajectoire vraie...")
    trajectory_true = model.run_simulation(
        initial_state,
        precipitation,
        temperature,
        elevation,
    )
    
    print(f"   Épaisseur moyenne au début: {trajectory_true[0].mean():.1f} mm")
    print(f"   Épaisseur moyenne à la fin: {trajectory_true[-1].mean():.1f} mm")
    
    # ====================
    # 3. Observations Synthétiques
    # ====================
    print("\n3. Génération des observations...")
    lidar_op = LidarObservationOperator()
    
    # Crée des observations à certains pas de temps
    observation_times = [20, 40, 60, 80]
    observations_list = []
    
    for t in observation_times:
        # Ajoute du bruit aux observations
        noisy_obs = trajectory_true[t] + np.random.randn(n_points) * 5
        observation_indices = np.arange(n_points)
        uncertainties = np.full(n_points, 5.0)  # 5 mm
        
        observations_list.append(
            (noisy_obs, observation_indices, uncertainties)
        )
        print(f"   Observation à t={t}: {len(noisy_obs)} points")
    
    # ====================
    # 4. Filtre Kalman d'Ensemble
    # ====================
    print(f"\n4. Exécution du Filtre Kalman d'Ensemble ({n_members} membres)...")
    
    def model_step(state, forcing, dt):
        """Fonction du modèle pour EnKF."""
        return model.step(
            state,
            forcing['precipitation'],
            forcing['temperature'],
            forcing['elevation'],
        )
    
    # Initialise EnKF
    enkf = EnsembleKalmanFilter(
        model_func=model_step,
        n_members=n_members,
        seed=42,
    )
    
    # Initialise l'ensemble
    initial_mean = initial_state.copy()
    initial_std = np.ones(n_points) * 10  # 10 mm d'incertitude
    enkf.initialize_ensemble(initial_mean, initial_std)
    
    # Prépare les donn��es de forçage
    forcing_timeseries = []
    for t in range(n_time):
        forcing_timeseries.append({
            'precipitation': precipitation[t, :],
            'temperature': temperature[t, :],
            'elevation': elevation,
        })
    
    # Exécute le filtre
    analyzed_means, analyzed_stds = enkf.run_filter(
        forcing_timeseries,
        observations_list,
        observation_times,
        inflation_factor=1.05,
    )
    
    # ====================
    # 5. Évaluation
    # ====================
    print("\n5. Évaluation des résultats...")
    
    # Calcule les statistiques
    stats = compute_statistics(
        analyzed_means.flatten(),
        trajectory_true.flatten(),
    )
    
    print(f"   RMSE: {stats['RMSE']:.2f} mm")
    print(f"   MAE: {stats['MAE']:.2f} mm")
    print(f"   Biais: {stats['bias']:.2f} mm")
    print(f"   R²: {stats['R2']:.3f}")
    
    # ====================
    # 6. Visualisation
    # ====================
    print("\n6. Génération des graphiques...")
    
    # Prend un point au centre
    point_idx = n_points // 2
    
    plot_1d_analysis(
        time,
        trajectory_true[:, point_idx],
        analyzed_means[:, point_idx],
        analyzed_stds[:, point_idx],
        title=f"Profil de Neige - Point {point_idx}",
    )
    
    print("\n" + "="*60)
    print("Exemple terminé avec succès!")
    print("="*60)


if __name__ == "__main__":
    main()
