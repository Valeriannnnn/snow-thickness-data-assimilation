"""Filtre de Kalman Étendu (EKF) pour l'assimilation de données."""

import numpy as np
from typing import Tuple, Callable, Optional
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class EKFState:
    """État du Filtre de Kalman Étendu."""
    
    state: np.ndarray  # Vecteur d'état (épaisseur de neige)
    covariance: np.ndarray  # Matrice de covariance
    state_std: np.ndarray = field(default_factory=lambda: np.array([]))  # Écart-type de l'état
    iteration: int = 0  # Numéro d'itération


class ExtendedKalmanFilter:
    """Filtre de Kalman Étendu pour l'assimilation de données de neige."""
    
    def __init__(
        self,
        model_func: Callable,
        observation_func: Callable,
        initial_state: np.ndarray,
        initial_covariance: np.ndarray,
        process_noise: np.ndarray,
        measurement_noise: np.ndarray,
    ):
        """Initialise le Filtre de Kalman Étendu.
        
        Args:
            model_func: Fonction du modèle (state, forcing) -> new_state
            observation_func: Fonction d'observation (state, coordinates) -> observations
            initial_state: État initial (shape: (n_points,))
            initial_covariance: Matrice de covariance initiale (shape: (n_points, n_points))
            process_noise: Bruit de processus (shape: (n_points,))
            measurement_noise: Bruit de mesure (shape: (n_obs,) ou scalaire)
        """
        self.model_func = model_func
        self.observation_func = observation_func
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        
        # État initial
        self.state = EKFState(
            state=initial_state.copy(),
            covariance=initial_covariance.copy(),
        )
        
        # Historique
        self.history = []
        
        logger.info(
            f"EKF initialisé avec état de dimension {len(initial_state)}"
        )
    
    def predict(
        self,
        forcing_data: dict,
        dt: float = 1.0,
    ) -> None:
        """Étape de prédiction (propagation du modèle).
        
        Args:
            forcing_data: Données de forçage (précipitations, température, etc.)
            dt: Pas de temps en jours
        """
        # Propagation de l'état
        self.state.state = self.model_func(
            self.state.state, forcing_data, dt
        )
        
        # Propagation de la covariance (linéarisation du modèle)
        # Pour simplifier: on augmente la covariance avec le bruit de processus
        process_noise_cov = np.diag(self.process_noise ** 2)
        self.state.covariance = (
            self.state.covariance + process_noise_cov
        )
        
        # Impose une limite inférieure pour éviter les singularités
        self.state.covariance = np.maximum(
            self.state.covariance, 1e-6
        )
        
        self.state.state_std = np.sqrt(np.diag(self.state.covariance))
        
        logger.debug(f"Prédiction EKF - État moyen: {self.state.state.mean():.2f} mm")
    
    def update(
        self,
        observations: np.ndarray,
        observation_indices: np.ndarray,
        measurement_uncertainties: Optional[np.ndarray] = None,
    ) -> float:
        """Étape de mise à jour (assimilation des observations).
        
        Args:
            observations: Vecteur d'observations (shape: (n_obs,))
            observation_indices: Indices des points observés (shape: (n_obs,))
            measurement_uncertainties: Incertitudes de mesure (shape: (n_obs,))
            
        Returns:
            innovation moyenne (différence observation-prédiction)
        """
        # Filtre les observations valides
        valid_mask = ~np.isnan(observations)
        observations = observations[valid_mask]
        observation_indices = observation_indices[valid_mask]
        
        if measurement_uncertainties is not None:
            measurement_uncertainties = measurement_uncertainties[valid_mask]
        else:
            measurement_uncertainties = np.full_like(
                observations, self.measurement_noise
            )
        
        if len(observations) == 0:
            logger.warning("Aucune observation valide pour la mise à jour")
            return 0.0
        
        # Matrice d'observation (H)
        H = np.zeros((len(observations), len(self.state.state)))
        for i, idx in enumerate(observation_indices):
            H[i, int(idx)] = 1.0
        
        # Matrice de covariance de mesure (R)
        R = np.diag(measurement_uncertainties ** 2)
        
        # Innovation (y = z - H*x)
        predicted_obs = H @ self.state.state
        innovation = observations - predicted_obs
        
        # Matrice de covariance de l'innovation
        S = H @ self.state.covariance @ H.T + R
        
        # Gain de Kalman
        K = self.state.covariance @ H.T @ np.linalg.inv(S)
        
        # Mise à jour de l'état
        self.state.state = self.state.state + K @ innovation
        
        # Assure que l'état reste positif (épaisseur de neige >= 0)
        self.state.state = np.maximum(self.state.state, 0)
        
        # Mise à jour de la covariance
        n_state = len(self.state.state)
        self.state.covariance = (
            (np.eye(n_state) - K @ H) @ self.state.covariance
        )
        
        self.state.state_std = np.sqrt(np.diag(self.state.covariance))
        
        mean_innovation = np.mean(np.abs(innovation))
        logger.debug(
            f"Mise à jour EKF - Observations: {len(observations)}, "
            f"Innovation moyenne: {mean_innovation:.2f} mm"
        )
        
        return mean_innovation
    
    def run_filter(
        self,
        forcing_timeseries: list,
        observations_timeseries: list,
        observation_times: list,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exécute le filtre complet.
        
        Args:
            forcing_timeseries: Liste des données de forçage pour chaque pas
            observations_timeseries: Liste des observations
            observation_times: Liste des indices de temps avec observations
            
        Returns:
            états analysés, écarts-types, innovations
        """
        n_time = len(forcing_timeseries)
        n_state = len(self.state.state)
        
        analyzed_states = np.zeros((n_time, n_state))
        state_stds = np.zeros((n_time, n_state))
        innovations = []
        
        for t in range(n_time):
            # Prédiction
            self.predict(forcing_timeseries[t])
            
            analyzed_states[t] = self.state.state.copy()
            state_stds[t] = self.state.state_std.copy()
            
            # Mise à jour si observations disponibles
            if t in observation_times:
                obs_idx = observation_times.index(t)
                obs, obs_indices, obs_uncertainties = observations_timeseries[obs_idx]
                
                innovation = self.update(
                    obs, obs_indices, obs_uncertainties
                )
                innovations.append(innovation)
                
                analyzed_states[t] = self.state.state.copy()
                state_stds[t] = self.state.state_std.copy()
        
        return analyzed_states, state_stds, np.array(innovations)
    
    def get_posterior_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """Retourne l'état analysé et son incertitude.
        
        Returns:
            État, incertitude (écart-type)
        """
        return self.state.state.copy(), self.state.state_std.copy()
