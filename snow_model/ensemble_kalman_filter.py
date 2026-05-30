"""Filtre de Kalman d'Ensemble (EnKF) pour l'assimilation de données."""

import numpy as np
from typing import Tuple, Callable, Optional
from dataclasses import dataclass
from loguru import logger


@dataclass
class EnKFState:
    """État du Filtre de Kalman d'Ensemble."""
    
    ensemble: np.ndarray  # Ensemble d'états (shape: (n_members, n_points))
    iteration: int = 0


class EnsembleKalmanFilter:
    """Filtre de Kalman d'Ensemble pour l'assimilation de données de neige."""
    
    def __init__(
        self,
        model_func: Callable,
        n_members: int = 100,
        seed: Optional[int] = None,
    ):
        """Initialise le Filtre de Kalman d'Ensemble.
        
        Args:
            model_func: Fonction du modèle (state, forcing) -> new_state
            n_members: Nombre de membres d'ensemble
            seed: Graine pour la reproductibilité
        """
        self.model_func = model_func
        self.n_members = n_members
        self.seed = seed
        
        if seed is not None:
            np.random.seed(seed)
        
        self.ensemble = None
        self.history = []
        
        logger.info(f"EnKF initialisé avec {n_members} membres")
    
    def initialize_ensemble(
        self,
        initial_mean: np.ndarray,
        initial_std: np.ndarray,
    ) -> None:
        """Initialise l'ensemble.
        
        Args:
            initial_mean: Moyenne de l'état initial
            initial_std: Écart-type de l'état initial
        """
        n_points = len(initial_mean)
        self.ensemble = np.zeros((self.n_members, n_points))
        
        for i in range(self.n_members):
            self.ensemble[i] = (
                initial_mean + 
                np.random.randn(n_points) * initial_std
            )
            # Assure que l'état est positif
            self.ensemble[i] = np.maximum(self.ensemble[i], 0)
        
        logger.info(
            f"Ensemble initialisé - Moyenne: {self.ensemble.mean():.2f} mm, "
            f"Std: {self.ensemble.std():.2f} mm"
        )
    
    def predict(
        self,
        forcing_data: dict,
        perturbation_std: Optional[np.ndarray] = None,
        dt: float = 1.0,
    ) -> None:
        """Étape de prédiction (propagation du modèle).
        
        Args:
            forcing_data: Données de forçage
            perturbation_std: Écart-type des perturbations du forçage
            dt: Pas de temps
        """
        if self.ensemble is None:
            raise ValueError("L'ensemble doit être initialisé d'abord")
        
        # Propage chaque membre d'ensemble
        for i in range(self.n_members):
            # Applique des perturbations au forçage si spécifié
            forcing_perturbed = forcing_data.copy()
            if perturbation_std is not None:
                for key in forcing_perturbed:
                    if isinstance(forcing_perturbed[key], np.ndarray):
                        forcing_perturbed[key] = (
                            forcing_perturbed[key] + 
                            np.random.randn(*forcing_perturbed[key].shape) * 
                            perturbation_std.get(key, 0.0)
                        )
            
            # Propage le modèle
            self.ensemble[i] = self.model_func(
                self.ensemble[i], forcing_perturbed, dt
            )
            
            # Assure que l'état reste positif
            self.ensemble[i] = np.maximum(self.ensemble[i], 0)
        
        mean_state = self.ensemble.mean(axis=0)
        std_state = self.ensemble.std(axis=0)
        logger.debug(
            f"Prédiction EnKF - Moyenne: {mean_state.mean():.2f} mm, "
            f"Std: {std_state.mean():.2f} mm"
        )
    
    def update(
        self,
        observations: np.ndarray,
        observation_indices: np.ndarray,
        measurement_uncertainties: Optional[np.ndarray] = None,
        inflation_factor: float = 1.0,
    ) -> float:
        """Étape de mise à jour (assimilation des observations).
        
        Args:
            observations: Vecteur d'observations
            observation_indices: Indices des points observés
            measurement_uncertainties: Incertitudes de mesure
            inflation_factor: Facteur d'inflation de covariance
            
        Returns:
            innovation moyenne
        """
        if self.ensemble is None:
            raise ValueError("L'ensemble doit être initialisé d'abord")
        
        # Filtre les observations valides
        valid_mask = ~np.isnan(observations)
        observations = observations[valid_mask]
        observation_indices = observation_indices[valid_mask].astype(int)
        
        if measurement_uncertainties is not None:
            measurement_uncertainties = measurement_uncertainties[valid_mask]
        else:
            measurement_uncertainties = np.full_like(
                observations, 1.0
            )
        
        if len(observations) == 0:
            logger.warning("Aucune observation valide")
            return 0.0
        
        n_obs = len(observations)
        
        # Perturbe les observations
        perturbed_observations = np.zeros((self.n_members, n_obs))
        for i in range(self.n_members):
            perturbed_observations[i] = (
                observations + 
                np.random.randn(n_obs) * measurement_uncertainties
            )
        
        # Crée la matrice d'observation H
        H = np.zeros((n_obs, len(self.ensemble[0])))
        for i, idx in enumerate(observation_indices):
            H[i, idx] = 1.0
        
        # Calcule la covariance
        # Matrice d'anomalies de l'état
        state_mean = self.ensemble.mean(axis=0)
        state_anomalies = self.ensemble - state_mean[np.newaxis, :]
        
        # Matrice d'anomalies d'observation prédites
        predicted_obs = self.ensemble @ H.T
        predicted_obs_mean = predicted_obs.mean(axis=0)
        obs_anomalies = predicted_obs - predicted_obs_mean[np.newaxis, :]
        
        # Matrice de covariance mesure-mesure
        R = np.diag(measurement_uncertainties ** 2)
        
        # Pxy = (1/(N-1)) * X_a^T * (H*X_a^T)^T
        Pxy = (1 / (self.n_members - 1)) * state_anomalies.T @ obs_anomalies
        
        # Pyy = (1/(N-1)) * (H*X_a^T)^T * (H*X_a^T) + R
        Pyy = (
            (1 / (self.n_members - 1)) * obs_anomalies.T @ obs_anomalies + R
        )
        
        # Gain de Kalman
        K = Pxy @ np.linalg.inv(Pyy)
        
        # Innovation
        innovation_ensemble = perturbed_observations - predicted_obs
        innovation = innovation_ensemble.mean(axis=0)
        
        # Mise à jour de l'ensemble
        analysis_ensemble = self.ensemble + innovation_ensemble @ K.T
        
        # Assure que l'état reste positif
        analysis_ensemble = np.maximum(analysis_ensemble, 0)
        
        # Inflation de covariance
        analysis_mean = analysis_ensemble.mean(axis=0)
        analysis_ensemble = (
            inflation_factor * (analysis_ensemble - analysis_mean[np.newaxis, :]) + 
            analysis_mean[np.newaxis, :]
        )
        
        self.ensemble = analysis_ensemble
        
        mean_innovation = np.mean(np.abs(innovation))
        logger.debug(
            f"Mise à jour EnKF - Observations: {n_obs}, "
            f"Innovation moyenne: {mean_innovation:.2f} mm"
        )
        
        return mean_innovation
    
    def run_filter(
        self,
        forcing_timeseries: list,
        observations_timeseries: list,
        observation_times: list,
        inflation_factor: float = 1.05,
        perturbation_std: Optional[dict] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Exécute le filtre complet.
        
        Args:
            forcing_timeseries: Liste des données de forçage
            observations_timeseries: Liste des observations
            observation_times: Indices des pas avec observations
            inflation_factor: Facteur d'inflation de covariance
            perturbation_std: Écarts-types des perturbations
            
        Returns:
            états analysés moyens, écarts-types
        """
        n_time = len(forcing_timeseries)
        n_state = self.ensemble.shape[1]
        
        analyzed_means = np.zeros((n_time, n_state))
        analyzed_stds = np.zeros((n_time, n_state))
        
        for t in range(n_time):
            # Prédiction
            self.predict(
                forcing_timeseries[t],
                perturbation_std=perturbation_std
            )
            
            analyzed_means[t] = self.ensemble.mean(axis=0)
            analyzed_stds[t] = self.ensemble.std(axis=0)
            
            # Mise à jour si observations disponibles
            if t in observation_times:
                obs_idx = observation_times.index(t)
                obs, obs_indices, obs_uncertainties = observations_timeseries[obs_idx]
                
                self.update(
                    obs, obs_indices, obs_uncertainties,
                    inflation_factor=inflation_factor
                )
                
                analyzed_means[t] = self.ensemble.mean(axis=0)
                analyzed_stds[t] = self.ensemble.std(axis=0)
        
        return analyzed_means, analyzed_stds
    
    def get_ensemble(self) -> np.ndarray:
        """Retourne l'ensemble complet.
        
        Returns:
            Ensemble (shape: (n_members, n_points))
        """
        return self.ensemble.copy()
    
    def get_posterior_statistics(self) -> Tuple[np.ndarray, np.ndarray]:
        """Retourne la moyenne et l'écart-type de l'ensemble.
        
        Returns:
            Moyenne, écart-type
        """
        return self.ensemble.mean(axis=0), self.ensemble.std(axis=0)
