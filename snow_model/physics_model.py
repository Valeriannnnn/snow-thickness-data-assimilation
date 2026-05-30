"""Modèle physique pour l'épaisseur de neige."""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class SnowModelParameters:
    """Paramètres du modèle de neige."""
    
    # Coefficients de précipitation
    precip_coefficient: float = 0.9  # Fraction des précipitations qui devient de la neige
    rain_snow_threshold: float = 2.0  # Température seuil (°C)
    
    # Coefficients de fonte
    melt_rate_base: float = 0.05  # mm/jour/°C au-dessus du seuil de fonte
    melt_rate_elevation: float = 0.002  # Correction par 100m d'élévation
    melt_temp_threshold: float = 0.0  # Température seuil de fonte (°C)
    
    # Densité de la neige
    fresh_snow_density: float = 100.0  # kg/m³
    max_snow_density: float = 350.0  # kg/m³
    compaction_rate: float = 0.05  # par jour
    
    # Facteurs topographiques
    elevation_gradient: float = 0.1  # mm/100m d'élévation
    aspect_factor: float = 0.15  # Effet de l'aspect (0-1)
    slope_factor: float = 0.1  # Effet de la pente (0-1)


class SnowPhysicsModel:
    """Modèle physique déterministe pour l'épaisseur de neige."""
    
    def __init__(self, params: Optional[SnowModelParameters] = None):
        """Initialise le modèle.
        
        Args:
            params: Paramètres du modèle. Utilise les valeurs par défaut si None.
        """
        self.params = params or SnowModelParameters()
    
    def accumulation(self, precipitation: np.ndarray, temperature: np.ndarray) -> np.ndarray:
        """Calcule l'accumulation de neige.
        
        Args:
            precipitation: Précipitations en mm (shape: (n_points,) ou (n_points, n_time))
            temperature: Température en °C (même shape que precipitation)
            
        Returns:
            Épaisseur de neige accumulée en mm (même shape)
        """
        # Déterminer si la précipitation est sous forme de neige
        is_snow = temperature <= self.params.rain_snow_threshold
        
        # Calcul de l'accumulation
        accumulation = np.zeros_like(precipitation, dtype=float)
        accumulation[is_snow] = (
            precipitation[is_snow] * self.params.precip_coefficient
        )
        
        return accumulation
    
    def melting(
        self,
        temperature: np.ndarray,
        snow_depth: np.ndarray,
        elevation: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Calcule la fonte de neige.
        
        Args:
            temperature: Température en °C
            snow_depth: Épaisseur de neige actuelle en mm
            elevation: Élévation en m (optionnel, pour correction d'altitude)
            
        Returns:
            Fonte de neige en mm (limitée à l'épaisseur disponible)
        """
        # Calcul du taux de fonte de base
        temp_excess = np.maximum(
            temperature - self.params.melt_temp_threshold, 0
        )
        melt_rate = self.params.melt_rate_base * temp_excess
        
        # Correction pour l'élévation
        if elevation is not None:
            elevation_correction = (
                self.params.melt_rate_elevation * elevation / 100.0
            )
            melt_rate = melt_rate * (1 - elevation_correction)
        
        # Fonte limitée par l'épaisseur disponible
        melt = np.minimum(melt_rate, snow_depth)
        
        return melt
    
    def compaction(self, snow_depth: np.ndarray) -> np.ndarray:
        """Calcule la compaction de la neige.
        
        Args:
            snow_depth: Épaisseur de neige en mm
            
        Returns:
            Réduction d'épaisseur due à la compaction en mm
        """
        compaction = snow_depth * self.params.compaction_rate
        return compaction
    
    def topographic_adjustment(
        self,
        base_depth: np.ndarray,
        elevation: np.ndarray,
        aspect: Optional[np.ndarray] = None,
        slope: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Ajuste l'épaisseur de neige selon la topographie.
        
        Args:
            base_depth: Épaisseur de base en mm
            elevation: Élévation en m
            aspect: Aspect (direction) en degrés (0-360), optionnel
            slope: Pente en degrés (0-90), optionnel
            
        Returns:
            Épaisseur ajustée en mm
        """
        adjusted_depth = base_depth.copy()
        
        # Effet de l'élévation
        elevation_effect = elevation * self.params.elevation_gradient / 100.0
        adjusted_depth = adjusted_depth * (1 + elevation_effect)
        
        # Effet de l'aspect (exposition au soleil)
        if aspect is not None:
            # Les pentes exposées au nord ont plus de neige (hémisphère nord)
            aspect_effect = np.cos(np.radians(aspect)) * self.params.aspect_factor
            adjusted_depth = adjusted_depth * (1 + aspect_effect)
        
        # Effet de la pente (transport éolien)
        if slope is not None:
            # Les pentes fortes ont moins de neige
            slope_effect = np.minimum(slope / 45.0, 1.0) * self.params.slope_factor
            adjusted_depth = adjusted_depth * (1 - slope_effect)
        
        return np.maximum(adjusted_depth, 0)
    
    def step(
        self,
        state: np.ndarray,
        precipitation: np.ndarray,
        temperature: np.ndarray,
        elevation: Optional[np.ndarray] = None,
        aspect: Optional[np.ndarray] = None,
        slope: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Effectue un pas de temps du modèle.
        
        Args:
            state: Épaisseur de neige actuelle en mm (shape: (n_points,))
            precipitation: Précipitations en mm
            temperature: Température en °C
            elevation: Élévation en m (optionnel)
            aspect: Aspect en degrés (optionnel)
            slope: Pente en degrés (optionnel)
            
        Returns:
            Nouvelle épaisseur de neige en mm
        """
        # Accumulation
        accum = self.accumulation(precipitation, temperature)
        
        # Fonte
        melt = self.melting(temperature, state, elevation)
        
        # Compaction
        compact = self.compaction(state + accum)
        
        # Mise à jour de l'état
        new_state = state + accum - melt - compact
        new_state = np.maximum(new_state, 0)
        
        # Ajustement topographique
        if elevation is not None:
            new_state = self.topographic_adjustment(
                new_state, elevation, aspect, slope
            )
        
        return new_state
    
    def run_simulation(
        self,
        initial_state: np.ndarray,
        precipitation_timeseries: np.ndarray,
        temperature_timeseries: np.ndarray,
        elevation: Optional[np.ndarray] = None,
        aspect: Optional[np.ndarray] = None,
        slope: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exécute une simulation complète.
        
        Args:
            initial_state: Épaisseur initiale en mm (shape: (n_points,))
            precipitation_timeseries: Précipitations (shape: (n_time, n_points))
            temperature_timeseries: Températures (shape: (n_time, n_points))
            elevation: Élévation (optionnel)
            aspect: Aspect (optionnel)
            slope: Pente (optionnel)
            
        Returns:
            Épaisseur de neige pour chaque pas de temps (shape: (n_time, n_points))
        """
        n_time = precipitation_timeseries.shape[0]
        n_points = initial_state.shape[0]
        
        trajectory = np.zeros((n_time, n_points))
        state = initial_state.copy()
        
        for t in range(n_time):
            state = self.step(
                state,
                precipitation_timeseries[t],
                temperature_timeseries[t],
                elevation,
                aspect,
                slope,
            )
            trajectory[t] = state
        
        return trajectory
