"""Opérateurs d'observation pour différents capteurs."""

import numpy as np
from abc import ABC, abstractmethod
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class ObservationMetadata:
    """Métadonnées d'une observation."""
    sensor_type: str  # 'radar', 'lidar', 'uav', 'station'
    timestamp: float
    location_x: float
    location_y: float
    elevation: Optional[float] = None
    uncertainty: float = 10.0  # mm
    quality_flag: int = 1  # 1 = bon, 0 = mauvais


class ObservationOperator(ABC):
    """Classe abstraite pour les opérateurs d'observation."""
    
    @abstractmethod
    def observe(
        self,
        model_state: np.ndarray,
        coordinates: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transforme l'état du modèle en observations.
        
        Args:
            model_state: Épaisseur de neige du modèle (shape: (n_grid_points,))
            coordinates: Coordonnées des points de grille (shape: (n_grid_points, 2))
            
        Returns:
            observations: Valeurs observées (shape: (n_obs,))
            uncertainties: Incertitudes (shape: (n_obs,))
        """
        pass


class RadarObservationOperator(ObservationOperator):
    """Opérateur d'observation pour données radar."""
    
    def __init__(
        self,
        max_range: float = 100000.0,  # m
        beam_width: float = 1.0,  # degrés
        min_snr: float = 5.0,  # dB
    ):
        """Initialise l'opérateur radar.
        
        Args:
            max_range: Portée maximale du radar
            beam_width: Largeur du faisceau radar
            min_snr: Rapport signal/bruit minimum acceptable
        """
        self.max_range = max_range
        self.beam_width = beam_width
        self.min_snr = min_snr
    
    def observe(
        self,
        model_state: np.ndarray,
        coordinates: np.ndarray,
        radar_position: np.ndarray = None,
        radar_elevation: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simule des observations radar.
        
        Args:
            model_state: État du modèle
            coordinates: Coordonnées des points (shape: (n_points, 2))
            radar_position: Position du radar [x, y]
            radar_elevation: Élévation du radar
            
        Returns:
            observations, uncertainties
        """
        if radar_position is None:
            radar_position = np.mean(coordinates, axis=0)
        
        # Calcul des distances
        distances = np.linalg.norm(
            coordinates - radar_position[np.newaxis, :],
            axis=1
        )
        
        # Masque de visibilité
        visible_mask = distances <= self.max_range
        
        # Observations (avec dégradation avec la distance)
        observations = model_state.copy()
        observations[~visible_mask] = np.nan
        
        # Dégradation du signal avec la distance
        attenuation = 1 - (distances / self.max_range) ** 2
        attenuation = np.maximum(attenuation, 0)
        observations = observations * (0.5 + 0.5 * attenuation)
        
        # Incertitudes (augmentent avec la distance)
        base_uncertainty = 10.0  # mm
        uncertainties = base_uncertainty * (1 + distances / (self.max_range / 5))
        uncertainties[~visible_mask] = np.inf
        
        return observations, uncertainties


class LidarObservationOperator(ObservationOperator):
    """Opérateur d'observation pour données LiDAR."""
    
    def __init__(
        self,
        max_range: float = 500.0,  # m
        footprint_size: float = 0.3,  # m
        point_density: float = 4.0,  # points/m²
    ):
        """Initialise l'opérateur LiDAR.
        
        Args:
            max_range: Portée maximale du LiDAR
            footprint_size: Taille de l'empreinte LiDAR
            point_density: Densité de points
        """
        self.max_range = max_range
        self.footprint_size = footprint_size
        self.point_density = point_density
    
    def observe(
        self,
        model_state: np.ndarray,
        coordinates: np.ndarray,
        lidar_position: np.ndarray = None,
        lidar_elevation: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simule des observations LiDAR.
        
        Args:
            model_state: État du modèle
            coordinates: Coordonnées des points (shape: (n_points, 2))
            lidar_position: Position du LiDAR [x, y]
            lidar_elevation: Élévation du LiDAR
            
        Returns:
            observations, uncertainties
        """
        if lidar_position is None:
            lidar_position = np.mean(coordinates, axis=0)
        
        # Calcul des distances
        distances = np.linalg.norm(
            coordinates - lidar_position[np.newaxis, :],
            axis=1
        )
        
        # Masque de visibilité
        visible_mask = distances <= self.max_range
        
        # Observations LiDAR (très précises)
        observations = model_state.copy()
        observations[~visible_mask] = np.nan
        
        # Ajout de bruit minimal (LiDAR est précis)
        noise = np.random.normal(0, 1.0, model_state.shape)  # 1mm std
        observations = observations + noise
        observations[~visible_mask] = np.nan
        
        # Incertitudes faibles mais augmentent avec la distance
        base_uncertainty = 2.0  # mm
        uncertainties = base_uncertainty * (1 + distances / self.max_range)
        uncertainties[~visible_mask] = np.inf
        
        return observations, uncertainties


class UAVObservationOperator(ObservationOperator):
    """Opérateur d'observation pour données UAV."""
    
    def __init__(
        self,
        flight_altitude: float = 100.0,  # m
        camera_footprint: Tuple[float, float] = (100.0, 100.0),  # m
        swath_width: float = 50.0,  # m
    ):
        """Initialise l'opérateur UAV.
        
        Args:
            flight_altitude: Altitude de vol de l'UAV
            camera_footprint: Empreinte de la caméra (width, height)
            swath_width: Largeur de bande de survol
        """
        self.flight_altitude = flight_altitude
        self.camera_footprint = camera_footprint
        self.swath_width = swath_width
    
    def observe(
        self,
        model_state: np.ndarray,
        coordinates: np.ndarray,
        flight_path: np.ndarray = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simule des observations UAV.
        
        Args:
            model_state: État du modèle
            coordinates: Coordonnées des points (shape: (n_points, 2))
            flight_path: Chemin de vol du drone (shape: (n_waypoints, 2))
            
        Returns:
            observations, uncertainties
        """
        if flight_path is None:
            # Crée un chemin de vol simple
            min_x, max_x = coordinates[:, 0].min(), coordinates[:, 0].max()
            min_y, max_y = coordinates[:, 1].min(), coordinates[:, 1].max()
            flight_path = np.array([
                [min_x, min_y],
                [min_x, max_y],
                [max_x, max_y],
                [max_x, min_y],
            ])
        
        # Détermine les points observés (le long du chemin de vol)
        observations = np.full_like(model_state, np.nan)
        uncertainties = np.full_like(model_state, np.inf)
        
        for i, (x, y) in enumerate(coordinates):
            # Distance à la trajectoire de vol la plus proche
            distances_to_path = np.array([
                np.abs((flight_path[j+1, 1] - flight_path[j, 1]) * x - 
                       (flight_path[j+1, 0] - flight_path[j, 0]) * y + 
                       flight_path[j+1, 0] * flight_path[j, 1] - 
                       flight_path[j+1, 1] * flight_path[j, 0]) / 
                (np.linalg.norm(flight_path[j+1] - flight_path[j]) + 1e-10)
                for j in range(len(flight_path) - 1)
            ])
            min_distance_to_path = np.min(distances_to_path)
            
            # Si le point est dans la bande de survol
            if min_distance_to_path <= self.swath_width / 2:
                observations[i] = model_state[i]
                # Incertitude fonction de l'angle de vue
                view_angle_factor = 1 + (min_distance_to_path / (self.swath_width / 2)) ** 2
                uncertainties[i] = 3.0 * view_angle_factor  # 3mm de base
        
        return observations, uncertainties


class WeatherStationObservationOperator(ObservationOperator):
    """Opérateur d'observation pour stations météorologiques."""
    
    def __init__(self, measurement_error: float = 5.0):
        """Initialise l'opérateur de station météo.
        
        Args:
            measurement_error: Erreur de mesure en mm
        """
        self.measurement_error = measurement_error
    
    def observe(
        self,
        model_state: np.ndarray,
        coordinates: np.ndarray,
        station_locations: np.ndarray = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simule des observations de stations météorologiques.
        
        Args:
            model_state: État du modèle
            coordinates: Coordonnées des points (shape: (n_points, 2))
            station_locations: Localisation des stations (shape: (n_stations, 2))
            
        Returns:
            observations, uncertainties
        """
        if station_locations is None:
            # Crée des stations régulièrement espacées
            min_x, max_x = coordinates[:, 0].min(), coordinates[:, 0].max()
            min_y, max_y = coordinates[:, 1].min(), coordinates[:, 1].max()
            station_locations = np.array([
                [min_x + 0.25 * (max_x - min_x), min_y + 0.25 * (max_y - min_y)],
                [min_x + 0.75 * (max_x - min_x), min_y + 0.25 * (max_y - min_y)],
                [min_x + 0.25 * (max_x - min_x), min_y + 0.75 * (max_y - min_y)],
                [min_x + 0.75 * (max_x - min_x), min_y + 0.75 * (max_y - min_y)],
            ])
        
        observations = np.full_like(model_state, np.nan)
        uncertainties = np.full_like(model_state, np.inf)
        
        for station in station_locations:
            # Trouve le point de grille le plus proche
            distances = np.linalg.norm(coordinates - station[np.newaxis, :], axis=1)
            nearest_idx = np.argmin(distances)
            
            observations[nearest_idx] = model_state[nearest_idx]
            uncertainties[nearest_idx] = self.measurement_error
        
        return observations, uncertainties


class HybridObservationOperator(ObservationOperator):
    """Combine plusieurs opérateurs d'observation."""
    
    def __init__(self):
        """Initialise l'opérateur hybride."""
        self.operators = {}
    
    def add_operator(self, name: str, operator: ObservationOperator):
        """Ajoute un opérateur.
        
        Args:
            name: Nom de l'opérateur
            operator: Instance de l'opérateur
        """
        self.operators[name] = operator
    
    def observe(
        self,
        model_state: np.ndarray,
        coordinates: np.ndarray,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Combine les observations de tous les opérateurs.
        
        Args:
            model_state: État du modèle
            coordinates: Coordonnées des points
            **kwargs: Arguments spécifiques aux opérateurs
            
        Returns:
            observations, uncertainties (combinées)
        """
        all_observations = []
        all_uncertainties = []
        
        for name, operator in self.operators.items():
            obs, unc = operator.observe(model_state, coordinates, **kwargs)
            all_observations.append(obs)
            all_uncertainties.append(unc)
        
        # Combine les observations (moyenne pondérée par les incertitudes)
        all_observations = np.array(all_observations)
        all_uncertainties = np.array(all_uncertainties)
        
        # Masque des valeurs valides
        valid_mask = ~np.isnan(all_observations)
        
        combined_observations = np.full_like(model_state, np.nan)
        combined_uncertainties = np.full_like(model_state, np.inf)
        
        for i in range(len(model_state)):
            valid_obs = all_observations[valid_mask[:, i], i]
            valid_unc = all_uncertainties[valid_mask[:, i], i]
            
            if len(valid_obs) > 0:
                # Moyenne pondérée
                weights = 1 / (valid_unc ** 2 + 1e-10)
                combined_observations[i] = np.sum(
                    valid_obs * weights
                ) / np.sum(weights)
                # Incertitude combinée
                combined_uncertainties[i] = np.sqrt(
                    1 / np.sum(weights)
                )
        
        return combined_observations, combined_uncertainties
