"""Chargement et prétraitement des données."""

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from typing import Dict, Tuple, Optional
from loguru import logger


class DataLoader:
    """Chargeur de données pour le modèle de neige."""
    
    def __init__(self):
        """Initialise le chargeur."""
        pass
    
    @staticmethod
    def load_weather_data(file_path: str) -> pd.DataFrame:
        """Charge les données météorologiques.
        
        Args:
            file_path: Chemin du fichier (CSV, NetCDF)
            
        Returns:
            DataFrame avec colonnes: temperature, precipitation, radiation, wind_speed
        """
        file_path = Path(file_path)
        
        if file_path.suffix == '.csv':
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
        elif file_path.suffix == '.nc':
            ds = xr.open_dataset(file_path)
            df = ds.to_dataframe()
        else:
            raise ValueError(f"Format non supporté: {file_path.suffix}")
        
        logger.info(f"Données météorologiques chargées: {df.shape}")
        return df
    
    @staticmethod
    def load_observations(
        file_path: str,
        data_type: str = 'auto',
    ) -> Dict:
        """Charge les observations (radar, LiDAR, UAV, stations).
        
        Args:
            file_path: Chemin du fichier
            data_type: Type de données ('radar', 'lidar', 'uav', 'station', 'auto')
            
        Returns:
            Dictionnaire avec observations et métadonnées
        """
        file_path = Path(file_path)
        
        if data_type == 'auto':
            if 'radar' in file_path.name:
                data_type = 'radar'
            elif 'lidar' in file_path.name:
                data_type = 'lidar'
            elif 'uav' in file_path.name:
                data_type = 'uav'
            elif 'station' in file_path.name:
                data_type = 'station'
        
        if file_path.suffix == '.nc':
            ds = xr.open_dataset(file_path)
            obs_data = {
                'values': ds['snow_depth'].values,
                'coordinates': np.array([ds['x'].values, ds['y'].values]).T,
                'time': ds['time'].values,
                'type': data_type,
            }
        elif file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
            obs_data = {
                'values': df['snow_depth'].values,
                'coordinates': df[['x', 'y']].values,
                'time': pd.to_datetime(df['time']).values,
                'type': data_type,
            }
        else:
            raise ValueError(f"Format non supporté: {file_path.suffix}")
        
        logger.info(
            f"Observations chargées ({data_type}): "
            f"{len(obs_data['values'])} points"
        )
        return obs_data
    
    @staticmethod
    def load_topography(file_path: str) -> Dict:
        """Charge les données topographiques.
        
        Args:
            file_path: Chemin du MNT (GeoTIFF, NetCDF)
            
        Returns:
            Dictionnaire avec élévation, aspect, pente
        """
        file_path = Path(file_path)
        
        if file_path.suffix in ['.tif', '.tiff']:
            try:
                import rasterio
                with rasterio.open(file_path) as src:
                    elevation = src.read(1)
                    transform = src.transform
            except ImportError:
                raise ImportError(
                    "rasterio est requis pour lire les fichiers GeoTIFF"
                )
        elif file_path.suffix == '.nc':
            ds = xr.open_dataset(file_path)
            elevation = ds['elevation'].values
        else:
            raise ValueError(f"Format non supporté: {file_path.suffix}")
        
        # Calcule l'aspect et la pente
        aspect, slope = DataLoader._compute_topographic_derivatives(elevation)
        
        topo_data = {
            'elevation': elevation,
            'aspect': aspect,
            'slope': slope,
        }
        
        logger.info(
            f"Topographie chargée: {elevation.shape}, "
            f"Élévation: {elevation.min():.0f}-{elevation.max():.0f} m"
        )
        return topo_data
    
    @staticmethod
    def _compute_topographic_derivatives(
        elevation: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Calcule l'aspect et la pente.
        
        Args:
            elevation: MNT (shape: (ny, nx))
            
        Returns:
            aspect, slope (shape: (ny, nx))
        """
        # Gradients
        gy, gx = np.gradient(elevation)
        
        # Pente en degrés
        slope = np.arctan(np.sqrt(gx**2 + gy**2)) * 180 / np.pi
        
        # Aspect en degrés (0-360, 0=Nord, 90=Est)
        aspect = np.arctan2(gx, -gy) * 180 / np.pi
        aspect = np.where(aspect < 0, aspect + 360, aspect)
        
        return aspect, slope
    
    @staticmethod
    def interpolate_gridded_data(
        data: np.ndarray,
        target_shape: Tuple[int, int],
        method: str = 'linear',
    ) -> np.ndarray:
        """Interpole des données sur une grille cible.
        
        Args:
            data: Données à interpoler (shape: (ny, nx))
            target_shape: Forme cible (ny_target, nx_target)
            method: Méthode d'interpolation ('linear', 'nearest', 'cubic')
            
        Returns:
            Données interpolées (shape: target_shape)
        """
        from scipy.interpolate import RegularGridInterpolator
        
        ny, nx = data.shape
        y_orig = np.arange(ny)
        x_orig = np.arange(nx)
        
        y_target = np.linspace(0, ny - 1, target_shape[0])
        x_target = np.linspace(0, nx - 1, target_shape[1])
        
        # Crée l'interpolateur
        interpolator = RegularGridInterpolator(
            (y_orig, x_orig),
            data,
            method=method,
            bounds_error=False,
            fill_value=np.nan,
        )
        
        # Applique l'interpolation
        yy, xx = np.meshgrid(y_target, x_target, indexing='ij')
        points = np.stack([yy, xx], axis=-1)
        interpolated = interpolator(points)
        
        return interpolated
    
    @staticmethod
    def flatten_gridded_data(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Aplatit des données grillées en vecteur.
        
        Args:
            data: Données grillées (shape: (ny, nx))
            
        Returns:
            Vecteur aplati, coordonnées (ny*nx,), (ny*nx, 2)
        """
        ny, nx = data.shape
        flat_data = data.flatten()
        
        yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing='ij')
        coordinates = np.stack([xx.flatten(), yy.flatten()], axis=1)
        
        return flat_data, coordinates
    
    @staticmethod
    def unflatten_vector(vector: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """Reformate un vecteur en grille.
        
        Args:
            vector: Vecteur (shape: (ny*nx,))
            shape: Forme cible (ny, nx)
            
        Returns:
            Grille reformatée (shape: shape)
        """
        return vector.reshape(shape)
