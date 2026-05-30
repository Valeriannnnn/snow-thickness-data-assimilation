"""Utilitaires pour le modèle de neige."""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
from pathlib import Path


def compute_statistics(
    predicted: np.ndarray,
    observed: np.ndarray,
) -> dict:
    """Calcule les statistiques de performance.
    
    Args:
        predicted: Valeurs prédites
        observed: Valeurs observées
        
    Returns:
        Dictionnaire avec RMSE, MAE, R²
    """
    # Filtre les valeurs invalides
    valid_mask = ~(np.isnan(predicted) | np.isnan(observed))
    predicted = predicted[valid_mask]
    observed = observed[valid_mask]
    
    if len(predicted) == 0:
        return {
            'RMSE': np.nan,
            'MAE': np.nan,
            'R2': np.nan,
            'bias': np.nan,
        }
    
    # Erreur quadratique moyenne
    rmse = np.sqrt(np.mean((predicted - observed) ** 2))
    
    # Erreur absolue moyenne
    mae = np.mean(np.abs(predicted - observed))
    
    # Biais
    bias = np.mean(predicted - observed)
    
    # Coefficient de détermination R²
    ss_res = np.sum((observed - predicted) ** 2)
    ss_tot = np.sum((observed - np.mean(observed)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan
    
    return {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'bias': bias,
        'n_samples': len(predicted),
    }


def plot_1d_analysis(
    time: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    uncertainty: Optional[np.ndarray] = None,
    observations: Optional[np.ndarray] = None,
    obs_times: Optional[np.ndarray] = None,
    title: str = "Analyse d'Épaisseur de Neige",
    output_path: Optional[str] = None,
) -> None:
    """Trace une analyse 1D.
    
    Args:
        time: Vecteur de temps
        truth: Valeurs de vérité (vraies)
        prediction: Valeurs prédites
        uncertainty: Incertitudes (bandes d'erreur)
        observations: Points d'observation
        obs_times: Temps des observations
        title: Titre du graphique
        output_path: Chemin de sauvegarde
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Trace la vérité
    ax.plot(time, truth, 'k-', linewidth=2, label='Vérité')
    
    # Trace la prédiction
    ax.plot(time, prediction, 'b-', linewidth=1.5, label='Analyse')
    
    # Trace l'incertitude
    if uncertainty is not None:
        ax.fill_between(
            time,
            prediction - uncertainty,
            prediction + uncertainty,
            alpha=0.3,
            color='blue',
            label='Incertitude (±1σ)',
        )
    
    # Trace les observations
    if observations is not None and obs_times is not None:
        ax.scatter(
            obs_times, observations,
            color='red', s=100, marker='x', linewidths=2,
            label='Observations', zorder=5,
        )
    
    ax.set_xlabel('Temps')
    ax.set_ylabel('Épaisseur de neige (mm)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path is not None:
        plt.savefig(output_path, dpi=150)
        print(f"Figure sauvegardée: {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_spatial_analysis(
    coordinates: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    uncertainty: Optional[np.ndarray] = None,
    observations: Optional[np.ndarray] = None,
    obs_coords: Optional[np.ndarray] = None,
    title_prefix: str = "Analyse Spatiale",
    output_path: Optional[str] = None,
) -> None:
    """Trace une analyse spatiale.
    
    Args:
        coordinates: Coordonnées des points (shape: (n_points, 2))
        truth: Valeurs de vérité
        prediction: Valeurs prédites
        uncertainty: Incertitudes
        observations: Points d'observation
        obs_coords: Coordonnées des observations
        title_prefix: Préfixe du titre
        output_path: Chemin de sauvegarde
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    
    # Reshape les coordonnées en grille
    ny = int(np.sqrt(len(coordinates)))
    nx = len(coordinates) // ny
    
    if ny * nx == len(coordinates):
        shape = (ny, nx)
    else:
        shape = None
    
    # Vérité
    if shape is not None:
        truth_map = truth.reshape(shape)
        im0 = axes[0].imshow(truth_map, cmap='Blues')
        axes[0].set_title(f"{title_prefix}: Vérité")
        plt.colorbar(im0, ax=axes[0], label='mm')
    
    # Prédiction
    if shape is not None:
        pred_map = prediction.reshape(shape)
        im1 = axes[1].imshow(pred_map, cmap='Blues')
        axes[1].set_title(f"{title_prefix}: Analyse")
        plt.colorbar(im1, ax=axes[1], label='mm')
    
    # Erreur
    if shape is not None:
        error_map = prediction - truth
        error_map = error_map.reshape(shape)
        im2 = axes[2].imshow(error_map, cmap='RdBu_r', vmin=-20, vmax=20)
        axes[2].set_title(f"{title_prefix}: Erreur (Analyse - Vérité)")
        plt.colorbar(im2, ax=axes[2], label='mm')
    
    # Ajoute les observations
    if observations is not None and obs_coords is not None:
        for ax in axes:
            ax.scatter(
                obs_coords[:, 0], obs_coords[:, 1],
                color='red', s=50, marker='x',
                label='Observations',
            )
            ax.legend()
    
    plt.tight_layout()
    
    if output_path is not None:
        plt.savefig(output_path, dpi=150)
        print(f"Figure sauvegardée: {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_convergence(
    iterations: np.ndarray,
    rmse: np.ndarray,
    mae: np.ndarray,
    output_path: Optional[str] = None,
) -> None:
    """Trace la convergence de l'assimilation.
    
    Args:
        iterations: Numéros d'itérations
        rmse: RMSE à chaque itération
        mae: MAE à chaque itération
        output_path: Chemin de sauvegarde
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(iterations, rmse, 'o-', label='RMSE', linewidth=2)
    ax.plot(iterations, mae, 's-', label='MAE', linewidth=2)
    
    ax.set_xlabel('Itération')
    ax.set_ylabel('Erreur (mm)')
    ax.set_title('Convergence de l\'Assimilation')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_path is not None:
        plt.savefig(output_path, dpi=150)
        print(f"Figure sauvegardée: {output_path}")
    else:
        plt.show()
    
    plt.close()
