"""
Metrics for HR-HRV Coupling Analysis

Provides weighted R² calculation and sigma (uncertainty) functions
for nonlinear curve fitting with density-based weighting.
"""

import numpy as np
from scipy.stats import gaussian_kde
from typing import Tuple, Optional


def weighted_r2(y_true: np.ndarray, y_pred: np.ndarray, sigma: np.ndarray,
                n: int, k: int) -> Tuple[float, float]:
    """
    Calculate weighted R² and adjusted R² for curve fitting.
    
    The weighted R² accounts for heteroscedastic data by weighting
    residuals inversely by their uncertainty (sigma).
    
    Args:
        y_true: Observed values
        y_pred: Predicted values from model
        sigma: Point-by-point standard deviations (weights = 1/sigma²)
        n: Number of data points
        k: Number of model parameters
    
    Returns:
        Tuple of (weighted R², adjusted R²)
    """
    weights = 1.0 / (sigma ** 2)
    weights = weights / np.sum(weights)  # Normalize
    
    y_mean = np.average(y_true, weights=weights)
    
    ss_tot = np.sum(weights * (y_true - y_mean) ** 2)
    ss_res = np.sum(weights * (y_true - y_pred) ** 2)
    
    if ss_tot == 0:
        return 0.0, 0.0
    
    r2 = 1.0 - (ss_res / ss_tot)
    
    # Adjusted R² with degrees of freedom correction
    if n - k - 1 > 0:
        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)
    else:
        adj_r2 = r2
    
    return float(r2), float(adj_r2)


def sigma_hybrid_for_hyperbola(x_hr: np.ndarray, y_rmssd: np.ndarray, 
                                alpha: float = 0.35, power: float = 1.0, 
                                bins_hr: int = 30, bins_y: int = 30, 
                                eps: float = 1e-8) -> np.ndarray:
    """
    Calculate sigma for hyperbolic model using 2D histogram-based density weighting.
    
    This implements the methodology from the manuscript, which uses a hybrid
    approach combining local data density with RMSSD magnitude emphasis.
    
    Args:
        x_hr: Heart rate values (BPM)
        y_rmssd: RMSSD values (ms)
        alpha: Weight for magnitude emphasis (0-1). Higher = more weight on RMSSD values
        power: Power for emphasis curve. Higher = more weight on extreme RMSSD values
        bins_hr: Number of bins for HR histogram
        bins_y: Number of bins for RMSSD histogram
        eps: Small constant to prevent division by zero
    
    Returns:
        Array of sigma values for each point
    """
    if len(x_hr) < 5:
        return np.ones(len(x_hr))
    
    try:
        # Create 2D histogram for density estimation
        H, xedges, yedges = np.histogram2d(x_hr, y_rmssd, bins=[bins_hr, bins_y])
        
        # Assign each point to a histogram bin
        xi = np.clip(np.digitize(x_hr, xedges) - 1, 0, len(xedges) - 2)
        yi = np.clip(np.digitize(y_rmssd, yedges) - 1, 0, len(yedges) - 2)
        
        # Get density for each point
        dens = H[xi, yi].astype(float)
        dens = (dens - dens.min()) / (dens.max() - dens.min() + eps)
        
        # Clip RMSSD values to 1st-99th percentile for robust normalization
        y_clip = np.clip(y_rmssd, np.percentile(y_rmssd, 1), np.percentile(y_rmssd, 99))
        y_norm = (y_clip - y_clip.min()) / (y_clip.max() - y_clip.min() + eps)
        
        # Apply power emphasis to RMSSD magnitude
        emph = np.power(y_norm, power)
        
        # Combine density and emphasis: higher weight = lower sigma
        w = (1 - alpha) * dens + alpha * emph
        w = np.clip(w, 1e-6, None)
        
        # Convert weight to sigma (inverse relationship)
        return 1.0 / np.sqrt(w)
        
    except Exception:
        return np.ones(len(x_hr))


def sigma_hybrid_for_rmssd(x_hr: np.ndarray, y_rmssd: np.ndarray,
                           alpha: float = 0.35, power: float = 1.0,
                           bins_hr: int = 30, bins_y: int = 30,
                           eps: float = 1e-8) -> np.ndarray:
    """
    Calculate sigma for M-curve models (raw RMSSD) using 2D histogram-based weighting.
    
    This implements the methodology from Búzás et al. (2022) for exponential
    and biexponential model fitting.
    
    Args:
        x_hr: Heart rate values (BPM)
        y_rmssd: RMSSD values (ms)
        alpha: Weight for magnitude emphasis (0-1)
        power: Power for emphasis curve
        bins_hr: Number of bins for HR histogram
        bins_y: Number of bins for RMSSD histogram
        eps: Small constant to prevent division by zero
    
    Returns:
        Array of sigma values for each point
    """
    if len(x_hr) < 5:
        return np.ones(len(x_hr))
    
    try:
        # Create 2D histogram for density estimation
        H, xedges, yedges = np.histogram2d(x_hr, y_rmssd, bins=[bins_hr, bins_y])
        
        # Assign each point to a histogram bin
        xi = np.clip(np.digitize(x_hr, xedges) - 1, 0, len(xedges) - 2)
        yi = np.clip(np.digitize(y_rmssd, yedges) - 1, 0, len(yedges) - 2)
        
        # Get density for each point
        dens = H[xi, yi].astype(float)
        dens = (dens - dens.min()) / (dens.max() - dens.min() + eps)
        
        # Clip RMSSD values to 1st-99th percentile for robust normalization
        y_clip = np.clip(y_rmssd, np.percentile(y_rmssd, 1), np.percentile(y_rmssd, 99))
        y_norm = (y_clip - y_clip.min()) / (y_clip.max() - y_clip.min() + eps)
        
        # Apply power emphasis to RMSSD magnitude
        emph = np.power(y_norm, power)
        
        # Combine density and emphasis: higher weight = lower sigma
        w = (1 - alpha) * dens + alpha * emph
        w = np.clip(w, 1e-6, None)
        
        # Convert weight to sigma (inverse relationship)
        return 1.0 / np.sqrt(w)
        
    except Exception:
        return np.ones(len(x_hr))


# Legacy aliases for backward compatibility
def sigma_hybrid_hr(hr: np.ndarray, rmssd: np.ndarray = None, 
                    min_sigma: float = 0.5, kde_weight: float = 0.5) -> np.ndarray:
    """Legacy wrapper for sigma_hybrid_for_hyperbola."""
    if rmssd is None:
        # Fallback to simple uniform sigma if no RMSSD provided
        return np.ones(len(hr)) * min_sigma
    return sigma_hybrid_for_hyperbola(hr, rmssd)


def sigma_hybrid_rmssd(rmssd: np.ndarray, hr: np.ndarray,
                       min_sigma: float = 0.5) -> np.ndarray:
    """Legacy wrapper for sigma_hybrid_for_rmssd."""
    return sigma_hybrid_for_rmssd(hr, rmssd)


def compute_model_aic_bic(n: int, k: int, ss_res: float) -> Tuple[float, float]:
    """
    Compute AIC and BIC for model selection.
    
    Args:
        n: Number of observations
        k: Number of parameters
        ss_res: Residual sum of squares
    
    Returns:
        Tuple of (AIC, BIC)
    """
    if ss_res <= 0 or n <= k:
        return np.inf, np.inf
    
    log_likelihood = -n / 2 * (np.log(2 * np.pi) + np.log(ss_res / n) + 1)
    
    aic = 2 * k - 2 * log_likelihood
    bic = k * np.log(n) - 2 * log_likelihood
    
    return float(aic), float(bic)
