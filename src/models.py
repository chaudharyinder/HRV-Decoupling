"""
HR-HRV Coupling Models

Mathematical models for describing the relationship between heart rate (HR)
and heart rate variability (RMSSD), based on Búzás et al. (2022).

Models:
    - Hyperbolic: RMSSD = a / HR + b
    - Biexponential (M-curve): RMSSD = A·exp(-k1·HR) + B·exp(-k2·HR)
    - Single Exponential: RMSSD = A·exp(-k1·HR)
"""

import numpy as np
from scipy.optimize import curve_fit
from typing import Tuple, Optional, Dict, Any


def hyperbolic_func(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """
    Hyperbolic model: RMSSD = a / HR + b
    
    Args:
        x: Heart rate values (BPM)
        a: Scaling parameter (ms·BPM)
        b: Offset parameter (ms)
    
    Returns:
        Predicted RMSSD values (ms)
    """
    return a / x + b


def biexp_func(hr: np.ndarray, A: float, k1: float, B: float, k2: float) -> np.ndarray:
    """
    Biexponential M-curve model: RMSSD = A·exp(-k1·HR) + B·exp(-k2·HR)
    
    This model captures both fast and slow decay components of HR-HRV coupling,
    which may reflect parasympathetic and sympathetic influences respectively.
    
    Args:
        hr: Heart rate values (BPM)
        A: Amplitude of fast decay component
        k1: Decay rate of fast component (1/BPM)
        B: Amplitude of slow decay component
        k2: Decay rate of slow component (1/BPM)
    
    Returns:
        Predicted RMSSD values (ms)
    """
    return A * np.exp(-k1 * hr) + B * np.exp(-k2 * hr)


def exp_model(hr: np.ndarray, A: float, k1: float) -> np.ndarray:
    """
    Single exponential model: RMSSD = A·exp(-k1·HR)
    
    Args:
        hr: Heart rate values (BPM)
        A: Amplitude parameter
        k1: Decay rate (1/BPM)
    
    Returns:
        Predicted RMSSD values (ms)
    """
    return A * np.exp(-k1 * hr)


def fit_hyperbolic(hr: np.ndarray, rmssd: np.ndarray, sigma: Optional[np.ndarray] = None,
                   maxfev: int = 5000) -> Tuple[Optional[Dict[str, float]], Optional[np.ndarray]]:
    """
    Fit hyperbolic model to HR-RMSSD data.
    
    Args:
        hr: Heart rate values (BPM)
        rmssd: RMSSD values (ms)
        sigma: Point-by-point standard deviations for weighted fitting
        maxfev: Maximum number of function evaluations
    
    Returns:
        Tuple of (parameters dict, predicted values) or (None, None) if fitting fails
    """
    try:
        p0 = [1000.0, 20.0]  # Initial guess: a=1000, b=20
        bounds = ([0, -100], [np.inf, 200])
        
        popt, _ = curve_fit(
            hyperbolic_func, hr, rmssd,
            p0=p0, bounds=bounds, sigma=sigma,
            absolute_sigma=True, maxfev=maxfev
        )
        
        params = {'a': popt[0], 'b': popt[1]}
        y_pred = hyperbolic_func(hr, *popt)
        return params, y_pred
        
    except Exception:
        return None, None


def fit_biexponential(hr: np.ndarray, rmssd: np.ndarray, sigma: Optional[np.ndarray] = None,
                      maxfev: int = 1000000) -> Tuple[Optional[Dict[str, float]], Optional[np.ndarray]]:
    """
    Fit biexponential M-curve model to HR-RMSSD data.
    
    M-curve model from Búzás et al. (2022):
    RMSSD = A·exp(-k1·HR) + B·exp(-k2·HR)
    
    Args:
        hr: Heart rate values (BPM)
        rmssd: RMSSD values (ms) - raw, not log-transformed
        sigma: Point-by-point standard deviations for weighted fitting
        maxfev: Maximum number of function evaluations
    
    Returns:
        Tuple of (parameters dict, predicted values) or (None, None) if fitting fails
    """
    try:
        # Initial guesses matching manuscript methodology
        p0 = [100.0, 0.05, 20.0, 0.01]
        # Bounds from manuscript: k1 > k2 constraint built into bounds
        bounds = ([0, 0.02, 0, 0.0001], [2000, 0.5, 1000, 0.02])
        
        popt, _ = curve_fit(
            biexp_func, hr, rmssd,
            p0=p0, bounds=bounds, sigma=sigma,
            absolute_sigma=True, maxfev=maxfev, method='trf'
        )
        
        params = {'A': popt[0], 'k1': popt[1], 'B': popt[2], 'k2': popt[3]}
        y_pred = biexp_func(hr, *popt)
        return params, y_pred
        
    except Exception:
        return None, None


def fit_exponential(hr: np.ndarray, rmssd: np.ndarray, sigma: Optional[np.ndarray] = None,
                    maxfev: int = 10000) -> Tuple[Optional[Dict[str, float]], Optional[np.ndarray]]:
    """
    Fit single exponential model to HR-RMSSD data.
    
    Single exponential M-curve: RMSSD = A·exp(-k1·HR)
    
    Args:
        hr: Heart rate values (BPM)
        rmssd: RMSSD values (ms) - raw, not log-transformed
        sigma: Point-by-point standard deviations for weighted fitting
        maxfev: Maximum number of function evaluations
    
    Returns:
        Tuple of (parameters dict, predicted values) or (None, None) if fitting fails
    """
    try:
        # Initial guesses matching manuscript methodology
        p0 = [100.0, 0.05]
        bounds = ([0.0, 0.0], [np.inf, 1.0])
        
        popt, _ = curve_fit(
            exp_model, hr, rmssd,
            p0=p0, bounds=bounds, sigma=sigma,
            absolute_sigma=True, maxfev=maxfev
        )
        
        params = {'A': popt[0], 'k1': popt[1]}
        y_pred = exp_model(hr, *popt)
        return params, y_pred
        
    except Exception:
        return None, None


# Model registry for easy access
MODELS = {
    'hyperbolic': {
        'func': hyperbolic_func,
        'fit': fit_hyperbolic,
        'n_params': 2,
        'param_names': ['a', 'b']
    },
    'biexponential': {
        'func': biexp_func,
        'fit': fit_biexponential,
        'n_params': 4,
        'param_names': ['A', 'k1', 'B', 'k2']
    },
    'exponential': {
        'func': exp_model,
        'fit': fit_exponential,
        'n_params': 2,
        'param_names': ['A', 'k1']
    }
}
