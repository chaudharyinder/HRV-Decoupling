"""
Main Analysis Pipeline for HR-HRV Meta-Regression

This module provides the core analysis functionality for fitting HR-HRV models
to subject data and computing meta-regression statistics.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.stats import mannwhitneyu, kruskal, shapiro, ttest_ind, chisquare
import warnings

from .models import (
    MODELS, fit_hyperbolic, fit_biexponential, fit_exponential,
    hyperbolic_func, biexp_func, exp_model
)
from .metrics import weighted_r2, sigma_hybrid_for_hyperbola, sigma_hybrid_for_rmssd


def fit_subject(df_subject: pd.DataFrame, hr_col: str = 'HR_PPG',
                rmssd_col: str = 'RMSSD_ECG_ms') -> Dict[str, Dict]:
    """
    Fit all three models to a single subject's data.
    
    Uses raw RMSSD values and weighted curve fitting as per manuscript methodology.
    
    Args:
        df_subject: DataFrame containing one subject's data
        hr_col: Column name for heart rate
        rmssd_col: Column name for RMSSD (raw, not log-transformed)
    
    Returns:
        Dictionary with model names as keys, containing params and metrics
    """
    hr = df_subject[hr_col].values
    rmssd = df_subject[rmssd_col].values
    
    # Filter valid data
    mask = ~(np.isnan(hr) | np.isnan(rmssd) | np.isinf(hr) | np.isinf(rmssd))
    hr = hr[mask]
    rmssd = rmssd[mask]
    
    n = len(hr)
    if n < 10:
        return {}
    
    results = {}
    
    # Compute 2D histogram-based sigma weights for each model type
    sigma_hyp = sigma_hybrid_for_hyperbola(hr, rmssd, alpha=0.35, power=1.0)
    sigma_exp = sigma_hybrid_for_rmssd(hr, rmssd, alpha=0.35, power=1.0)
    
    # Fit each model
    model_configs = [
        ('Hyperbola', fit_hyperbolic, sigma_hyp, 2),
        ('Biexponential', fit_biexponential, sigma_exp, 4),
        ('Exponential', fit_exponential, sigma_exp, 2)
    ]
    
    for model_name, fit_func, sigma, k in model_configs:
        params, y_pred = fit_func(hr, rmssd, sigma=sigma)
        
        if params is not None and y_pred is not None:
            r2, adj_r2 = weighted_r2(rmssd, y_pred, sigma, n, k)
            
            results[model_name] = {
                'params': params,
                'r2': r2,
                'adj_r2': adj_r2,
                'n_points': n,
                'n_params': k
            }
    
    return results


def run_analysis(df: pd.DataFrame, subject_col: str = 'Subject_ID',
                 hr_col: str = 'HR_PPG', rmssd_col: str = 'RMSSD_ECG_ms',
                 verbose: bool = True) -> pd.DataFrame:
    """
    Run the full analysis pipeline for all subjects.
    
    Args:
        df: Combined dataset with all subjects
        subject_col: Column containing subject identifiers
        hr_col: Column name for heart rate
        rmssd_col: Column name for log-RMSSD
        verbose: Print progress information
    
    Returns:
        DataFrame with subject-level results for each model
    """
    subjects = df[subject_col].unique()
    all_results = []
    
    for subject_id in subjects:
        if verbose:
            print(f"Processing {subject_id}...")
        
        df_subject = df[df[subject_col] == subject_id].copy()
        
        # Get subject demographics if available
        demographics = {}
        for col in ['Age', 'Gender', 'BMI', 'age', 'gender']:
            if col in df_subject.columns:
                val = df_subject[col].iloc[0]
                # Normalize column names to lowercase for output
                key = col.lower()
                demographics[key] = val
        
        # Fit models
        model_results = fit_subject(df_subject, hr_col, rmssd_col)
        
        if not model_results:
            if verbose:
                print(f"  Skipped (insufficient data)")
            continue
        
        # Extract summary statistics
        hr_vals = df_subject[hr_col].dropna()
        rmssd_raw = df_subject[rmssd_col].values if rmssd_col in df_subject.columns else np.exp(df_subject[rmssd_col].values)
        
        # Calculate proportion of rest activity
        # Rest is defined as: WESAD Baseline (Activity_ID=1) or PPG-DaLiA Sitting (Activity_ID=1)
        # Non-rest is all other non-transient activities
        prop_rest = np.nan
        if 'Activity_ID' in df_subject.columns:
            # Filter out transient (Activity_ID=0)
            df_non_transient = df_subject[df_subject['Activity_ID'] != 0]
            if len(df_non_transient) > 0:
                # Activity_ID=1 is rest (Baseline for WESAD, Sitting for PPG-DaLiA)
                n_rest = (df_non_transient['Activity_ID'] == 1).sum()
                prop_rest = n_rest / len(df_non_transient)
        
        subject_row = {
            'subject_id': subject_id,
            'n_windows': len(df_subject),
            'hr_mean': hr_vals.mean(),
            'hr_std': hr_vals.std(),
            'hr_min': hr_vals.min(),
            'hr_max': hr_vals.max(),
            'rmssd_max': np.nanmax(rmssd_raw),
            'prop_rest': prop_rest,
            **demographics
        }
        
        # Add model results
        for model_name, results in model_results.items():
            prefix = model_name.lower()
            subject_row[f'{prefix}_adj_r2'] = results['adj_r2']
            subject_row[f'{prefix}_r2'] = results['r2']
            subject_row[f'{prefix}_n_points'] = results['n_points']
            
            for param_name, param_val in results['params'].items():
                subject_row[f'{prefix}_{param_name}'] = param_val
        
        all_results.append(subject_row)
        
        if verbose:
            hyperbola_r2 = model_results.get('Hyperbola', {}).get('adj_r2', 'N/A')
            print(f"  Hyperbola Adj.R² = {hyperbola_r2:.3f}" if isinstance(hyperbola_r2, float) else f"  {hyperbola_r2}")
    
    results_df = pd.DataFrame(all_results)
    
    if verbose:
        print(f"\nCompleted: {len(results_df)} subjects analyzed")
    
    return results_df


def compute_descriptive_stats(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute descriptive statistics (Table I style) from results.
    
    Args:
        results_df: DataFrame from run_analysis
    
    Returns:
        DataFrame with descriptive statistics
    """
    stats = []

    if 'gender' not in results_df.columns:
        print("Warning: 'gender' column not found")
        return pd.DataFrame()

    male_df = results_df[results_df['gender'] == 'Male']
    female_df = results_df[results_df['gender'] == 'Female']

    def format_mean_sd(series: pd.Series) -> str:
        return f"{series.mean():.2f} ± {series.std():.2f}"

    def cohen_d(a: pd.Series, b: pd.Series) -> Optional[float]:
        if len(a) < 2 or len(b) < 2:
            return None
        var_a = a.var(ddof=1)
        var_b = b.var(ddof=1)
        pooled = ((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2)
        if pooled == 0:
            return None
        return (a.mean() - b.mean()) / np.sqrt(pooled)

    # Gender row (counts)
    total_n = len(results_df)
    male_n = len(male_df)
    female_n = len(female_df)
    if total_n > 0:
        expected = [total_n / 2, total_n / 2]
        chi_stat, p_val = chisquare([male_n, female_n], f_exp=expected)
        gender_p = p_val
    else:
        gender_p = np.nan

    stats.append({
        'Characteristic': 'Gender (N)',
        'All': f"{total_n}",
        'Male': f"{male_n}",
        'Female': f"{female_n}",
        'p_value': gender_p,
        "Cohen's_d": 'N/A'
    })

    # Continuous characteristics
    for col, label in [('age', 'Age (years)'), ('bmi', 'BMI (kg/m²)'),
                       ('hr_mean', 'Mean HR (BPM)'), ('hr_max', 'Max HR (BPM)'),
                       ('rmssd_max', 'Max RMSSD (ms)')]:
        if col not in results_df.columns:
            continue

        all_vals = results_df[col].dropna()
        male_vals = male_df[col].dropna()
        female_vals = female_df[col].dropna()

        p_value = np.nan
        if len(male_vals) > 1 and len(female_vals) > 1:
            _, p_value = ttest_ind(male_vals, female_vals, equal_var=False)

        d_val = cohen_d(male_vals, female_vals)
        stats.append({
            'Characteristic': label,
            'All': format_mean_sd(all_vals),
            'Male': format_mean_sd(male_vals),
            'Female': format_mean_sd(female_vals),
            'p_value': p_value,
            "Cohen's_d": d_val if d_val is not None else np.nan
        })

    return pd.DataFrame(stats)


def compare_models_by_sex(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare model fits between sexes using Mann-Whitney U test (Table II style).
    
    Args:
        results_df: DataFrame from run_analysis with 'gender' column
    
    Returns:
        DataFrame with sex-stratified comparisons
    """
    if 'gender' not in results_df.columns:
        print("Warning: 'gender' column not found")
        return pd.DataFrame()
    
    comparisons = []
    
    for model in ['hyperbola', 'biexponential', 'exponential']:
        col = f'{model}_adj_r2'
        if col not in results_df.columns:
            continue
        
        male = results_df[results_df['gender'] == 'Male'][col].dropna()
        female = results_df[results_df['gender'] == 'Female'][col].dropna()
        
        if len(male) > 0 and len(female) > 0:
            u_stat, p_value = mannwhitneyu(male, female, alternative='two-sided')
            
            # Rank-biserial correlation
            n1, n2 = len(male), len(female)
            rank_biserial = 1 - (2 * u_stat) / (n1 * n2)
            
            comparisons.append({
                'Model': model.capitalize(),
                'Male_Median': male.median(),
                'Male_SD': male.std(),
                'Female_Median': female.median(),
                'Female_SD': female.std(),
                'U_Statistic': u_stat,
                'p_value': p_value,
                'Rank_Biserial_r': abs(rank_biserial)
            })
    
    return pd.DataFrame(comparisons)


def compare_models_by_age(results_df: pd.DataFrame,
                          age_bins: List[Tuple[int, int]] = [(0, 25), (25, 30), (30, 100)],
                          age_labels: List[str] = ['<25', '25-30', '>30']) -> pd.DataFrame:
    """
    Compare model fits across age groups using Kruskal-Wallis test (Table III style).
    
    Args:
        results_df: DataFrame from run_analysis with 'age' column
        age_bins: List of (min, max) age tuples
        age_labels: Labels for age groups
    
    Returns:
        DataFrame with age-stratified comparisons
    """
    if 'age' not in results_df.columns:
        print("Warning: 'age' column not found")
        return pd.DataFrame()
    
    # Create age groups
    # Use right=False for left-inclusive bins: [0,25), [25,30), [30,inf)
    # This matches the original notebook methodology
    df = results_df.copy()
    df['age_group'] = pd.cut(
        df['age'],
        bins=[b[0] for b in age_bins] + [age_bins[-1][1]],
        labels=age_labels,
        right=False
    )
    
    comparisons = []
    
    for model in ['hyperbola', 'biexponential', 'exponential']:
        col = f'{model}_adj_r2'
        if col not in df.columns:
            continue
        
        groups = [df[df['age_group'] == label][col].dropna().values 
                  for label in age_labels]
        groups = [g for g in groups if len(g) > 0]
        
        if len(groups) >= 2:
            h_stat, p_value = kruskal(*groups)
            
            # Epsilon-squared effect size
            n = sum(len(g) for g in groups)
            epsilon_sq = (h_stat - len(groups) + 1) / (n - 1)
            
            row = {
                'Model': model.capitalize(),
                'H_Statistic': h_stat,
                'p_value': p_value,
                'Epsilon_Squared': epsilon_sq
            }
            
            for i, label in enumerate(age_labels):
                group_data = df[df['age_group'] == label][col].dropna()
                row[f'{label}_N'] = len(group_data)
                row[f'{label}_Median'] = group_data.median() if len(group_data) > 0 else np.nan
                row[f'{label}_SD'] = group_data.std() if len(group_data) > 0 else np.nan
            
            comparisons.append(row)
    
    return pd.DataFrame(comparisons)


def run_meta_regression(results_df: pd.DataFrame,
                        target_model: str = 'hyperbola',
                        include_interactions: bool = False) -> Dict:
    """
    Run meta-regression with predictor variables (Table IV style).
    
    Uses statsmodels OLS for regression analysis.
    Matches the original notebook methodology with standardized predictors.
    
    Args:
        results_df: DataFrame from run_analysis
        target_model: Which model's Adj.R² to use as dependent variable
        include_interactions: If True, include Age interaction terms
    
    Returns:
        Dictionary with regression results
    """
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
    except ImportError:
        print("statsmodels required for meta-regression")
        return {}
    
    target_col = f'{target_model}_adj_r2'
    if target_col not in results_df.columns:
        return {}
    
    df = results_df.dropna(subset=[target_col]).copy()
    
    # Define base predictors matching original notebook
    base_predictors = ['age', 'bmi', 'hr_max', 'rmssd_max', 'prop_rest']
    available_predictors = [p for p in base_predictors if p in df.columns]
    
    if len(available_predictors) == 0:
        return {}
    
    # Drop rows with NaN in any predictor or target
    df = df.dropna(subset=available_predictors + [target_col])
    
    if len(df) < 5:
        print(f"Warning: Too few subjects ({len(df)}) for meta-regression")
        return {}
    
    # Standardize predictors (z-score normalization) as per original notebook
    scaled_cols = {}
    for col in available_predictors:
        scaled_name = f'{col}_scaled'
        df[scaled_name] = (df[col] - df[col].mean()) / df[col].std()
        scaled_cols[col] = scaled_name
    
    # Create BMI squared term (on scaled BMI)
    if 'bmi' in scaled_cols:
        df['bmi_scaled_sq'] = df[scaled_cols['bmi']] ** 2
    
    # Rename target for formula compatibility
    df['target'] = df[target_col]
    
    # Build formula matching original notebook
    if include_interactions:
        # Interaction model: includes Age × HR_max, Age × RMSSD_max, Age × Prop_Rest
        formula_parts = ['target ~ ']
        terms = []
        if 'age' in scaled_cols:
            terms.append(scaled_cols['age'])
        if 'bmi' in scaled_cols:
            terms.append('bmi_scaled_sq')      # Quadratic BMI term only
        if 'hr_max' in scaled_cols:
            terms.append(scaled_cols['hr_max'])
        if 'rmssd_max' in scaled_cols:
            terms.append(scaled_cols['rmssd_max'])
        if 'prop_rest' in scaled_cols:
            terms.append(scaled_cols['prop_rest'])
        
        # Add interaction terms
        if 'age' in scaled_cols and 'hr_max' in scaled_cols:
            terms.append(f"{scaled_cols['age']}:{scaled_cols['hr_max']}")
        if 'age' in scaled_cols and 'rmssd_max' in scaled_cols:
            terms.append(f"{scaled_cols['age']}:{scaled_cols['rmssd_max']}")
        if 'age' in scaled_cols and 'prop_rest' in scaled_cols:
            terms.append(f"{scaled_cols['age']}:{scaled_cols['prop_rest']}")
        
        formula = 'target ~ ' + ' + '.join(terms)
    else:
        # Basic model
        terms = []
        if 'age' in scaled_cols:
            terms.append(scaled_cols['age'])
        if 'bmi' in scaled_cols:
            terms.append('bmi_scaled_sq')      # Quadratic BMI term only
        if 'hr_max' in scaled_cols:
            terms.append(scaled_cols['hr_max'])
        if 'rmssd_max' in scaled_cols:
            terms.append(scaled_cols['rmssd_max'])
        if 'prop_rest' in scaled_cols:
            terms.append(scaled_cols['prop_rest'])
        
        formula = 'target ~ ' + ' + '.join(terms)
    
    # Fit OLS using formula API
    model = smf.ols(formula, data=df).fit()
    
    # Map scaled names back to readable names for output
    name_map = {
        'Intercept': 'const',
        'age_scaled': 'Age',
        'bmi_scaled': 'BMI',
        'bmi_scaled_sq': 'BMI²',
        'hr_max_scaled': 'HR_peak',
        'rmssd_max_scaled': 'RMSSD_Max',
        'prop_rest_scaled': 'Prop_Rest',
        'age_scaled:hr_max_scaled': 'Age x HR_Max',
        'age_scaled:rmssd_max_scaled': 'Age x RMSSD_Max',
        'age_scaled:prop_rest_scaled': 'Age x Prop_Rest',
    }
    
    coefficients = {}
    pvalues = {}
    for param_name in model.params.index:
        readable_name = name_map.get(param_name, param_name)
        coefficients[readable_name] = model.params[param_name]
        pvalues[readable_name] = model.pvalues[param_name]
    
    return {
        'model': target_model,
        'model_type': 'Interaction' if include_interactions else 'Basic',
        'n': int(model.nobs),
        'r2': model.rsquared,
        'adj_r2': model.rsquared_adj,
        'f_statistic': model.fvalue,
        'f_pvalue': model.f_pvalue,
        'aic': model.aic,
        'bic': model.bic,
        'coefficients': coefficients,
        'pvalues': pvalues,
        'summary': model.summary()
    }
