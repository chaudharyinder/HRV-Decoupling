#!/usr/bin/env python
"""
Script 04: Run Analysis

Runs the full HR-HRV meta-regression analysis on the combined dataset.

Usage:
    python scripts/04_run_analysis.py --input data/combined/meta_dataset_combined.csv
    
Output:
    - Subject-level results CSV
    - Model comparison tables
    - Meta-regression results
"""

import sys
import argparse
from pathlib import Path
import pandas as pd

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.analysis import (
    run_analysis,
    compute_descriptive_stats,
    compare_models_by_sex,
    compare_models_by_age,
    run_meta_regression
)


def main():
    parser = argparse.ArgumentParser(description='Run HR-HRV meta-regression analysis')
    
    data_dir = Path(__file__).parent.parent / 'data'
    output_dir = Path(__file__).parent.parent / 'outputs'
    
    # Default to original dataset if it exists, otherwise use repo's processed data
    original_dataset = Path(r'E:\EFolder\HRHRV\Datasets\meta_dataset_combined.csv')
    if original_dataset.exists():
        default_input = str(original_dataset)
    else:
        default_input = str(data_dir / 'combined' / 'meta_dataset_combined.csv')
    
    parser.add_argument('--input', '-i', type=str,
                        default=default_input,
                        help='Path to combined dataset CSV')
    parser.add_argument('--output-dir', '-o', type=str,
                        default=str(output_dir),
                        help='Output directory for results')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    tables_dir = output_dir / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("HR-HRV Meta-Regression Analysis")
    print("=" * 60)
    
    # Load data
    print(f"\nLoading data from: {input_path}")
    df = pd.read_csv(input_path)
    print(f"  Total windows: {len(df)}")
    
    # Determine column names (handle original dataset vs older formats)
    subject_col = 'Subject_ID' if 'Subject_ID' in df.columns else 'subject_id'
    hr_col = 'HR_PPG'
    rmssd_col = 'RMSSD_ECG_ms' if 'RMSSD_ECG_ms' in df.columns else 'RMSSD_ECG'
    
    # Apply track filter (matches original notebook behavior)
    track_col = 'Track' if 'Track' in df.columns else 'track'
    if track_col in df.columns:
        df = df[df[track_col] == 'FILTERED_3DACC'].copy()
        print(f"  Filtered windows (FILTERED_3DACC): {len(df)}")
    print(f"  Subjects: {df[subject_col].nunique()}")
    
    # Run main analysis
    print("\n" + "-" * 40)
    print("Fitting models to each subject...")
    print("-" * 40)
    
    results_df = run_analysis(df, subject_col=subject_col, hr_col=hr_col, 
                              rmssd_col=rmssd_col, verbose=True)
    
    # Save subject-level results
    results_path = tables_dir / 'subject_results.csv'
    results_df.to_csv(results_path, index=False)
    print(f"\nSubject results saved to: {results_path}")
    
    # Table I: Descriptive Statistics
    print("\n" + "=" * 60)
    print("TABLE I: Descriptive Statistics")
    print("=" * 60)
    desc_stats = compute_descriptive_stats(results_df)
    print(desc_stats.to_string(index=False))
    desc_stats.to_csv(tables_dir / 'table1_descriptive.csv', index=False)
    
    # Table II: Sex-stratified comparisons
    print("\n" + "=" * 60)
    print("TABLE II: Sex-Stratified Model Comparisons")
    print("=" * 60)
    sex_comparison = compare_models_by_sex(results_df)
    if len(sex_comparison) > 0:
        print(sex_comparison.to_string(index=False))
        sex_comparison.to_csv(tables_dir / 'table2_sex_comparison.csv', index=False)
    else:
        print("  (Gender data not available)")
    
    # Table III: Age-stratified comparisons
    print("\n" + "=" * 60)
    print("TABLE III: Age-Stratified Model Comparisons")
    print("=" * 60)
    age_comparison = compare_models_by_age(results_df)
    if len(age_comparison) > 0:
        print(age_comparison.to_string(index=False))
        age_comparison.to_csv(tables_dir / 'table3_age_comparison.csv', index=False)
    else:
        print("  (Age data not available)")
    
    # Table IV: Meta-regression (Basic and Interaction models)
    print("\n" + "=" * 60)
    print("TABLE IV: Meta-Regression Results")
    print("=" * 60)
    
    meta_regression_results = []
    
    for model in ['hyperbola', 'exponential', 'biexponential']:
        # Basic model
        results_basic = run_meta_regression(results_df, target_model=model, include_interactions=False)
        # Interaction model
        results_interaction = run_meta_regression(results_df, target_model=model, include_interactions=True)
        
        if results_basic:
            print(f"\n{model.upper()} - Basic Model:")
            print(f"  N = {results_basic['n']}")
            print(f"  Adjusted R² = {results_basic['adj_r2']:.3f}")
            print(f"  AIC = {results_basic['aic']:.3f}, BIC = {results_basic['bic']:.3f}")
            print(f"  F = {results_basic['f_statistic']:.3f}, p = {results_basic['f_pvalue']:.4f}")
            print("  Coefficients:")
            for var, coef in results_basic['coefficients'].items():
                pval = results_basic['pvalues'].get(var, 1)
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                print(f"    {var}: β = {coef:.3f}{sig}")
            
            meta_regression_results.append({
                'Model': model.capitalize(),
                'Type': 'Basic',
                **{f'β_{k}': v for k, v in results_basic['coefficients'].items()},
                'Adj_R2': results_basic['adj_r2'],
                'AIC': results_basic['aic'],
                'BIC': results_basic['bic'],
                'F_statistic': results_basic['f_statistic']
            })
        
        if results_interaction:
            print(f"\n{model.upper()} - Interaction Model:")
            print(f"  N = {results_interaction['n']}")
            print(f"  Adjusted R² = {results_interaction['adj_r2']:.3f}")
            print(f"  AIC = {results_interaction['aic']:.3f}, BIC = {results_interaction['bic']:.3f}")
            print(f"  F = {results_interaction['f_statistic']:.3f}, p = {results_interaction['f_pvalue']:.4f}")
            print("  Coefficients:")
            for var, coef in results_interaction['coefficients'].items():
                pval = results_interaction['pvalues'].get(var, 1)
                sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                print(f"    {var}: β = {coef:.3f}{sig}")
            
            meta_regression_results.append({
                'Model': model.capitalize(),
                'Type': 'Interaction',
                **{f'β_{k}': v for k, v in results_interaction['coefficients'].items()},
                'Adj_R2': results_interaction['adj_r2'],
                'AIC': results_interaction['aic'],
                'BIC': results_interaction['bic'],
                'F_statistic': results_interaction['f_statistic']
            })
    
    # Save meta-regression results
    if meta_regression_results:
        meta_df = pd.DataFrame(meta_regression_results)
        meta_df.to_csv(tables_dir / 'table4_meta_regression.csv', index=False)
        print(f"\nMeta-regression results saved to: {tables_dir / 'table4_meta_regression.csv'}")
    
    print("\n" + "=" * 60)
    print("Analysis Complete!")
    print(f"   Results saved to: {tables_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
