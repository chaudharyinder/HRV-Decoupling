"""
Dataset Combiner

Combines processed WESAD and PPG-DaLiA datasets into a single
meta-analysis dataset with consistent formatting matching the
original meta_dataset_combined.csv schema.

Key output columns (matching original notebook):
- Subject_ID, Age, Gender, BMI (if available)
- HR_ECG, HR_PPG
- RMSSD_ECG_ms, ln(RMSSD)_ECG
- LF, HF, Total_Power, ln(Total_Power)
- Activity_ID, Condition/Activity_Name
- Track
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional


def combine_datasets(wesad_path: Path, ppgdalia_path: Path,
                     output_path: Optional[Path] = None,
                     track_filter: Optional[str] = None) -> pd.DataFrame:
    """
    Combine WESAD and PPG-DaLiA processed datasets.
    
    Both datasets should have the same column schema from the updated processors.
    The main difference is that PPG-DaLiA has additional columns (BMI, Height_cm, etc.)
    which will be NaN for WESAD subjects.
    
    Args:
        wesad_path: Path to WESAD refined CSV
        ppgdalia_path: Path to PPG-DaLiA refined CSV
        output_path: Optional path to save combined CSV
        track_filter: Optional filter for specific processing track (e.g., 'FILTERED_3DACC')
    
    Returns:
        Combined DataFrame with consistent columns matching original format
    """
    
    # Load datasets
    print("Loading WESAD...")
    df_wesad = pd.read_csv(wesad_path)
    print(f"  {len(df_wesad)} windows, {df_wesad['Subject_ID'].nunique()} subjects")
    
    print("Loading PPG-DaLiA...")
    df_ppgdalia = pd.read_csv(ppgdalia_path)
    print(f"  {len(df_ppgdalia)} windows, {df_ppgdalia['Subject_ID'].nunique()} subjects")
    
    # Add dataset source before combining
    df_wesad['Dataset'] = 'WESAD'
    df_ppgdalia['Dataset'] = 'PPG-DaLiA'
    
    # Add dataset prefix to Subject_ID to distinguish subjects from different datasets
    # W_S10 for WESAD subject S10, D_S1 for PPG-DaLiA subject S1
    df_wesad['Subject_ID'] = 'W_' + df_wesad['Subject_ID'].astype(str)
    df_ppgdalia['Subject_ID'] = 'D_' + df_ppgdalia['Subject_ID'].astype(str)
    
    # Harmonize activity column names
    # WESAD uses 'Condition', PPG-DaLiA uses 'Activity_Name'
    if 'Condition' in df_wesad.columns and 'Activity_Name' not in df_wesad.columns:
        df_wesad['Activity_Name'] = df_wesad['Condition']
    if 'Activity_Name' in df_ppgdalia.columns and 'Condition' not in df_ppgdalia.columns:
        df_ppgdalia['Condition'] = df_ppgdalia['Activity_Name']
    
    # Add missing columns with NaN for WESAD (PPG-DaLiA specific columns)
    ppgdalia_only_cols = ['Height_cm', 'Weight_kg', 'BMI', 'Skin_Type', 'Fitness_Level']
    for col in ppgdalia_only_cols:
        if col not in df_wesad.columns:
            df_wesad[col] = np.nan
    
    # Define the canonical column order (matching original meta_dataset_combined.csv)
    output_columns = [
        # Window metadata
        'Window_ID', 'Window_Start_s', 'Window_Dur_s', 'Label_Fraction',
        # Subject metadata
        'Subject_ID', 'Dataset', 'Age', 'Gender', 
        # PPG-DaLiA specific (will be NaN for WESAD)
        'Height_cm', 'Weight_kg', 'BMI', 'Skin_Type', 'Fitness_Level',
        # Activity
        'Activity_ID', 'Condition', 'Activity_Name',
        # Track & motion
        'Track', 'ACC_RMS_g', 'ACC_SE', 'Motion_Flag',
        # Physiology
        'HR_ECG', 'HR_PPG', 'ECG_BeatCount', 'PPG_BeatCount',
        # HRV metrics
        'LF', 'HF', 'RMSSD_ECG_ms', 'ln(RMSSD)_ECG', 'Total_Power', 'ln(Total_Power)'
    ]
    
    # Filter columns to only those that exist
    wesad_cols = [c for c in output_columns if c in df_wesad.columns]
    ppgdalia_cols = [c for c in output_columns if c in df_ppgdalia.columns]
    
    # Ensure both have the same columns
    all_cols = list(set(wesad_cols) | set(ppgdalia_cols))
    for col in all_cols:
        if col not in df_wesad.columns:
            df_wesad[col] = np.nan
        if col not in df_ppgdalia.columns:
            df_ppgdalia[col] = np.nan
    
    # Select columns in canonical order
    final_cols = [c for c in output_columns if c in all_cols]
    
    df_wesad = df_wesad[final_cols]
    df_ppgdalia = df_ppgdalia[final_cols]
    
    # Filter by track if specified
    if track_filter:
        print(f"Filtering to Track='{track_filter}'...")
        if 'Track' in df_wesad.columns:
            df_wesad = df_wesad[df_wesad['Track'] == track_filter]
        if 'Track' in df_ppgdalia.columns:
            df_ppgdalia = df_ppgdalia[df_ppgdalia['Track'] == track_filter]
    
    # Combine
    print("Combining datasets...")
    combined = pd.concat([df_wesad, df_ppgdalia], ignore_index=True)
    
    # Sort by dataset, subject, and window start time
    combined = combined.sort_values(by=['Dataset', 'Subject_ID', 'Window_Start_s', 'Track']).reset_index(drop=True)
    
    print(f"\nCombined dataset:")
    print(f"  Total windows: {len(combined)}")
    print(f"  Total subjects: {combined['Subject_ID'].nunique()}")
    print(f"  WESAD subjects: {combined[combined['Dataset']=='WESAD']['Subject_ID'].nunique()}")
    print(f"  PPG-DaLiA subjects: {combined[combined['Dataset']=='PPG-DaLiA']['Subject_ID'].nunique()}")
    
    # Track breakdown
    if 'Track' in combined.columns:
        print(f"\nBy Track:")
        for track in combined['Track'].unique():
            track_df = combined[combined['Track'] == track]
            print(f"  {track}: {len(track_df)} windows, {track_df['Subject_ID'].nunique()} subjects")
    
    # Subject-level summary
    subject_summary = combined.groupby('Subject_ID').agg({
        'HR_PPG': ['mean', 'std', 'min', 'max'],
        'RMSSD_ECG_ms': ['mean', 'max'],
        'Window_ID': 'count'
    }).round(2)
    subject_summary.columns = ['HR_mean', 'HR_std', 'HR_min', 'HR_max', 
                               'RMSSD_mean', 'RMSSD_max', 'n_windows']
    print(f"\nPer-subject HR summary:")
    print(subject_summary)
    
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(output_path, index=False)
        print(f"\nSaved to {output_path}")
    
    return combined


def load_combined_dataset(path: Path) -> pd.DataFrame:
    """
    Load the combined dataset with proper dtypes.
    
    Args:
        path: Path to combined CSV
    
    Returns:
        DataFrame with proper column types
    """
    df = pd.read_csv(path)
    
    # Convert categorical columns
    if 'Gender' in df.columns:
        df['Gender'] = df['Gender'].astype('category')
    if 'Dataset' in df.columns:
        df['Dataset'] = df['Dataset'].astype('category')
    if 'Track' in df.columns:
        df['Track'] = df['Track'].astype('category')
    if 'Condition' in df.columns:
        df['Condition'] = df['Condition'].astype('category')
    if 'Activity_Name' in df.columns:
        df['Activity_Name'] = df['Activity_Name'].astype('category')
    
    return df


if __name__ == "__main__":
    # Default paths
    DATA_DIR = Path(__file__).parent.parent.parent / "data"
    
    WESAD_PATH = DATA_DIR / "processed" / "wesad_refined.csv"
    PPGDALIA_PATH = DATA_DIR / "processed" / "ppgdalia_refined.csv"
    OUTPUT_PATH = DATA_DIR / "combined" / "meta_dataset_combined.csv"
    
    # Ensure output directory exists
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    # Combine datasets (no track filter - keep both tracks)
    df = combine_datasets(WESAD_PATH, PPGDALIA_PATH, OUTPUT_PATH, track_filter=None)
