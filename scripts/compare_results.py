"""Compare preprocessing results with expected outputs."""
import pandas as pd

# Expected results
print("="*60)
print("COMPARISON OF PIPELINE OUTPUT VS EXPECTED RESULTS")
print("="*60)

# WESAD comparison
print("\n--- WESAD ---")
try:
    df_expected = pd.read_csv(r"D:\EFolder\HRHRV\Datasets\WESAD\Refined_Dataset_with_BMI.csv")
    df_repo = pd.read_csv(r"D:\EFolder\HRHRV\Datasets\weighted r2\HR-HRV-Meta-Regression\data\processed\wesad_refined.csv")
    
    print(f"Expected: {len(df_expected)} rows, {df_expected['Subject_ID'].nunique()} subjects")
    print(f"Repo:     {len(df_repo)} rows, {df_repo['subject_id'].nunique()} subjects")
except Exception as e:
    print(f"Error: {e}")

# PPG-DaLiA comparison
print("\n--- PPG-DaLiA ---")
try:
    df_expected_ppg = pd.read_csv(r"D:\EFolder\HRHRV\Datasets\PPG-DaLiA\PPG_FieldStudy\PPG-DaLiA_Refined_Dataset_Processed_WESAD_Filters.csv")
    df_repo_ppg = pd.read_csv(r"D:\EFolder\HRHRV\Datasets\weighted r2\HR-HRV-Meta-Regression\data\processed\ppgdalia_refined.csv")
    
    print(f"Expected: {len(df_expected_ppg)} rows, {df_expected_ppg['Subject_ID'].nunique()} subjects")
    print(f"Repo:     {len(df_repo_ppg)} rows, {df_repo_ppg['subject_id'].nunique()} subjects")
except Exception as e:
    print(f"Error: {e}")

# Combined meta_dataset_combined.csv comparison
print("\n--- Combined Meta Dataset ---")
try:
    df_meta = pd.read_csv(r"D:\EFolder\HRHRV\Datasets\meta_dataset_combined.csv")
    print(f"Expected combined: {len(df_meta)} rows, {df_meta['Subject_ID'].nunique()} subjects")
    print(f"Repo combined potential: {len(df_repo) + len(df_repo_ppg)} rows, {df_repo['subject_id'].nunique() + df_repo_ppg['subject_id'].nunique()} subjects")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "="*60)
print("Notes:")
print("- The original notebooks may have different filtering criteria")
print("- Row counts may differ due to label fraction thresholds and motion rejection")
print("="*60)
