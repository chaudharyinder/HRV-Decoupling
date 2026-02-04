"""
WESAD Dataset Preprocessor

Processes raw WESAD .pkl files to extract HR and HRV metrics.
Based on the methodology from Refined Filtering WESAD.ipynb.

Key changes from original code to match original notebook:
- Outputs BOTH UNFILTERED and FILTERED_3DACC tracks (like original)
- Uses column names matching original (Subject_ID, HR_ECG, HR_PPG, RMSSD_ECG_ms, etc.)
- Uses HeartPy for ECG processing (not pre-computed r_peaks which WESAD doesn't have)
"""

import numpy as np
import pandas as pd
import pickle
import gc
from pathlib import Path
from typing import Optional, Dict, Tuple
from scipy.signal import butter, filtfilt
from scipy.fft import rfft
from scipy.stats import entropy as shannon_entropy
import warnings

try:
    import heartpy as hp
except ImportError:
    hp = None
    print("Warning: heartpy not installed. Install with: pip install heartpy")

try:
    import padasip as pa
except ImportError:
    pa = None
    print("Warning: padasip not installed. Install with: pip install padasip")


# WESAD participant demographics (from dataset readme files)
# Height (cm), Weight (kg) extracted from each subject's readme.txt
PARTICIPANT_DEMOGRAPHICS = {
    'S2':  {'Age': 27, 'Gender': 'Male', 'Height_cm': 175, 'Weight_kg': 80},
    'S3':  {'Age': 27, 'Gender': 'Male', 'Height_cm': 177, 'Weight_kg': 72.3},
    'S4':  {'Age': 25, 'Gender': 'Male', 'Height_cm': 175, 'Weight_kg': 90},
    'S5':  {'Age': 35, 'Gender': 'Male', 'Height_cm': 182, 'Weight_kg': 74.2},
    'S6':  {'Age': 27, 'Gender': 'Male', 'Height_cm': 191, 'Weight_kg': 83.2},
    'S7':  {'Age': 28, 'Gender': 'Male', 'Height_cm': 172, 'Weight_kg': 64.6},
    'S8':  {'Age': 27, 'Gender': 'Female', 'Height_cm': 166, 'Weight_kg': 59.6},
    'S9':  {'Age': 26, 'Gender': 'Male', 'Height_cm': 176, 'Weight_kg': 70.9},
    'S10': {'Age': 28, 'Gender': 'Male', 'Height_cm': 168, 'Weight_kg': 67.7},
    'S11': {'Age': 26, 'Gender': 'Female', 'Height_cm': 165, 'Weight_kg': 50.3},
    'S13': {'Age': 28, 'Gender': 'Male', 'Height_cm': 178, 'Weight_kg': 79.3},
    'S14': {'Age': 27, 'Gender': 'Male', 'Height_cm': 180, 'Weight_kg': 80},
    'S15': {'Age': 28, 'Gender': 'Male', 'Height_cm': 172, 'Weight_kg': 71},
    'S16': {'Age': 24, 'Gender': 'Male', 'Height_cm': 181, 'Weight_kg': 66.8},
    'S17': {'Age': 29, 'Gender': 'Female', 'Height_cm': 178, 'Weight_kg': 64},
}

# Activity labels (matching original notebook)
ACTIVITY_MAP = {
    0: {'name': 'Transient',  'color': 'gray'},
    1: {'name': 'Baseline',   'color': 'blue'},
    2: {'name': 'Stress',     'color': 'red'},
    3: {'name': 'Amusement',  'color': 'green'},
    4: {'name': 'Meditation', 'color': 'purple'}
}

LABELS_OF_INTEREST = [0, 1, 2, 3, 4]

# Processing parameters (matching original notebook)
WINDOW_SIZE_SEC = 120
STEP_SIZE_SEC = 30
MIN_BEATS_PER_MIN = 30
HR_MIN, HR_MAX = 35, 200
RMSSD_MAX_MS = 400
ACC_RMS_THR_G = 0.15
ACC_SE_THR = 4.0
PHYSIOLOGICAL_MAX_POWER = 50000


def butter_bandpass_filter(data: np.ndarray, lowcut: float, highcut: float,
                           fs: float, order: int = 3) -> np.ndarray:
    """Apply Butterworth bandpass filter."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y


def spectral_entropy(x: np.ndarray, fs: float, eps: float = 1e-12) -> float:
    """Compute spectral entropy of signal (for motion detection)."""
    X = rfft(x - np.mean(x))
    psd = np.abs(X) ** 2
    psd = psd / (np.sum(psd) + eps)
    return float(shannon_entropy(psd + eps))


def process_ppg_track(ppg_vec: np.ndarray, fs: float, window_sec: int) -> Optional[Dict]:
    """
    Process a PPG segment using HeartPy and return HR/beat count.
    This is used for BOTH unfiltered and filtered PPG tracks.
    
    Returns dict with hr and beat_count or None if processing fails.
    """
    if hp is None:
        return None
    
    try:
        wd, m = hp.process(ppg_vec, sample_rate=fs)
        beat_count = int(len(wd.get('peaklist', [])))
        hr = float(m.get('bpm', np.nan))
        
        # Apply min beats rule (MIN_BEATS_PER_MIN * window_minutes)
        min_beats = int(MIN_BEATS_PER_MIN * (window_sec / 60.0))  # 60 beats for 120s window
        
        if beat_count < min_beats or np.isnan(hr) or hr < HR_MIN or hr > HR_MAX:
            return None
        
        return {'beat_count': beat_count, 'hr': hr}
    except Exception:
        return None


def process_wesad_subject(pkl_path: Path, debug: bool = False) -> pd.DataFrame:
    """
    Process a single WESAD subject's .pkl file.
    
    Produces BOTH UNFILTERED and FILTERED_3DACC tracks like the original notebook.
    Uses HeartPy for ECG processing to get ground truth HRV.
    
    Args:
        pkl_path: Path to the subject's .pkl file
        debug: Print debug information
    
    Returns:
        DataFrame with extracted features for this subject (both tracks)
    """
    if hp is None or pa is None:
        raise ImportError("heartpy and padasip are required")
    
    participant_id = pkl_path.stem.upper()
    
    if participant_id not in PARTICIPANT_DEMOGRAPHICS:
        if debug:
            print(f"Skipping {participant_id}: not in demographics")
        return pd.DataFrame()
    
    demo = PARTICIPANT_DEMOGRAPHICS[participant_id]
    
    # Load data
    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
    except Exception as e:
        print(f"Could not load {pkl_path}: {e}")
        return pd.DataFrame()
    
    # Extract signals
    ecg = np.asarray(data.get('signal', {}).get('chest', {}).get('ECG', []), dtype=np.float32).flatten()
    ppg = np.asarray(data.get('signal', {}).get('wrist', {}).get('BVP', []), dtype=np.float32).flatten()
    acc_raw = np.asarray(data.get('signal', {}).get('wrist', {}).get('ACC', []), dtype=np.float32)
    labels = np.asarray(data.get('label', []), dtype=int).flatten()
    
    del data
    gc.collect()
    
    if ecg.size == 0 or ppg.size == 0 or acc_raw.size == 0:
        print(f"{participant_id}: Missing ECG/PPG/ACC data")
        return pd.DataFrame()
    
    # Fix ACC shape -> 3 columns in g
    if acc_raw.ndim == 1:
        if acc_raw.size % 3 != 0:
            acc_raw = acc_raw[:acc_raw.size - (acc_raw.size % 3)]
        try:
            acc = acc_raw.reshape(-1, 3) / 64.0
        except Exception as e:
            print(f"{participant_id}: Could not reshape ACC: {e}")
            return pd.DataFrame()
    elif acc_raw.ndim == 2 and acc_raw.shape[1] == 3:
        acc = acc_raw / 64.0
    else:
        print(f"{participant_id}: Unexpected ACC shape {acc_raw.shape}")
        return pd.DataFrame()
    
    # Sampling rates
    fs_ecg, fs_ppg, fs_acc = 700, 64, 32
    win_ecg = int(WINDOW_SIZE_SEC * fs_ecg)
    step_ecg = int(STEP_SIZE_SEC * fs_ecg)
    win_ppg = int(WINDOW_SIZE_SEC * fs_ppg)
    win_acc = int(WINDOW_SIZE_SEC * fs_acc)
    
    if len(ecg) < win_ecg:
        print(f"{participant_id}: ECG too short")
        return pd.DataFrame()
    
    all_results = []
    end_point = len(ecg) - win_ecg + 1
    
    for i in range(0, end_point, step_ecg):
        try:
            ecg_start, ecg_end = i, i + win_ecg
            t0 = i / fs_ecg
            ppg_start, ppg_end = int(t0 * fs_ppg), int(t0 * fs_ppg) + win_ppg
            acc_start, acc_end = int(t0 * fs_acc), int(t0 * fs_acc) + win_acc
            
            if acc_end > len(acc) or ppg_end > len(ppg):
                continue
            
            seg_ecg = ecg[ecg_start:ecg_end]
            seg_ppg = ppg[ppg_start:ppg_end]
            seg_acc = acc[acc_start:acc_end]
            seg_labels = labels[ecg_start:ecg_end] if labels.size >= ecg_end else labels
            
            # -------- Label stats (dominant label, fraction) --------
            if seg_labels.size > 0:
                s = pd.Series(seg_labels)
                label_counts = s.value_counts(normalize=True)
                current_label_id = int(label_counts.idxmax())
                label_frac = float(label_counts.max())
            else:
                current_label_id, label_frac = -1, 0.0
            
            # -------- ACC features & motion flag --------
            acc_mag = np.linalg.norm(seg_acc, axis=1)
            acc_rms = float(np.sqrt(np.mean(acc_mag ** 2)))
            acc_se = spectral_entropy(acc_mag, fs_acc)
            motion_flag = (acc_rms > ACC_RMS_THR_G) or (acc_se > ACC_SE_THR)
            
            # -------- Signal Filtering --------
            filtered_ecg = butter_bandpass_filter(seg_ecg, 0.5, 40, fs_ecg)
            filtered_ppg = butter_bandpass_filter(seg_ppg, 0.7, 3.5, fs_ppg)
            
            # -------- PPG tracks --------
            ppg_unfiltered = filtered_ppg.copy()  # Bandpass only
            
            # NLMS adaptive clean using 3D ACC
            acc_resampled = np.stack([
                np.interp(np.linspace(0, 1, num=len(filtered_ppg)),
                          np.linspace(0, 1, num=len(seg_acc[:, j])),
                          seg_acc[:, j])
                for j in range(3)
            ], axis=1).astype(np.float32)
            f = pa.filters.FilterNLMS(n=3, mu=0.1)
            y, e, w = f.run(d=filtered_ppg, x=acc_resampled)
            ppg_filtered = e.astype(np.float32)
            
            # -------- ECG ground-truth HRV/HR using HeartPy --------
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    wd_ecg, m_ecg = hp.process(filtered_ecg, sample_rate=fs_ecg,
                                               report_time=False, calc_freq=True)
            except Exception:
                continue
            
            required = ['vlf', 'lf', 'hf', 'rmssd', 'bpm']
            if not all(k in m_ecg for k in required):
                continue
            
            total_power = float(m_ecg['vlf'] + m_ecg['lf'] + m_ecg['hf'])
            if total_power <= 0 or not (0 < total_power < PHYSIOLOGICAL_MAX_POWER):
                continue
            ln_total_power = np.log(total_power)
            
            rmssd_ecg = float(m_ecg['rmssd'])
            hr_ecg = float(m_ecg['bpm'])
            if (np.isnan(rmssd_ecg) or rmssd_ecg <= 0 or rmssd_ecg > RMSSD_MAX_MS or
                np.isnan(hr_ecg) or hr_ecg < HR_MIN or hr_ecg > HR_MAX):
                continue
            ln_rmssd_ecg = np.log(rmssd_ecg)
            ecg_beat_count = int(len(wd_ecg.get('RR_list', [])) + 1)  # approx
            
            # -------- PPG tracks dictionary --------
            ppg_tracks = {
                "UNFILTERED": ppg_unfiltered,
                "FILTERED_3DACC": ppg_filtered
            }
            
            # ========= Track loop (produce one row per track) =========
            for track_name, ppg_vec in ppg_tracks.items():
                window_id = f"{participant_id}_{int(t0)}"
                
                # (A) Apply label-stability gate for the ANALYSIS dataset
                if current_label_id not in LABELS_OF_INTEREST or label_frac < 0.70:
                    continue
                
                # (B) Process PPG track (applies min-beats & HR guards)
                res = process_ppg_track(ppg_vec, fs_ppg, WINDOW_SIZE_SEC)
                if res is None:
                    continue
                
                # Append result row (matching original notebook column names)
                all_results.append({
                    # Window metadata
                    'Window_ID': window_id,
                    'Window_Start_s': t0,
                    'Window_Dur_s': WINDOW_SIZE_SEC,
                    'Label_Fraction': label_frac,
                    
                    # Participant metadata
                    'Subject_ID': participant_id,
                    'Activity_ID': current_label_id,
                    'Condition': ACTIVITY_MAP.get(current_label_id, {}).get('name', 'Unknown'),
                    'Age': demo['Age'],
                    'Gender': demo['Gender'],
                    'Height_cm': demo.get('Height_cm', np.nan),
                    'Weight_kg': demo.get('Weight_kg', np.nan),
                    'BMI': demo.get('Weight_kg', np.nan) / ((demo.get('Height_cm', np.nan) / 100) ** 2),
                    
                    # Track + motion context
                    'Track': track_name,
                    'ACC_RMS_g': acc_rms,
                    'ACC_SE': acc_se,
                    'Motion_Flag': int(motion_flag),
                    
                    # Physiology
                    'HR_ECG': hr_ecg,
                    'HR_PPG': res['hr'],
                    'ECG_BeatCount': ecg_beat_count,
                    'PPG_BeatCount': res['beat_count'],
                    
                    # Frequency + HRV (ECG as ground truth)
                    'LF': float(m_ecg['lf']),
                    'HF': float(m_ecg['hf']),
                    'RMSSD_ECG_ms': rmssd_ecg,
                    'ln(RMSSD)_ECG': ln_rmssd_ecg,
                    'Total_Power': total_power,
                    'ln(Total_Power)': ln_total_power
                })
            
        except Exception as e:
            if debug:
                print(f"Window {i} error: {e}")
            continue
    
    df = pd.DataFrame(all_results)
    if debug:
        print(f"{participant_id}: {len(df)} windows extracted (both tracks)")
    
    return df


def process_all_wesad(wesad_dir: Path, output_path: Optional[Path] = None,
                      debug: bool = True) -> pd.DataFrame:
    """
    Process all WESAD subjects.
    
    Args:
        wesad_dir: Path to WESAD data directory containing S* folders
        output_path: Optional path to save the output CSV
        debug: Print progress information
    
    Returns:
        Combined DataFrame for all subjects
    """
    from tqdm import tqdm
    
    pkl_files = sorted(list(wesad_dir.glob("S*/*.pkl")))
    
    if not pkl_files:
        print(f"No .pkl files found in {wesad_dir}")
        return pd.DataFrame()
    
    all_dfs = []
    
    for pkl_file in tqdm(pkl_files, desc="Processing WESAD"):
        df = process_wesad_subject(pkl_file, debug=debug)
        if len(df) > 0:
            all_dfs.append(df)
    
    if not all_dfs:
        return pd.DataFrame()
    
    combined_df = pd.concat(all_dfs, ignore_index=True)
    
    if output_path:
        combined_df.to_csv(output_path, index=False)
        print(f"Saved to {output_path}")
    
    return combined_df


if __name__ == "__main__":
    # Default paths - update these for your system
    WESAD_DIR = Path(r"D:\EFolder\HRHRV\Datasets\WESAD")
    OUTPUT_PATH = Path(__file__).parent.parent.parent / "data" / "processed" / "wesad_refined.csv"
    
    df = process_all_wesad(WESAD_DIR, OUTPUT_PATH)
    print(f"Total windows: {len(df)}")
    print(f"Subjects: {df['Subject_ID'].nunique()}")
