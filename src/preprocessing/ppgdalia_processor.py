"""
PPG-DaLiA Dataset Preprocessor

Processes raw PPG-DaLiA .pkl files to extract HR and HRV metrics.
Based on the methodology from Old_Meta_Analysis_PPG-DaLiA.ipynb.

Key differences from WESAD:
- Uses pre-computed r_peaks from the dataset for ECG-derived HRV (ground truth)
- Has BMI, skin type, fitness level metadata
- Different activity labels (Sitting, Stairs, Cycling, etc.)
"""

import numpy as np
import pandas as pd
import pickle
import gc
from pathlib import Path
from typing import Optional, Dict
from scipy.signal import butter, filtfilt
from scipy.fft import rfft
from scipy.stats import entropy as shannon_entropy
from scipy import interpolate, signal
from scipy.integrate import trapezoid
import warnings

try:
    import heartpy as hp
except ImportError:
    hp = None
    print("Warning: heartpy not installed")

try:
    import padasip as pa
except ImportError:
    pa = None
    print("Warning: padasip not installed")


# PPG-DaLiA participant demographics (from Old_Meta_Analysis_PPG-DaLiA.ipynb)
PARTICIPANT_DEMOGRAPHICS = {
    'S1':  {'Age': 34, 'Gender': 'Male',   'Height': 182, 'Weight': 78, 'Skin': 3, 'Fitness': 6},
    'S2':  {'Age': 28, 'Gender': 'Male',   'Height': 189, 'Weight': 80, 'Skin': 3, 'Fitness': 5},
    'S3':  {'Age': 25, 'Gender': 'Male',   'Height': 170, 'Weight': 60, 'Skin': 3, 'Fitness': 5},
    'S4':  {'Age': 25, 'Gender': 'Male',   'Height': 168, 'Weight': 57, 'Skin': 4, 'Fitness': 5},
    'S5':  {'Age': 21, 'Gender': 'Female', 'Height': 180, 'Weight': 70, 'Skin': 3, 'Fitness': 4},
    'S6':  {'Age': 37, 'Gender': 'Female', 'Height': 176, 'Weight': 70, 'Skin': 3, 'Fitness': 1},
    'S7':  {'Age': 21, 'Gender': 'Female', 'Height': 168, 'Weight': 58, 'Skin': 3, 'Fitness': 2},
    'S8':  {'Age': 43, 'Gender': 'Male',   'Height': 179, 'Weight': 70, 'Skin': 3, 'Fitness': 5},
    'S9':  {'Age': 28, 'Gender': 'Female', 'Height': 167, 'Weight': 60, 'Skin': 4, 'Fitness': 5},
    'S10': {'Age': 55, 'Gender': 'Female', 'Height': 164, 'Weight': 56, 'Skin': 4, 'Fitness': 5},
    'S11': {'Age': 24, 'Gender': 'Female', 'Height': 168, 'Weight': 62, 'Skin': 3, 'Fitness': 5},
    'S12': {'Age': 43, 'Gender': 'Male',   'Height': 195, 'Weight': 105, 'Skin': 3, 'Fitness': 5},
    'S13': {'Age': 21, 'Gender': 'Female', 'Height': 170, 'Weight': 63, 'Skin': 3, 'Fitness': 6},
    'S14': {'Age': 26, 'Gender': 'Female', 'Height': 170, 'Weight': 67, 'Skin': 3, 'Fitness': 4},
    'S15': {'Age': 28, 'Gender': 'Male',   'Height': 183, 'Weight': 79, 'Skin': 2, 'Fitness': 5},
}

# Calculate BMI for each participant
for pid, demo in PARTICIPANT_DEMOGRAPHICS.items():
    demo['BMI'] = demo['Weight'] / ((demo['Height'] / 100) ** 2)

# Activity labels (from Old_Meta_Analysis_PPG-DaLiA.ipynb)
ACTIVITY_MAP = {
    0: 'Transient',
    1: 'Sitting',
    2: 'Stairs',
    3: 'Table_Soccer',
    4: 'Cycling',
    5: 'Driving',
    6: 'Lunch_Break',
    7: 'Walking',
    8: 'Working',
}

LABELS_OF_INTEREST = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # All activities

# Processing parameters (matching WESAD and original notebook)
WINDOW_SIZE_SEC = 120
STEP_SIZE_SEC = 30
MIN_BEATS_PER_MIN = 30
HR_MIN, HR_MAX = 35, 200
RMSSD_MAX_MS = 400
ACC_RMS_THR_G = 0.15
ACC_SE_THR = 4.0
PHYSIOLOGICAL_MAX_POWER = 50000
MIN_BEATS_HRV = 4  # Minimum RR intervals for stable HRV analysis
FS_ACT = 4  # Activity label sampling frequency


def spectral_entropy(x: np.ndarray, fs: float, eps: float = 1e-12) -> float:
    """Compute spectral entropy of signal (for motion detection)."""
    X = rfft(x - np.mean(x))
    psd = np.abs(X) ** 2
    psd = psd / (np.sum(psd) + eps)
    return float(shannon_entropy(psd + eps))


def butter_bandpass_filter(data: np.ndarray, lowcut: float, highcut: float,
                           fs: float, order: int = 3) -> np.ndarray:
    """Apply Butterworth bandpass filter."""
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = filtfilt(b, a, data)
    return y


def calculate_rr_intervals(r_peaks: np.ndarray, fs: float = 700) -> np.ndarray:
    """Calculate RR intervals in ms from R-peak indices."""
    return np.diff(r_peaks) * 1000 / fs


def filter_rr_intervals(rr_intervals_ms: np.ndarray, min_ms: float = 300, 
                        max_ms: float = 2000, diff_thresh: float = 20) -> np.ndarray:
    """
    Filter RR intervals for physiological plausibility.
    Returns boolean mask of valid intervals.
    """
    valid_range = (rr_intervals_ms >= min_ms) & (rr_intervals_ms <= max_ms)
    valid_diffs = np.ones_like(rr_intervals_ms, dtype=bool)
    if len(rr_intervals_ms) > 1:
        diffs_percent = np.abs(np.diff(rr_intervals_ms) / rr_intervals_ms[:-1] * 100)
        valid_diffs[1:] = diffs_percent < diff_thresh
    return valid_range & valid_diffs


def calculate_time_domain_hrv(rr_intervals_ms: np.ndarray) -> Dict:
    """Calculate time-domain HRV metrics (SDNN, RMSSD)."""
    sdnn = np.std(rr_intervals_ms)
    rmssd = np.sqrt(np.mean(np.diff(rr_intervals_ms)**2))
    return {"SDNN": sdnn, "RMSSD": rmssd}


def calculate_frequency_domain_hrv(rr_intervals_ms: np.ndarray, fs_resample: float = 4.0) -> Optional[Dict]:
    """
    Calculate frequency-domain HRV using Welch's method.
    Returns None if calculation fails.
    """
    rr_times_s = np.cumsum(rr_intervals_ms) / 1000.0
    if len(rr_times_s) < MIN_BEATS_HRV:
        return None
    
    try:
        f_interp = interpolate.interp1d(rr_times_s, rr_intervals_ms, kind="cubic", fill_value="extrapolate")
        t_uniform = np.arange(rr_times_s[0], rr_times_s[-1], 1.0/fs_resample)
        
        if len(t_uniform) < 16:
            return None
        
        rr_uniform = f_interp(t_uniform) - np.mean(f_interp(t_uniform))
        
        max_nperseg = 2**np.ceil(np.log2(len(rr_uniform) // 2)).astype(int) if len(rr_uniform) > 4 else 0
        nperseg = min(256, max_nperseg)
        if nperseg < 16:
            return None
        
        f, psd = signal.welch(rr_uniform, fs=fs_resample, nperseg=nperseg, nfft=2048)
        
        bands = {'VLF': (0.003, 0.04), 'LF': (0.04, 0.15), 'HF': (0.15, 0.40)}
        powers = {
            name: trapezoid(psd[(f >= low) & (f < high)], f[(f >= low) & (f < high)])
            for name, (low, high) in bands.items()
        }
        
        total_power = sum(powers.values())
        if total_power < 1e-6:
            return {**powers, "Total_Power": total_power, "LF_HF_ratio": np.nan}
        
        lf_hf_ratio = powers['LF'] / powers['HF'] if powers['HF'] > 1e-6 else np.nan
        return {**powers, "Total_Power": total_power, "LF_HF_ratio": lf_hf_ratio}
    
    except Exception:
        return None


def process_ppg_track(ppg_vec: np.ndarray, fs: float, window_sec: int) -> Optional[Dict]:
    """
    Process a PPG segment using HeartPy and return HR/beat count.
    This is used for BOTH unfiltered and filtered PPG tracks.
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


def process_ppgdalia_subject(pkl_path: Path, debug: bool = False) -> pd.DataFrame:
    """
    Process a single PPG-DaLiA subject's .pkl file.
    
    Uses pre-computed r_peaks for ECG ground truth (not HeartPy on raw ECG).
    Produces BOTH UNFILTERED and FILTERED_3DACC tracks like the original notebook.
    
    Args:
        pkl_path: Path to the subject's .pkl file
        debug: Print debug information
    
    Returns:
        DataFrame with extracted features for this subject (both tracks)
    """
    if hp is None:
        raise ImportError("heartpy is required")
    
    participant_id = pkl_path.stem.upper()
    
    if participant_id not in PARTICIPANT_DEMOGRAPHICS:
        # Try extracting just the subject id
        for key in PARTICIPANT_DEMOGRAPHICS:
            if key in participant_id:
                participant_id = key
                break
        else:
            if debug:
                print(f"Skipping {pkl_path.stem}: not in demographics")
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
    try:
        fs_ecg, fs_ppg, fs_acc = 700, 64, 32
        # ECG not actually used for HRV - we use pre-computed r_peaks
        ppg = np.asarray(data['signal']['wrist']['BVP']).flatten().astype(np.float32)
        acc_raw = np.asarray(data['signal']['wrist']['ACC']).astype(np.float32)
        activity_labels_raw = np.asarray(data['activity']).flatten()
        r_peaks_global = np.asarray(data['rpeaks']).flatten()  # Pre-computed R-peaks
    except KeyError as e:
        print(f"{participant_id}: Missing key {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"{participant_id}: Error extracting: {e}")
        return pd.DataFrame()
    
    del data
    gc.collect()
    
    if ppg.size == 0 or acc_raw.size == 0 or r_peaks_global.size == 0:
        print(f"{participant_id}: Missing PPG/ACC/r_peaks data")
        return pd.DataFrame()
    
    # Preprocess ACC (should be 3 columns)
    if acc_raw.ndim == 2 and acc_raw.shape[1] == 3:
        acc = acc_raw / 64.0  # E4 units
    else:
        print(f"{participant_id}: Bad ACC shape {acc_raw.shape}")
        return pd.DataFrame()
    
    win_ecg = int(WINDOW_SIZE_SEC * fs_ecg)
    step_ecg = int(STEP_SIZE_SEC * fs_ecg)
    win_ppg = int(WINDOW_SIZE_SEC * fs_ppg)
    win_acc = int(WINDOW_SIZE_SEC * fs_acc)
    
    # Use max of r_peaks to determine end point (ECG duration)
    max_ecg_sample = int(r_peaks_global[-1]) if len(r_peaks_global) > 0 else 0
    if max_ecg_sample < win_ecg:
        print(f"{participant_id}: Recording too short")
        return pd.DataFrame()
    
    all_results = []
    end_point = max_ecg_sample - win_ecg + 1
    
    for i in range(0, end_point, step_ecg):
        try:
            ecg_start, ecg_end = i, i + win_ecg
            t0_sec = i / fs_ecg
            ppg_start, ppg_end = int(t0_sec * fs_ppg), int(t0_sec * fs_ppg) + win_ppg
            acc_start, acc_end = int(t0_sec * fs_acc), int(t0_sec * fs_acc) + win_acc
            
            if ppg_end > len(ppg) or acc_end > len(acc):
                continue
            
            seg_ppg = ppg[ppg_start:ppg_end]
            seg_acc = acc[acc_start:acc_end]
            
            # -------- Activity Label (Dominant in Window) --------
            act_idx_start = int(t0_sec * FS_ACT)
            act_idx_end = int((t0_sec + WINDOW_SIZE_SEC) * FS_ACT)
            if act_idx_end > len(activity_labels_raw):
                act_idx_end = len(activity_labels_raw)
            if act_idx_start >= act_idx_end:
                continue
            
            seg_labels = activity_labels_raw[act_idx_start:act_idx_end]
            if seg_labels.size > 0:
                labels, counts = np.unique(seg_labels, return_counts=True)
                current_label_id = int(labels[np.argmax(counts)])
                label_frac = float(np.max(counts) / seg_labels.size)
            else:
                current_label_id, label_frac = -1, 0.0
            
            # -------- ACC features & motion flag --------
            acc_mag = np.linalg.norm(seg_acc, axis=1)
            acc_rms = float(np.sqrt(np.mean(acc_mag ** 2)))
            acc_se = spectral_entropy(acc_mag, fs_acc)
            motion_flag = (acc_rms > ACC_RMS_THR_G) or (acc_se > ACC_SE_THR)
            
            # -------- Signal Filtering --------
            filtered_ppg = butter_bandpass_filter(seg_ppg, 0.7, 3.5, fs_ppg)
            
            # -------- PPG tracks --------
            ppg_unfiltered = filtered_ppg.copy()  # Bandpass only
            
            # NLMS adaptive clean using 3D ACC (if padasip available)
            if pa is not None:
                acc_resampled = np.stack([
                    np.interp(np.linspace(0, 1, num=len(filtered_ppg)),
                              np.linspace(0, 1, num=len(seg_acc[:, j])),
                              seg_acc[:, j])
                    for j in range(3)
                ], axis=1).astype(np.float32)
                f = pa.filters.FilterNLMS(n=3, mu=0.1)
                y, e, w = f.run(d=filtered_ppg, x=acc_resampled)
                ppg_filtered = e.astype(np.float32)
            else:
                ppg_filtered = filtered_ppg.copy()
            
            # ========================================================
            # -------- ECG ground-truth HRV/HR (from pre-computed rpeaks) --------
            # ========================================================
            
            # Get pre-computed R-peaks that fall within this window
            r_peaks_in_window = r_peaks_global[(r_peaks_global >= ecg_start) & (r_peaks_global < ecg_end)]
            ecg_beat_count = int(len(r_peaks_in_window))
            
            # Calculate RR intervals (in ms)
            rr_intervals_raw_ms = calculate_rr_intervals(r_peaks_in_window, fs_ecg)
            
            # Filter RR intervals
            min_rr_ms = 60000.0 / HR_MAX
            max_rr_ms = 60000.0 / HR_MIN
            rr_filtered_bool = filter_rr_intervals(rr_intervals_raw_ms, 
                                                   min_ms=min_rr_ms, 
                                                   max_ms=max_rr_ms, 
                                                   diff_thresh=20)
            rr_filtered_ms = rr_intervals_raw_ms[rr_filtered_bool]
            
            # Check for minimum number of beats for stable HRV
            if len(rr_filtered_ms) < MIN_BEATS_HRV:
                continue
            
            # Calculate Time-Domain metrics
            time_params = calculate_time_domain_hrv(rr_filtered_ms)
            rmssd_ecg = time_params['RMSSD']
            hr_ecg = 60000.0 / np.mean(rr_filtered_ms)
            
            # Apply physiological checks
            if pd.isna(rmssd_ecg) or rmssd_ecg <= 0 or rmssd_ecg > RMSSD_MAX_MS:
                continue
            if pd.isna(hr_ecg) or hr_ecg < HR_MIN or hr_ecg > HR_MAX:
                continue
            
            # Calculate Frequency-Domain metrics
            freq_params = calculate_frequency_domain_hrv(rr_filtered_ms)
            if freq_params is None:
                continue
            
            total_power = float(freq_params['Total_Power'])
            if total_power <= 0 or not (0 < total_power < PHYSIOLOGICAL_MAX_POWER):
                continue
            
            vlf = float(freq_params['VLF'])
            lf = float(freq_params['LF'])
            hf = float(freq_params['HF'])
            
            ln_total_power = np.log(total_power)
            ln_rmssd_ecg = np.log(rmssd_ecg)
            
            # -------- PPG tracks dictionary --------
            ppg_tracks = {
                "UNFILTERED": ppg_unfiltered,
                "FILTERED_3DACC": ppg_filtered
            }
            
            # ========= Track loop (produce one row per track) =========
            for track_name, ppg_vec in ppg_tracks.items():
                window_id = f"{participant_id}_{int(t0_sec)}"
                
                # (A) Apply label-stability gate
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
                    'Window_Start_s': t0_sec,
                    'Window_Dur_s': WINDOW_SIZE_SEC,
                    'Label_Fraction': label_frac,
                    
                    # Participant metadata
                    'Subject_ID': participant_id,
                    'Activity_ID': current_label_id,
                    'Activity_Name': ACTIVITY_MAP.get(current_label_id, 'Unknown'),
                    'Age': demo['Age'],
                    'Gender': demo['Gender'],
                    'Height_cm': demo['Height'],
                    'Weight_kg': demo['Weight'],
                    'BMI': demo['BMI'],
                    'Skin_Type': demo['Skin'],
                    'Fitness_Level': demo['Fitness'],
                    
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
                    'VLF': vlf,
                    'LF': lf,
                    'HF': hf,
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


def process_all_ppgdalia(ppgdalia_dir: Path, output_path: Optional[Path] = None,
                         debug: bool = True) -> pd.DataFrame:
    """
    Process all PPG-DaLiA subjects.
    
    Args:
        ppgdalia_dir: Path to PPG-DaLiA data directory
        output_path: Optional path to save the output CSV
        debug: Print progress information
    
    Returns:
        Combined DataFrame for all subjects
    """
    from tqdm import tqdm
    
    # PPG-DaLiA has S*/S*.pkl structure
    pkl_files = sorted(list(ppgdalia_dir.glob("S*/*.pkl")))
    if not pkl_files:
        pkl_files = sorted(list(ppgdalia_dir.glob("*.pkl")))
    if not pkl_files:
        pkl_files = sorted(list(ppgdalia_dir.glob("**/*.pkl")))
    
    if not pkl_files:
        print(f"No .pkl files found in {ppgdalia_dir}")
        return pd.DataFrame()
    
    all_dfs = []
    
    for pkl_file in tqdm(pkl_files, desc="Processing PPG-DaLiA"):
        df = process_ppgdalia_subject(pkl_file, debug=debug)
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
    PPGDALIA_DIR = Path(r"D:\EFolder\HRHRV\Datasets\PPG-DaLiA\PPG_FieldStudy")
    OUTPUT_PATH = Path(__file__).parent.parent.parent / "data" / "processed" / "ppgdalia_refined.csv"
    
    df = process_all_ppgdalia(PPGDALIA_DIR, OUTPUT_PATH)
    print(f"Total windows: {len(df)}")
    print(f"Subjects: {df['Subject_ID'].nunique()}")
