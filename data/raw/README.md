# Raw Data Instructions

This directory should contain the raw datasets. Due to licensing, please download them directly from the sources below.

## WESAD Dataset

**Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/WESAD)

1. Download the WESAD dataset
2. Extract the contents to `data/raw/WESAD/`
3. The directory should contain folders S2-S17, each with:
   - `S*.pkl` - Main data file
   - `S*_E4_Data/` - Empatica E4 data
   - `S*_quest.csv` - Questionnaire responses
   - `S*_readme.txt` - Subject-specific notes

## PPG-DaLiA Dataset

**Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/PPG-DaLiA)

1. Download the PPG-DaLiA dataset
2. Extract the contents to `data/raw/PPG-DaLiA/`
3. The directory should contain folders S1-S15, each with:
   - `S*.pkl` - Main data file
   - `S*_E4/` - Empatica E4 data
   - `S*_activity.csv` - Activity labels
   - `S*_quest.csv` - Subject information

## Expected Directory Structure

```
data/raw/
├── WESAD/
│   ├── S2/
│   │   ├── S2.pkl
│   │   ├── S2_E4_Data/
│   │   └── ...
│   ├── S3/
│   └── ... (S2-S17, excluding S12)
└── PPG-DaLiA/
    ├── S1/
    │   ├── S1.pkl
    │   ├── S1_E4/
    │   └── ...
    ├── S2/
    └── ... (S1-S15)
```

## Citations

If you use these datasets, please cite the original papers:

**WESAD**:
```
Schmidt, P., Reiss, A., Duerichen, R., Marber, C., & Van Laerhoven, K. (2018). 
Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection. 
ICMI 2018.
```

**PPG-DaLiA**:
```
Reiss, A., Indlekofer, I., Schmidt, P., & Van Laerhoven, K. (2019). 
Deep PPG: Large-Scale Heart Rate Estimation with Convolutional Neural Networks. 
Sensors, 19(14), 3079.
```
