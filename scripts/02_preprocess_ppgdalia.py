#!/usr/bin/env python
"""
Script 02: Preprocess PPG-DaLiA Dataset

This script processes raw PPG-DaLiA .pkl files and extracts HR/HRV metrics.

Usage:
    python scripts/02_preprocess_ppgdalia.py --input /path/to/PPG-DaLiA --output data/processed/ppgdalia_refined.csv
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.ppgdalia_processor import process_all_ppgdalia


def main():
    parser = argparse.ArgumentParser(description='Preprocess PPG-DaLiA dataset')
    parser.add_argument('--input', '-i', type=str,
                        default=r'D:\EFolder\HRHRV\Datasets\PPG-DaLiA\PPG_FieldStudy',
                        help='Path to PPG-DaLiA data directory')
    parser.add_argument('--output', '-o', type=str,
                        default=str(Path(__file__).parent.parent / 'data' / 'processed' / 'ppgdalia_refined.csv'),
                        help='Output CSV path')
    parser.add_argument('--debug', action='store_true', help='Print debug info')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing PPG-DaLiA from: {input_path}")
    print(f"Output to: {output_path}")
    print("-" * 50)
    
    df = process_all_ppgdalia(input_path, output_path, debug=args.debug)
    
    print("-" * 50)
    print(f"Complete!")
    print(f"   Total windows: {len(df)}")
    print(f"   Subjects: {df['Subject_ID'].nunique()}")
    print(f"   Output: {output_path}")


if __name__ == "__main__":
    main()
