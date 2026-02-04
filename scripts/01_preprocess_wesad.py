#!/usr/bin/env python
"""
Script 01: Preprocess WESAD Dataset

This script processes raw WESAD .pkl files and extracts HR/HRV metrics.

Usage:
    python scripts/01_preprocess_wesad.py --input /path/to/WESAD --output data/processed/wesad_refined.csv
    
    Or modify the paths in this script directly.
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.wesad_processor import process_all_wesad


def main():
    parser = argparse.ArgumentParser(description='Preprocess WESAD dataset')
    parser.add_argument('--input', '-i', type=str, 
                        default=r'D:\EFolder\HRHRV\Datasets\WESAD',
                        help='Path to WESAD data directory')
    parser.add_argument('--output', '-o', type=str,
                        default=str(Path(__file__).parent.parent / 'data' / 'processed' / 'wesad_refined.csv'),
                        help='Output CSV path')
    parser.add_argument('--debug', action='store_true', help='Print debug info')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    output_path = Path(args.output)
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing WESAD from: {input_path}")
    print(f"Output to: {output_path}")
    print("-" * 50)
    
    df = process_all_wesad(input_path, output_path, debug=args.debug)
    
    print("-" * 50)
    print(f"Complete!")
    print(f"   Total windows: {len(df)}")
    print(f"   Subjects: {df['Subject_ID'].nunique()}")
    print(f"   Output: {output_path}")


if __name__ == "__main__":
    main()
