#!/usr/bin/env python
"""
Script 03: Combine Datasets

Combines processed WESAD and PPG-DaLiA datasets into meta_dataset_combined.csv.

Usage:
    python scripts/03_combine_datasets.py
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocessing.combine_datasets import combine_datasets


def main():
    parser = argparse.ArgumentParser(description='Combine WESAD and PPG-DaLiA datasets')
    
    data_dir = Path(__file__).parent.parent / 'data'
    
    parser.add_argument('--wesad', '-w', type=str,
                        default=str(data_dir / 'processed' / 'wesad_refined.csv'),
                        help='Path to processed WESAD CSV')
    parser.add_argument('--ppgdalia', '-p', type=str,
                        default=str(data_dir / 'processed' / 'ppgdalia_refined.csv'),
                        help='Path to processed PPG-DaLiA CSV')
    parser.add_argument('--output', '-o', type=str,
                        default=str(data_dir / 'combined' / 'meta_dataset_combined.csv'),
                        help='Output combined CSV path')
    
    args = parser.parse_args()
    
    wesad_path = Path(args.wesad)
    ppgdalia_path = Path(args.ppgdalia)
    output_path = Path(args.output)
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("Combining datasets...")
    print(f"  WESAD: {wesad_path}")
    print(f"  PPG-DaLiA: {ppgdalia_path}")
    print(f"  Output: {output_path}")
    print("-" * 50)
    
    df = combine_datasets(wesad_path, ppgdalia_path, output_path)
    
    print("-" * 50)
    print(f"Complete!")


if __name__ == "__main__":
    main()
