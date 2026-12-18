"""Audit data sebelum pelatihan."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import audit
from dataset import download_dataset

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir')
    parser.add_argument('--out_dir', default='outputs')
    args = parser.parse_args()
    audit(args.data_dir or download_dataset(), args.out_dir)
