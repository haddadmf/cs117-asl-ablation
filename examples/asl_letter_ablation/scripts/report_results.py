#!/usr/bin/env python3
"""Build the two-condition validation table from existing measured JSON."""
import argparse
import csv
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', type=Path, default=Path('results'))
    args = p.parse_args()
    files = [('Full frame (baseline)', 'baseline_val.json'),
             ('MediaPipe hand crop', 'crop_val.json')]
    rows = []
    for method, name in files:
        obj = json.loads((args.results / name).read_text())
        bgs = obj['by_background']
        rows.append({
            'Method': method,
            'Plain BG top-1 (%)': bgs.get('plain', {}).get('top1_accuracy_pct', 'N/A - not evaluated'),
            'Cluttered BG top-1 (%)': bgs.get('cluttered', {}).get('top1_accuracy_pct', 'N/A - not evaluated'),
            'Overall top-1 (%)': obj['top1_accuracy_pct'],
            'N': obj['images_evaluated'],
            'Hand detection failure (%)': obj['detection_failure_rate_pct'] if 'crop' in method.lower() else 'N/A',
        })
    output = args.results / 'main_table.csv'
    with output.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('Saved', output)

if __name__ == '__main__':
    main()
