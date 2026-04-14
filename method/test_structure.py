#!/usr/bin/env python3
"""Test structure extraction from JARVIS dataset."""
import sys
sys.path.insert(0, '/home/user')
sys.path.insert(0, '/home/user/local_pkgs')

import numpy as np

# Test data_loader import
from method.data_loader import load_jarvis_dataset, get_structure_from_row

df = load_jarvis_dataset()
print(f'Loaded {len(df)} entries')

# Try first 20 rows
success = 0
fail_reasons = {}
for idx, row in df.head(20).iterrows():
    s = get_structure_from_row(row.to_dict())
    if s is not None:
        success += 1
        if success == 1:
            print(f'First success: {s.composition}, {s.num_atoms} atoms, vol={s.volume:.2f}')
    else:
        reason = 'unknown'

print(f'Success rate: {success}/20')