"""Replay the four stored Booth2 models on a single dataset cycle (no target input)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'V7.3' / '01_代码'))
import test73 as latest
import guard72
import predict7
import monitor

def replay(cycle):
    v = latest.v
    if cycle not in v.TRAIN + v.VAL + v.TEST:
        raise ValueError('Choose a cycle listed in dataset/cycles.csv')
    cfg = json.loads((v.W / 'selected.json').read_text('utf8'))
    for path, expected in cfg['hashes'].items():
        if hashlib.sha256((v.ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError('V7 file mismatch: ' + path)
    x, products = predict7.files(v.DATA / cycle)
    original = predict7.run(x, products, cfg)
    revised = monitor.run71(x, products)
    a, anchors = latest.load(cycle)
    if not anchors.timestamp.equals(x.timestamp):
        raise ValueError('Anchor mismatch')
    w = guard72.W
    key = json.loads((w / 'local.json').read_text())['local']
    rate = json.loads((w / 'limit.json').read_text())['up_per_min']
    raw = guard72.infer(joblib.load(w / (key + '.joblib')), a, x)
    q72, _, h72 = guard72.guard(x, raw, rate)
    q73, h73, _ = latest.infer73(latest.restore(), latest.features(a, x), x)
    result = original[['cycle_id','timestamp','segment_id']].copy()
    for name, q, h in [('v7',original.voltage_work_min,original.voltage_confirmed),
                       ('v71',revised.voltage_work_min,revised.voltage_confirmed),
                       ('v72',q72,h72),('v73',q73,h73)]:
        result[name + '_voltage_min'] = q
        result[name + '_confirmed'] = h
    result['feed_min'] = original.feed_work_min
    result['feed_confirmed'] = original.feed_confirmed
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cycle')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    frame = replay(args.cycle)
    if args.out:
        frame.to_csv(args.out, index=False, mode='x', encoding='utf-8-sig')
    print(frame.tail(1).to_string(index=False))