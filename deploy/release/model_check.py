"""Exercise both the original readings and the optional pressure forecast on archived inputs."""
import base64
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
import numpy as np
from inference.real28 import Real28Bundle, Real28Service


def check(folder, rows):
    torch.set_num_threads(1)
    bundle = Real28Bundle(Path(folder))
    assert bundle.verify() and len(bundle.manifest['files']) == 14
    key = 'models/pressure_energized.npz'
    weight_sha = hashlib.sha256((Path(folder) / key).read_bytes()).hexdigest()
    assert weight_sha == bundle.manifest['files'][key]
    model = bundle.pressure_energized
    service = Real28Service(bundle)
    results = []
    for case in rows:
        row = np.asarray(case['features'], dtype='float32')
        t = case['timestamp']
        bundle.pressure_energized = None
        old = service.outputs_for_features(row, t, t, {}, t)
        bundle.pressure_energized = model
        new = service.outputs_for_features(row, t, t, {}, t)
        assert old.pop('pressure_energized_eta') is None
        eta = new.pop('pressure_energized_eta')
        old.pop('latency_ms')
        new.pop('latency_ms')
        assert old == new and new['alarm_by_type'] == case['alarms']
        assert math.isclose(new['rul_hours'], case['electrode'], abs_tol=1e-6)
        expected = case['pressure']
        assert eta['status'] == expected['status']
        if eta['status'] == 'research':
            assert math.isclose(eta['hours'], expected['hours'], abs_tol=1e-8, rel_tol=1e-8)
            assert eta['heldout_episodes'] == 6 and math.isclose(eta['event_mean_distance_hours'], expected['event_mean_distance_hours'])
        else:
            assert eta == {'status': 'insufficient_inputs'}
        results.append({'status': eta['status'], 'hours': eta.get('hours')})
    assert len(results) == 5 and sum(r['hours'] is not None for r in results) == 3
    return {'weight_sha256': weight_sha, 'verified_files': len(bundle.manifest['files']),
            'legacy_outputs_equal': True, 'cases': results}


if __name__ == '__main__':
    print(json.dumps(check(sys.argv[1], json.loads(base64.b64decode(sys.argv[2])))))
