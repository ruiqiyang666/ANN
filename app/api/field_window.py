"""Bounded display history collected on the server, independently of browser polling."""
import math
from datetime import datetime, timezone

from domain.real_contract import REAL_KEYS


class FieldWindow:
    def __init__(self):
        self.rows = {}
        self.last = None
        self.first = None

    def observe(self, sample, now):
        # These are observed collector snapshots, not model windows or fabricated interpolation.
        second = math.floor(now)
        if self.last is not None and second < self.last:
            self.rows.clear()
            self.first = None
        if self.first is None:
            self.first = second
        self.last = second
        values = {key: None for key in REAL_KEYS}
        if sample.get('connected'):
            for field in sample['values']:
                value = field.get('value')
                if (field['key'] in values and field.get('quality') == 'good'
                        and isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(value)):
                    values[field['key']] = value
        self.rows[second] = values
        self.rows = {key: row for key, row in self.rows.items() if second - 59 <= key <= second}
        rows = []
        for tick in range(max(self.first, second - 59), second + 1):
            rows.append(dict(self.rows.get(tick, {key: None for key in REAL_KEYS}),
                             timestamp=datetime.fromtimestamp(tick, timezone.utc).isoformat(), seq=tick))
        return dict(rows=rows, timestamp=rows[-1]['timestamp'], resolution_ms=1000)
