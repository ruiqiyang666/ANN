"""Read PLC gun identity and counters without inferring a mechanical replacement instant.

All times are collector reception times. An identity change and a later counter reset
remain separate facts; resets alone never become gun replacements.
"""
import bisect
import json
import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

COUNTERS = ('Gun_Hours', 'Ingitions')  # spelling is the actual PLC tag
ASSOCIATION_MS = 4 * 3600_000


def gun_records(index, start_ms=None, end_ms=None, limit=20, zone='Asia/Shanghai'):
    limit = max(1, min(100, int(limit)))
    def stamp(ms):
        return datetime.fromtimestamp(ms / 1000, timezone.utc).astimezone(ZoneInfo(zone)).isoformat(timespec='milliseconds')

    def proof(row):
        return dict(history_id=row['history_id'], observed_at=stamp(row['received_ms']),
                    source_timestamp=None if row['source_ms'] is None else stamp(row['source_ms']),
                    quality=row['quality'], value=row['value'])

    with index.connect() as db:
        db.execute('BEGIN')
        watermark = db.execute('SELECT committed_history_id FROM ingest_cursor WHERE archive_key=?', (index.archive_key,)).fetchone()[0]
        tags = {r['name']: r['tag_id'] for r in db.execute('SELECT name,tag_id FROM tags')}
        history = {}
        for name in ('Gun_ID.DATA', *COUNTERS):
            history[name] = []
            if name not in tags:
                continue
            # The archive/id primary key otherwise makes SQLite scan millions of unrelated events.
            for row in db.execute('SELECT history_id,received_ms,source_ms,quality,value_json FROM raw_events INDEXED BY idx_raw_tag_received '
                                  'WHERE tag_id=? AND archive_key=? AND history_id<=? ORDER BY received_ms,history_id', (tags[name], index.archive_key, watermark)):
                row = dict(row)
                row['value'] = json.loads(row.pop('value_json'))
                history[name].append(row)

        changes, previous = [], None
        for row in history['Gun_ID.DATA']:
            value = row['value']
            if row['quality'] != 'good' or not isinstance(value, str) or not value.strip():
                continue
            value = value.strip()
            if previous is not None and value != previous:
                changes.append(dict(row, value=value, previous_gun_id=previous))
            previous = value

        resets = []
        for name in COUNTERS:
            prior = None
            for row in history[name]:
                v = row['value']
                if row['quality'] != 'good' or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                    prior = None
                    continue
                if prior is not None and v < prior['value'] and v <= (1 if name == 'Ingitions' else 1e-6):
                    # Counter values loaded with an identity switch are not a separate reset.
                    if not any(abs(row['received_ms'] - change['received_ms']) <= 2000 for change in changes):
                        resets.append(dict(field=name, before=prior['value'], after=v,
                                           observed_ms=row['received_ms'], observed_at=stamp(row['received_ms']),
                                           evidence=proof(row)))
                prior = row

        resets.sort(key=lambda r:(r['observed_ms'],r['field']))

        records, matched = [], set()
        for i, change in enumerate(changes):
            at = change['received_ms']
            until = changes[i+1]['received_ms'] if i+1 < len(changes) else None
            record = dict(kind='plc_identity_change', observed_ms=at, observed_at=stamp(at),
                          previous_gun_id=change['previous_gun_id'], gun_id=change['value'],
                          physical_replacement_at=None, evidence=proof(change), counters_at_change={},
                          counter_resets=[], first_powered_observation=None)
            for name in COUNTERS:
                rows = history[name]
                times = [r['received_ms'] for r in rows]
                p = bisect.bisect_left(times, at)
                before = rows[p-1] if p else None
                after = rows[p] if p < len(rows) and rows[p]['received_ms'] <= at+2000 else before
                def valid(row):
                    return (row is not None and row['quality']=='good' and isinstance(row['value'],(int,float))
                            and not isinstance(row['value'],bool) and math.isfinite(row['value']) and row['value']>=0)
                record['counters_at_change'][name] = dict(before=before['value'] if valid(before) else None,
                    after=after['value'] if valid(after) else None, evidence=proof(after) if valid(after) else None)
            for n, reset in enumerate(resets):
                if at < reset['observed_ms'] <= at+ASSOCIATION_MS and (until is None or reset['observed_ms'] < until):
                    record['counter_resets'].append(reset)
                    matched.add(n)
            if 'Current' in tags:
                row = db.execute('SELECT history_id,received_ms,source_ms,quality,value_json FROM raw_events INDEXED BY idx_raw_tag_received '
                    'WHERE tag_id=? AND archive_key=? AND history_id<=? AND received_ms>=? AND received_ms<? '
                    "AND quality='good' AND numeric_value>100 ORDER BY received_ms,history_id LIMIT 1",
                    (tags['Current'],index.archive_key,watermark,at,min(until,at+48*3600_000) if until is not None else at+48*3600_000)).fetchone()
                if row:
                    row=dict(row);row['value']=json.loads(row.pop('value_json'))
                    record['first_powered_observation']=dict(proof(row),field='Current',unit='A')
            records.append(record)

    def inside(row):
        return (start_ms is None or row['observed_ms'] >= start_ms) and (end_ms is None or row['observed_ms'] < end_ms)
    selected = [r for r in records if inside(r)]
    return dict(source='plc_history', zone=zone, time_basis='collector_received_at', index_watermark=watermark,
        available_tags=[name for name in ('Gun_ID.DATA',*COUNTERS) if name in tags],
        total_records=len(selected), records=list(reversed(selected))[:limit],
        unmatched_counter_resets=[r for i,r in reversed(list(enumerate(resets))) if i not in matched and inside(r)][:limit],
        method='枪号变化为直接记录；随后四小时内、下一次枪号变化前的计数归零/回落仅作关联证据。',
        caution='时间是采集机收到通知的时刻，不是已确认的机械更换完成时间。计数重置单独不证明换枪；Gun_Hours单位与复位条件待PLC定义核实。')
