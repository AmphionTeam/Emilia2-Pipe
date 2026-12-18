#!/usr/bin/env python3
"""Fold the bridge's contiguous member/turn rows into recording-level results."""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'expressive_annotation'))

from emilia2_expressive.aggregate import aggregate, seconds, weighted_vote
from emilia2_expressive.jsonl import read_jsonl, write_jsonl_atomic, index_by_id
from tools.merge_nv import fold_nv, stitch


def fold_parent(rows: list[dict], *, tags: bool, nv: bool, tau: float | None) -> dict:
    rows.sort(key=lambda r: r['rel_start'])
    first = rows[0]
    dialogue = first['source_track'] == 'dialogue'
    record = {k: first[k] for k in ('source_track', 'source_recording_id', 'source_index',
                                   'wav_path', 'sample_rate')}
    record.update(id=first['parent_id'], start=first['parent_start'], end=first['parent_end'],
                  duration=first['parent_duration'], n_segments=len(rows),
                  carrier_start_samples=first['parent_carrier_start_samples'],
                  carrier_end_samples=first['parent_carrier_end_samples'],
                  lang=weighted_vote(rows, 'lang')[0])
    skeleton = [(r['rel_start'], r.get('turn'), r.get('txt') or '', r['id']) for r in rows]
    record['txt'] = stitch(skeleton, {}, mark=dialogue)
    if dialogue:
        voices = defaultdict(list)
        for row in rows:
            voices[row['turn']].append(row)
        speakers = {}
        for turn, members in voices.items():
            if len({m['speaker'] for m in members}) != 1:
                raise ValueError(f'inconsistent speaker for {turn} in {first["parent_id"]}')
            voice = {'speaker': members[0]['speaker'], 'n_segments': len(members),
                     'txt': ' '.join(m['txt'] for m in members if m.get('txt'))}
            if tags:
                voice.update(aggregate(members, tau=tau))
            speakers[turn] = voice
        speech = sum(seconds(r) for r in rows)
        record.update(speakers=speakers, n_speakers=len(speakers),
                      file_seconds=first['parent_duration'], speech_seconds=round(speech, 3),
                      speech_ratio=round(speech / first['parent_duration'], 3))
    else:
        record['speaker'] = first.get('speaker')
        if tags:
            record.update(aggregate(rows, tau=tau))
    if nv:
        fold_nv(record, rows, skeleton)
    return record


def folded(path: Path, *, tags: bool, nv: bool, emotions: dict, tau: float | None):
    # merge_results restores manifest order, so only one parent is held at a time.
    seen = set()
    def key(row):
        return row['source_track'], row.get('parent_id') or row['id']

    for (track, ident), group in groupby(read_jsonl(path, required=('id',)), key):
        if ident in seen:
            raise ValueError(f'duplicate or non-contiguous recording: {ident}')
        seen.add(ident)
        rows = list(group)
        if track == 'short':
            yield rows[0]
            continue
        if track not in ('long', 'dialogue'):
            raise ValueError(f'unknown source track: {track}')
        for row in rows:
            scores = emotions.get(row['id'], {}).get('scores')
            if scores:
                row['emotion_scores'] = scores
        yield fold_parent(rows, tags=tags, nv=nv, tau=tau)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--segments', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tags', action='store_true')
    parser.add_argument('--nv', action='store_true')
    parser.add_argument('--emotion-jsonl', type=Path)
    parser.add_argument('--emotion-tau', type=float)
    args = parser.parse_args()
    emotions = index_by_id(args.emotion_jsonl) if args.emotion_jsonl else {}
    count = write_jsonl_atomic(args.out, folded(args.segments, tags=args.tags, nv=args.nv,
                                               emotions=emotions, tau=args.emotion_tau))
    print(f'{count} records -> {args.out}')


if __name__ == '__main__':
    main()
