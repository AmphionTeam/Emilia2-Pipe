"""CPU-only regressions for discovery, orchestration and recording-level outputs."""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ('scripts', 'data_annotation', 'expressive_annotation')]

import export_data_manifest as bridge
import merge_results
from emilia2_expressive.cli import caption
from fold_tracks import folded
from transcription.discovery import _scan_partials
from transcription.long_track import _split_long_into_runs
from utils.tool import get_audio_files, recording_id


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize('count,workers', [(103, 8), (3, 8), (8, 1)])
def test_shards_cover_all_inputs_and_resume_stably(tmp_path, count, workers):
    root = tmp_path / 'audio'
    root.mkdir()
    for i in range(count):
        (root / f'{i:03d}.wav').touch()

    def partitions():
        return [get_audio_files(root, global_size=workers, local_index=i) for i in range(workers)]

    before = partitions()
    files = [item for batch in before for item in batch]
    assert len(files) == len(set(files)) == count
    assert max(map(len, before)) - min(map(len, before)) <= 1
    completed = files[0]
    sid = Path(completed).stem
    dest = tmp_path / 'audio_processed' / sid
    dest.mkdir(parents=True)
    (dest / f'{sid}.json').write_text('[]')
    assert partitions() == [[p for p in batch if p != completed] for batch in before]


def test_nested_recordings_are_distinct_and_discoverable(tmp_path):
    root = tmp_path / 'audio'
    processed = tmp_path / 'audio_processed'
    for folder in ('a', 'b/deep', ''):
        directory = root / folder
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'same.wav').touch()
    sources = get_audio_files(root)
    ids = [recording_id(Path(p), root) for p in sources]
    assert len(set(ids)) == 3 and 'same' in ids
    for sid in ids:
        dest = processed / sid
        dest.mkdir(parents=True)
        (dest / f'{sid}.partial.json').write_text('[]')
    assert len(_scan_partials(str(processed))) == 3
    with pytest.raises(ValueError, match='global_size'):
        get_audio_files(root, global_size=2, local_index=2)


def test_split_longs_have_unique_parent_and_member_ids(tmp_path):
    directory = tmp_path / 'record'
    directory.mkdir()
    (directory / 'audio.m4a').touch()
    meta = dict(index='L0000', start=0, end=90, carrier_path='audio.m4a',
                sample_rate=16000, carrier_start_samples=0, carrier_end_samples=1440000,
                speaker='A')
    members = [dict(index=str(i), start=i * 10, end=i * 10 + 10, speaker='A') for i in range(9)]
    rows = _split_long_into_runs(meta, str(directory), members, [],
                                 [('hello', 'en') if i != 4 else None for i in range(9)],
                                 None, logging.getLogger())
    assert [r['index'] for r in rows] == ['L0000_p0', 'L0000_p1']
    (directory / 'record.long.json').write_text(json.dumps(rows))
    output = tmp_path / 'manifest.jsonl'
    assert bridge.export(tmp_path, output, ['long']) == 8
    units = read_rows(output)
    assert len({r['id'] for r in units}) == 8
    assert len({r['parent_id'] for r in units}) == 2
    assert units[4]['rel_start'] == 0 and units[4]['carrier_start_samples'] == 800000


def test_launchers_preserve_interpreter_symlinks(tmp_path):
    python = tmp_path / 'venv' / 'bin' / 'python'
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    for name, args, expected in [
        ('run_data_annotation', ['--input', str(tmp_path), '--phase1-python', str(python),
                                 '--asr-python', str(python)], 2),
        ('run_expressive_annotation', ['--manifest', str(ROOT / 'examples/manifest.example.jsonl'),
                                       '--out-dir', str(tmp_path), '--tags-python', str(python),
                                       '--caption-python', str(python), '--nv-python', str(python)], 3),
        ('run_all', ['--input', str(tmp_path), '--out-dir', str(tmp_path),
                     '--phase1-python', str(python), '--nv-python', str(python),
                     '--tracks', 'short,long,dialogue'], 2),
    ]:
        result = subprocess.run([sys.executable, str(ROOT / 'scripts' / f'{name}.py'),
                                 *args, '--dry-run'], check=True, capture_output=True, text=True)
        assert result.stdout.count(str(python)) == expected
        if name == 'run_all':
            assert '--fold-tracks' in result.stdout


@pytest.mark.parametrize('value', [None, '', '  ', 1])
def test_incomplete_caption_cannot_replace_final(tmp_path, value):
    manifest, annot, final = [tmp_path / n for n in ('manifest', 'annot', 'final')]
    write_rows(manifest, [{'id': 'a'}, {'id': 'b'}])
    write_rows(annot, [{'id': 'a', 'caption': 'valid'}, {'id': 'b', 'caption': value}])
    final.write_text('previous')
    with pytest.raises(ValueError, match='missing caption: b'):
        merge_results.merge(manifest, final, annot, require_caption=True)
    assert final.read_text() == 'previous'
    assert merge_results.merge(manifest, final, annot) == 2
    assert set(caption._done_captions(str(annot))) == {'a'}


def test_failed_caption_is_retryable(tmp_path, monkeypatch):
    annot = tmp_path / 'annot.jsonl'
    write_rows(annot, [{'id': 'a', 'txt': 'hello', 'lang': 'en'}])
    original = annot.read_bytes()

    class FakeCaptioner:
        chunk_size = 1
        text = ' '

        def load(self):
            pass

        def generate(self, items):
            return [self.text for _ in items]

    model = FakeCaptioner()
    monkeypatch.setattr(caption, 'build_captioner', lambda *a, **kw: model)
    args = ['--annot', str(annot), '--no-audio']
    assert caption.main(args) == 1
    assert annot.read_bytes() == original
    model.text = 'A calm voice.'
    assert caption.main(args) == 0
    assert read_rows(annot)[0]['caption'] == model.text


def test_three_tracks_fold_with_relative_spans_and_separate_speakers(tmp_path):
    directory = tmp_path / 'rec'
    directory.mkdir()
    (directory / 'audio.m4a').touch()
    shared = dict(start=10, end=50, sample_rate=16000, carrier_path='audio.m4a',
                  carrier_start_samples=160000, carrier_end_samples=800000)
    units = [dict(start=10, end=30, text='hello', language='en', speaker='a'),
             dict(start=30, end=50, text='world', language='en', speaker='b')]
    records = {
        'short': dict(shared, index='001', text='hello'),
        'long': dict(shared, index='L0000', speaker='a',
                     members=[dict(unit, speaker='a') for unit in units]),
        'dialogue': dict(shared, index='D0000', speaker_map={'a': 'S1', 'b': 'S2'},
                         turns=[dict(unit, tag=f'S{i+1}') for i, unit in enumerate(units)]),
    }
    for track, row in records.items():
        (directory / ('rec' + bridge.SUFFIX[track])).write_text(json.dumps([row]))
    manifest = tmp_path / 'input.jsonl'
    assert bridge.export(tmp_path, manifest, list(records)) == 5
    source = read_rows(manifest)
    annotations, nv, segments = [tmp_path / n for n in ('tags', 'nv', 'segments')]
    write_rows(annotations, [dict(id=r['id'], gender='male' if r.get('speaker') == 'b' else 'female',
                                  speed_cps=20 if r['start'] == 30 else 10, dur_s=r['duration'])
                             for r in reversed(source)])
    write_rows(nv, [dict(id=r['id'], nv_tags=['Cough'] if r['start'] == 30 else [],
                         nv_text='[Cough] world' if r['start'] == 30 else 'hello') for r in source])
    assert merge_results.merge(manifest, segments, annotations, nv) == 5
    short, long, dialogue = folded(segments, tags=True, nv=True, emotions={}, tau=None)
    assert short['id'] == 'rec_001' and short['txt'] == 'hello'
    assert long['id'] == 'rec_L0000' and long['n_segments'] == 2
    assert long['txt'] == 'hello world' and long['nv_txt'] == 'hello [Cough] world'
    assert long['nv_spans'][0]['start'] == 20
    assert long['carrier_start_samples'] == 160000 and long['carrier_end_samples'] == 800000
    assert len(long['speed_spans']) == 2
    assert dialogue['txt'] == '[S1] hello [S2] world'
    assert dialogue['nv_txt'] == '[S1] hello [S2] [Cough] world'
    assert dialogue['speakers']['S1']['gender'] == 'female'
    assert dialogue['speakers']['S2']['gender'] == 'male'
    assert dialogue['speakers']['S1']['n_nv'] == 0
    assert dialogue['speakers']['S2']['nv_counts'] == {'Cough': 1}
    assert dialogue['nv_spans'][0]['speaker'] == 'S2'
    assert dialogue['n_speakers'] == 2
