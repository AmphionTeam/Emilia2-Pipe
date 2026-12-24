# Data annotation

Data annotation runs in two passes, each in its own environment:

| Pass | Entry | Does |
|---|---|---|
| Phase 1 | `main.py` | Standardizes audio, separates vocals, diarizes speakers, detects speech and scores quality. Writes one audio carrier plus short, long and dialogue manifests per recording. |
| Phase 2 (ASR) | `transcribe.py` | Transcribes those manifests. The entry point schedules work; the `transcription/` package holds the short, long and dialogue tracks, carrier audio I/O and work discovery. |

Both passes skip recordings that are already complete. Run them through
`scripts/run_data_annotation.py` from the repository root. For a corpus that
ships as metadata plus tar files, use `run_pipeline_multi.py`, which needs
explicit metadata, output and config arguments.

Synthetic-speech detection is optional. With `stages.deepfake` set to `null`,
the default, `is_fake` and `deepfake_score` stay unset and the fake-related
filters are skipped. An unset value means the segment was not evaluated.

For folder input, Phase 1 writes all recordings under `<input>_processed/`,
including files from nested directories. Nested IDs are stable hashes of the
relative input path; ordinary top-level files retain their stems. Duplicate IDs
are rejected. Workers partition the sorted input list before skipping completed
recordings, so use the same input tree and global size on every worker.

## Separator checkpoint

The separator uses MelBand Roformer Kim FT3 by unwa,
`mel_band_roformer_kim_ft3_unwa.ckpt` (913,090,472 bytes). audio-separator
downloads it on the first run, but you can also fetch it yourself.

### Where it is hosted

| Source | File name |
|---|---|
| [audio-separator `model-configs` release](https://github.com/nomadkaraoke/python-audio-separator/releases/tag/model-configs) | `mel_band_roformer_kim_ft3_unwa.ckpt` |
| [Hugging Face, `pcunwa/Kim-Mel-Band-Roformer-FT`](https://huggingface.co/pcunwa/Kim-Mel-Band-Roformer-FT) | `kimmel_unwa_ft3_prev.ckpt` |

Both are the same checkpoint. It is not in the `TRvlvr/model_repo` release,
although audio-separator 0.44.2 tries that URL first. The 404 there is expected,
and the library then falls back to its own release.

### Download it manually

Do this if the automatic download fails, and before any multi-GPU run or run
without internet access. From the repository root:

```bash
export AUDIO_SEPARATOR_MODEL_DIR="$PWD/checkpoints/audio-separator"
mkdir -p "$AUDIO_SEPARATOR_MODEL_DIR"
release=https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs

# Checkpoint. Rerun this command to resume an interrupted download.
curl -fL -C - --retry 10 \
  -o "$AUDIO_SEPARATOR_MODEL_DIR/mel_band_roformer_kim_ft3_unwa.ckpt" \
  "$release/mel_band_roformer_kim_ft3_unwa.ckpt"

# Model config and the model list, which audio-separator also needs.
curl -fL -o "$AUDIO_SEPARATOR_MODEL_DIR/config_mel_band_roformer_kim_ft_unwa.yaml" \
  "$release/config_mel_band_roformer_kim_ft_unwa.yaml"
curl -fL -o "$AUDIO_SEPARATOR_MODEL_DIR/download_checks.json" \
  https://raw.githubusercontent.com/TRvlvr/application_data/main/filelists/download_checks.json
```

Check the result with `sha256sum`, or `shasum -a 256` on macOS. Hugging Face
lists this SHA-256 for the checkpoint:

```text
1b10db0095c42576a32aeb3a1c8054af9dea0333e1c38477091d78316a007e52
```

Keep `AUDIO_SEPARATOR_MODEL_DIR` set in the shell that runs the pipeline. You
can instead set `stages.separator.params.model_file_dir` in `config.json` to the
same directory. Use an absolute path there, because `~` is not expanded. If both
are set, the environment variable wins.

If you download from Hugging Face, rename the checkpoint to
`mel_band_roformer_kim_ft3_unwa.ckpt` and still use the YAML file from the
GitHub release. The Hugging Face YAML has different `dim_t` values, which change
the inference chunk length.

### If loading fails after an interrupted download

audio-separator 0.44.2 does not resume downloads, and it skips any file that
already exists, even an incomplete one. Delete the partial `.ckpt`, or resume it
with the command above. The same problem can occur when several GPU workers start
without the checkpoint: one worker may load a file that another is still
downloading.
