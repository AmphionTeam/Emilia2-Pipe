#!/usr/bin/env bash
# Nonverbal-vocalization annotation for a whole corpus, one command.
#
#   scripts/run_nv_pipeline.sh runs/short-all/final.jsonl runs/nv-all
#
# Four stages:
#   prep    bake tar offsets in and group by tar (segments for long audio)
#   nvasr   annotate every clip or segment, supervised across GPUs
#   final   fold annotations back onto the original records
#   stats   summarize NVASR labels
#
# Every stage is resumable and skipped when its output is already complete, so a rerun
# after any interruption picks up where it stopped. STAGES= runs a subset:
#
#   STAGES=nvasr ...                                              # inference only
#   DRY_RUN=1 ...                                                       # plan only
#
# **The NVASR pass is supervised**, because at corpus scale each of these happened:
#
#   * A worker dies. rc=137 may indicate an OOM kill, so the supervisor detects
#     failures and reports progress before retrying.
#   * A worker hangs. The corpus is on a shared filesystem; a worker stuck in a read
#     never exits and every GPU idles behind it. The watchdog kills a run whose output
#     has not grown for STALL_KILL seconds — growth in bytes via stat, which is free,
#     where counting rows rereads gigabytes.
#   * Two fleets on one work dir interleave writes into the same shard files. The flock
#     refuses the second start, and children inherit the fd, so it holds even if the
#     supervisor dies and leaves its fleet running.
#   * Killing the supervisor used to orphan the fleet, so each fleet runs in its own
#     process group and TERM/INT/EXIT forward a group kill.
#
# Restarts are conditional on progress: free when --resume skips finished ids, but
# restarting forever into the same wall is not. No new rows MAX_STALL times means a
# human should read the log.
#
# Outputs, all under <out-dir>:
#
#   nv-raw.jsonl                                  NVASR output for all clips
#   final.jsonl                                   **read this one**: your input rows with
#                                                 nv_tags / nv_counts / n_nv / nv_spans /
#                                                 nv_segments added
#   final-nv-only.jsonl                           the same rows, only those that carry an
#                                                 event — the subset worth training on
#
# Env: PY_NV, EMILIA2_EXPRESSIVE_NVBENCH_REPO, EMILIA2_EXPRESSIVE_NVASR_DIR, CORPUS/EMILIA2_EXPRESSIVE_TAR_DIR,
#      GPUS, BUSY_MIB, FORCE,
#      STAGES, DRY_RUN,
#      NV_PER_GPU (1) NV_DECODERS (32) NV_BATCH (8) LANGUAGE CARRY TIMESTAMPS
#      SEGMENT_SHARDS (12) PREPARE_WORKERS (8) METAINFO_DIR MAX_SECONDS,
#      MAX_DEATHS (10) MAX_STALL (3) COOLDOWN (60) PAUSE (10) STALL_KILL (1800)
#      WATCH_EVERY (15) HEARTBEAT_EVERY (300).
set -uo pipefail

ROOT="${EMILIA2_EXPRESSIVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ ! -d "$ROOT/tools" ] || [ ! -d "$ROOT/emilia2_expressive" ]; then
  echo "[fatal] $ROOT is not the repo root (no tools/ or emilia2_expressive/); set EMILIA2_EXPRESSIVE_ROOT" >&2
  exit 1
fi
cd "$ROOT" || exit 1

PY_NV=${PY_NV:-$(command -v python)}
export EMILIA2_EXPRESSIVE_NVBENCH_REPO="${EMILIA2_EXPRESSIVE_NVBENCH_REPO:-$ROOT/third_party/NV-Bench}"
export EMILIA2_EXPRESSIVE_NVASR_DIR="${EMILIA2_EXPRESSIVE_NVASR_DIR:-$ROOT/checkpoints/Multilingual-NVASR}"
CORPUS="${CORPUS:-}"
[ -d "$CORPUS" ] && export EMILIA2_EXPRESSIVE_TAR_DIR="${EMILIA2_EXPRESSIVE_TAR_DIR:-$CORPUS}"
# LONG=1 annotates Emilia2 `type=long` containers instead of short clips, and then the
# first argument is a tar glob (or a list, TARS_FROM) rather than a manifest. The unit
# has to be the segment, not the recording: containers can be long and NVASR
# is an utterance model. Each segment carries rel_start/rel_end and its
# container's tar member, so the passes slice out of the corpus tars and no disk is
# spent on separate files for every segment. The cost is that a container is decoded once per segment.
LONG=${LONG:-}
# VIEW=dialogue reads Emilia2 `type=dialogue` containers instead, the same three things
# changing as in the long-audio workflow: the metainfo lives in `dialog_dedup/`, the cut is
# told which container type to take, and each segment carries the speaker that said it.
# A dialogue turn is a segment with speaker information.
# merge_nv puts the tags on the voice as well as on the file.
VIEW=${VIEW:-long}
case "$VIEW" in
  long)     META_SUB=long;         EXTRA_CARRY="" ;;
  dialogue) META_SUB=dialog_dedup; EXTRA_CARRY=",speaker,turn" ;;
  *) echo "[fatal] VIEW=$VIEW; expected long or dialogue" >&2; exit 1 ;;
esac
PY_PREPARE=${PY_PREPARE:-$PY_NV}
METAINFO_DIR=${METAINFO_DIR:-none}
TARS_FROM=${TARS_FROM:-}
SEGMENTS_MODE=${SEGMENTS_MODE:-union}
MAX_SECONDS=${MAX_SECONDS:-300}
WINDOW_SECONDS=${WINDOW_SECONDS:-15}
MIN_SECONDS=${MIN_SECONDS:-0.5}
LANGUAGES=${LANGUAGES:-}
PREPARE_WORKERS=${PREPARE_WORKERS:-8}
SEGMENT_SHARDS=${SEGMENT_SHARDS:-12}

if [ -n "$LONG" ]; then
  # No prep: the segments stage already bakes tar_offset in and emits its rows grouped by
  # tar, so prep would only order them by offset *within* a tar — and it does that by
  # holding every row in memory at once, to
  # buy back seeks inside a file the loader keeps open anyway. Add it explicitly if you
  # ever want it.
  STAGES=${STAGES:-segments,nvasr,final,stats}
  # A short clip *is* the unit, so an NV row needs nothing to place it. A segment does:
  # without parent_id and rel_start/rel_end a tag cannot be put back on its recording's
  # timeline or grouped with its siblings, which is the whole point of annotating long
# audio.
  # ...and for a dialogue, `speaker`/`turn` as well: without the turn tag a laugh cannot
  # be put on the voice that made it, and merge_nv's per-speaker fold has nothing to key
  # on. It says so rather than emitting empty per-speaker fields, but the fix is here.
  CARRY=${CARRY:-txt,lang,duration,source_tar,source_member,parent_id,parent_duration,rel_start,rel_end,seg_source,wav_path,carrier_start_samples,carrier_end_samples,sample_rate$EXTRA_CARRY}
else
  STAGES=${STAGES:-prep,nvasr,final,stats}
  CARRY=${CARRY:-txt,lang,duration,source_tar,source_member,wav_path,carrier_start_samples,carrier_end_samples,sample_rate}
fi

# Size worker counts from peak inference memory, not idle model memory.
# Keep one NVASR worker per GPU to prevent OOM and incomplete batches.
NV_PER_GPU=${NV_PER_GPU:-1};       NV_DECODERS=${NV_DECODERS:-32}
NV_BATCH=${NV_BATCH:-8}            # Adjust for available GPU memory.
LANGUAGE=${LANGUAGE:-auto}
# CARRY's default is set per mode above — a long-audio row needs its timeline fields.
TIMESTAMPS=${TIMESTAMPS:-}         # off: the CTC aligner cannot batch, ~6x the cost
BUSY_MIB=${BUSY_MIB:-2000};  FORCE=${FORCE:-};      DRY_RUN=${DRY_RUN:-}
MAX_DEATHS=${MAX_DEATHS:-10}
MAX_STALL=${MAX_STALL:-3};   COOLDOWN=${COOLDOWN:-60};   PAUSE=${PAUSE:-10}
STALL_KILL=${STALL_KILL:-1800}; WATCH_EVERY=${WATCH_EVERY:-15}
HEARTBEAT_EVERY=${HEARTBEAT_EVERY:-300}

say() { printf '%s  %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "${LOG:-/dev/null}"; }
die() { printf '%s  [fatal] %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "${LOG:-/dev/null}" >&2; exit 1; }
want() { [[ ",$STAGES," == *",$1,"* ]]; }
rows() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
# printf "%.0f", and neither of the two obvious alternatives. Plain `print` switches to
# scientific notation for large values (OFMT is %.6g), so the result is a
# syntax error rather than a comparison; printf "%d" instead clamps at INT_MAX, so the
# value freezes at 2147483647. Either way the watchdog stops seeing growth and kills a
# healthy fleet every STALL_KILL seconds.
bytes() { stat -c %s "$@" 2>/dev/null | awk '{s+=$1} END{printf "%.0f", s+0}'; }

# ============================================================ one sharded fleet
# Re-entered as a child process group by supervise(); everything else comes from the
# environment it inherits.
fleet() {
  local manifest=$1 work=$2 prefix=nv per_gpu=$NV_PER_GPU
  mkdir -p "$work"
  LOG=$work/shards.log

  pick_gpus
  local nwork=$((NGPU * per_gpu))
  local total; total=$(rows "$manifest")
  say "nvasr: manifest=$manifest rows=$total gpus=$GPUS$AUTO ngpu=$NGPU per_gpu=$per_gpu workers=$nwork"

  # One worker: run it, and restart it as long as it is still writing rows. Every
  # restart is free because --resume drops the finished ids before loading the model.
  worker() {
    local gpu=$1 shard_i=$2 n out log deaths=0
    n=$(printf %02d "$shard_i")
    out=$work/$prefix$n.jsonl log=$work/$prefix$n.log
    while :; do
      local before after rc
      before=$(rows "$out")
      local ts=(); [ -n "$TIMESTAMPS" ] && ts=(--timestamps)
      CUDA_VISIBLE_DEVICES=$gpu HF_HUB_OFFLINE=1 \
        "$PY_NV" -m emilia2_expressive.cli.nv \
        --manifest "$manifest" --shard "$shard_i/$nwork" --out "$out" --resume \
        --done-from "$work/$prefix[0-9]*.jsonl" \
        --batch-size "$NV_BATCH" --workers "$NV_DECODERS" --device cuda:0 \
        --language "$LANGUAGE" --carry "$CARRY" \
        "${ts[@]}" >> "$log" 2>&1
      rc=$?
      after=$(rows "$out")
      [ "$rc" = 0 ] && { echo "[gpu $gpu] done at $after rows" >> "$log"; return 0; }
      deaths=$((deaths + 1))
      # rc 137 is SIGKILL; check system memory for a possible OOM kill.
      local why=""; [ "$rc" = 137 ] && why=" (SIGKILL — check free(1) for the OOM killer)"
      echo "[gpu $gpu] exited rc=$rc$why at $after rows (was $before); restart #$deaths" >> "$log"
      if [ "$after" = "$before" ]; then
        [ "$deaths" -ge "$MAX_DEATHS" ] && {
          echo "[gpu $gpu] giving up after $deaths restart(s) with no progress" >> "$log"
          return 1; }
        sleep 60
      else
        deaths=0
        sleep 10
      fi
    done
  }

  # One line every HEARTBEAT_EVERY with the counts that move. Counting rows rereads
  # every output file, which at corpus scale is GBs of the filesystem the decode threads
  # are already waiting on — so beat rarely rather than estimate. supervise() answers
  # "is it alive" from byte growth every WATCH_EVERY seconds anyway.
  heartbeat() {
    local last=0 now rate
    while :; do
      now=$(cat "$work"/$prefix[0-9]*.jsonl 2>/dev/null | wc -l)
      rate=$(( (now - last) / HEARTBEAT_EVERY ))
      printf '%s  rows=%s/%s (%s%%) %s clips/s gpu=%s\n' "$(date -u +%FT%TZ)" \
        "$now" "$total" "$(( total ? 100 * now / total : 0 ))" "$rate" \
        "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | paste -sd/)" \
        >> "$work/progress.log"
      last=$now
      sleep "$HEARTBEAT_EVERY"
    done
  }

  heartbeat & local hb=$!
  trap 'kill '"$hb"' 2>/dev/null' EXIT
  local i rc=0
  for ((i = 0; i < nwork; i++)); do worker "${GPU_LIST[$((i % NGPU))]}" "$i" & done
  say "nvasr: $nwork worker(s) on GPU(s) ${GPU_LIST[*]}; logs $work/${prefix}NN.log"
  local job
  for job in $(jobs -p); do [ "$job" = "$hb" ] || wait "$job" || rc=1; done
  kill "$hb" 2>/dev/null
  return "$rc"
}

# GPUS explicit, or every card idle enough to take one. Which cards to use is an input,
# not 0..n-1: this box runs training on the same GPUs, and a run that assumed the whole
# machine would land on top of it. Card count is not stable here either — it was 8, then
# 3, then 4 within one day — so the shard index comes from a card's position in the
# list, not its number, and the output files keep their names when the list changes.
AUTO=""
pick_gpus() {
  if [ -z "${GPUS:-}" ]; then
    GPUS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null |
           awk -F', *' -v b="$BUSY_MIB" '$2 <= b {printf "%s%s", (n++ ? "," : ""), $1}')
    [ -n "$GPUS" ] || die "every GPU is above ${BUSY_MIB} MiB; name cards with GPUS=... FORCE=1"
    AUTO=" (auto-selected)"
  else
    local want_g used busy=()
    IFS=, read -ra want_g <<< "$GPUS"
    for g in "${want_g[@]}"; do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null) \
        || die "no such GPU: $g"
      [ "${used:-0}" -gt "$BUSY_MIB" ] && busy+=("gpu$g=${used}MiB")
    done
    if [ ${#busy[@]} -gt 0 ]; then
      [ -n "$FORCE" ] || die "these cards are in use: ${busy[*]} — pick others, or FORCE=1"
      say "[warn] sharing busy card(s): ${busy[*]}"
    fi
  fi
  IFS=, read -ra GPU_LIST <<< "$GPUS"
  NGPU=${#GPU_LIST[@]}
}

# ---- internal re-entry: `$0 --fleet <manifest> <workdir>` is one fleet in its
# own process group, started by supervise() below. Not a public entry point.
if [ "${1:-}" = "--fleet" ]; then
  fleet "$2" "$3"
  exit $?
fi

# ============================================================ supervisor
# Keep a fleet alive across a multi-hour pass without turning a real fault into a crash
# loop. Returns 0 when the fleet completed, 1 when it stopped making progress.
supervise() {
  local manifest=$1 work=$2 prefix=nv
  mkdir -p "$work" || die "cannot create $work"

  exec 9>"$work/.supervise.lock"
  flock -n 9 || die "another supervisor (or its surviving fleet) holds $work/.supervise.lock"

  local CHILD=
  cleanup() {
    [ -n "$CHILD" ] || return 0
    kill -- -"$CHILD" 2>/dev/null && sleep 2
    kill -KILL -- -"$CHILD" 2>/dev/null
    CHILD=
  }
  trap cleanup EXIT
  trap 'say "stopped by SIGTERM"; exit 143' TERM
  trap 'say "stopped by SIGINT"; exit 130' INT

  # One attempt: start the fleet in its own group, watch it, reap it. 124 means the
  # watchdog killed a run that was alive but no longer writing.
  run_once() {
    setsid "$0" --fleet "$manifest" "$work" >> "$work/run.out" 2>&1 &
    CHILD=$!
    local quiet=0 last_b b rc
    last_b=$(bytes "$work"/$prefix[0-9]*.jsonl)
    while kill -0 "$CHILD" 2>/dev/null; do
      sleep "$WATCH_EVERY"
      b=$(bytes "$work"/$prefix[0-9]*.jsonl)
      if [ "$b" -gt "$last_b" ]; then last_b=$b quiet=0
      else quiet=$((quiet + WATCH_EVERY)); fi
      if [ "$STALL_KILL" -gt 0 ] && [ "$quiet" -ge "$STALL_KILL" ]; then
        say "nvasr: no output growth in ${quiet}s but still alive — killing it (hung worker?)"
        kill -- -"$CHILD" 2>/dev/null; sleep 5
        kill -KILL -- -"$CHILD" 2>/dev/null
        wait "$CHILD" 2>/dev/null
        CHILD=
        return 124
      fi
    done
    wait "$CHILD"; rc=$?
    CHILD=
    return "$rc"
  }

  local total attempt=0 stall=0 last now rc note
  total=$(rows "$manifest")
  last=$(cat "$work"/$prefix[0-9]*.jsonl 2>/dev/null | wc -l)
  say "nvasr: supervising as pid $$; $last/$total row(s) already done"
  while :; do
    attempt=$((attempt + 1))
    run_once; rc=$?
    now=$(cat "$work"/$prefix[0-9]*.jsonl 2>/dev/null | wc -l)
    if [ "$rc" = 0 ]; then
      say "nvasr: fleet exited 0 at $now/$total row(s) — pass complete"
      trap - EXIT; return 0
    fi
    note=""; [ "$rc" = 124 ] && note=" (watchdog kill)"
    if [ "$now" -gt "$last" ]; then
      stall=0
      say "nvasr: attempt $attempt rc=$rc$note after $((now - last)) new row(s); retry in ${PAUSE}s"
      sleep "$PAUSE"
    else
      stall=$((stall + 1))
      say "nvasr: attempt $attempt rc=$rc$note with no new rows ($stall/$MAX_STALL)"
      if [ "$stall" -ge "$MAX_STALL" ]; then
        say "nvasr: giving up after $stall attempt(s) with no progress. Tail of $work/run.out:"
        tail -20 "$work/run.out" | tee -a "$LOG"
        local lastlog; lastlog=$(ls -t "$work"/$prefix[0-9]*.log 2>/dev/null | head -1)
        [ -n "$lastlog" ] && { say "and of $lastlog:"; tail -20 "$lastlog" | tee -a "$LOG"; }
        trap - EXIT; return 1
      fi
      sleep $((COOLDOWN * stall))
    fi
    last=$now
  done
}

# ============================================================ the pipeline
MANIFEST=${1:?usage: run_nv_pipeline.sh <manifest.jsonl> <out-dir>}
OUT=${2:?usage: run_nv_pipeline.sh <manifest.jsonl> <out-dir>}
mkdir -p "$OUT" || exit 1
LOG="$OUT/pipeline.log"
# ---- preflight: check prerequisites before launching workers.
[ -x "$PY_NV" ] || die "interpreter missing: $PY_NV"
if [ -n "$LONG" ]; then
  # MANIFEST is a tar glob here, so it cannot be stat'd; the segments stage validates it.
  want segments || [ -s "$OUT/manifest.jsonl" ] \
    || die "LONG without the segments stage needs $OUT/manifest.jsonl from an earlier run"
  if want segments; then
    [ -x "$PY_PREPARE" ] || die "interpreter missing: PY_PREPARE=$PY_PREPARE"
    # Count the tars, do not just test the directory. A METAINFO_DIR that exists but is
    # nearly empty is the dangerous case: prepare_long falls back to each container's own
    # short view per tar, silently producing ids that no longer match the corpus.
    n_meta=$(ls "$METAINFO_DIR"/*.tar 2>/dev/null | wc -l)
    if [ "$n_meta" = 0 ] && [ "$METAINFO_DIR" != none ]; then
      die "METAINFO_DIR=$METAINFO_DIR holds no .tar — segmentation would fall back to
       each container's own short view. For VIEW=long that produces ids which no longer
       match the corpus; for VIEW=dialogue it produces **nothing at all**, because a
       dialogue sidecar's short view is empty and its turns exist only in the metainfo.
       Set METAINFO_DIR to the matching metainfo directory, or none to
       accept the fallback deliberately."
    fi
    say "segments: view=$VIEW METAINFO_DIR=$METAINFO_DIR has $n_meta metainfo tar(s)"
  fi
else
  [ -s "$MANIFEST" ] || die "empty or missing manifest: $MANIFEST"
fi
for v in NV_PER_GPU MAX_STALL COOLDOWN PAUSE STALL_KILL WATCH_EVERY \
         HEARTBEAT_EVERY MAX_DEATHS; do
  case ${!v} in '' | *[!0-9]*) die "$v='${!v}' is not a non-negative integer" ;; esac
done
[ "$WATCH_EVERY" -ge 1 ] || die "WATCH_EVERY must be >= 1"
if [ -n "$LONG" ] && [ ! -d "$CORPUS" ]; then
  say "[warn] CORPUS=$CORPUS is not a directory; long-recording tar input will fail"
fi
if want nvasr; then
  [ -f "$EMILIA2_EXPRESSIVE_NVBENCH_REPO/model.py" ] || die "no model.py under EMILIA2_EXPRESSIVE_NVBENCH_REPO=$EMILIA2_EXPRESSIVE_NVBENCH_REPO"
  [ -f "$EMILIA2_EXPRESSIVE_NVASR_DIR/model.pt" ]    || die "no model.pt under EMILIA2_EXPRESSIVE_NVASR_DIR=$EMILIA2_EXPRESSIVE_NVASR_DIR"
  "$PY_NV" -c "import funasr, torch; assert torch.cuda.is_available()" 2>>"$LOG" \
    || die "$PY_NV cannot import funasr+torch with CUDA — wrong environment? see $LOG"
fi
if [ -n "$DRY_RUN" ]; then
  pick_gpus
  say "DRY_RUN: ${LONG:+$VIEW }input=$MANIFEST out=$OUT stages=$STAGES metainfo=$METAINFO_DIR"
  say "DRY_RUN: gpus=$GPUS$AUTO -> $((NGPU * NV_PER_GPU)) nvasr worker(s)"
  exit 0
fi

# A recording manifest as input means "annotate these recordings" — the corpus's own
# long-audio output (runs/long-all/final.jsonl) is one row per recording, and scoping to
# it is what keeps the NV rows joinable to the annotations already there. It is also the
# record list the final stage folds the segments back into, so it is resolved here
# rather than inside the segments stage, which STAGES= may skip.
SCOPE=""
SCOPE_KEY=""                      # set to parent_id when the scope has no source_tar
if [ -n "$LONG" ]; then
  case "$MANIFEST" in *.jsonl) SCOPE="$MANIFEST" ;; esac
else
  SCOPE="$MANIFEST"
fi

# ---- segments (long only): name every segment, cut nothing
if [ -n "$LONG" ] && want segments; then
  SEGMANIFEST="$OUT/manifest.jsonl"
  if [ -s "$SEGMANIFEST" ]; then
    say "segments: $SEGMANIFEST already has $(rows "$SEGMANIFEST") row(s), keeping it"
  else
    # The join key is (source_tar, source_member), not the recording id: ids carry a _pN
    # part number that depends on how the container was split, so they drift with the
    # segmentation while the tar member does not.
    case "$MANIFEST" in
      *.jsonl)
        [ -s "$MANIFEST" ] || die "recording manifest is empty or missing: $MANIFEST"
        SCOPE="$MANIFEST"
        tarlist="$OUT/scope-tars.txt"
        "$PY_NV" - "$MANIFEST" "$CORPUS" > "$tarlist" <<'PY' || die "reading $MANIFEST failed"
import json, os, sys
seen = set()
for line in open(sys.argv[1]):
    t = json.loads(line).get("source_tar")
    if t and t not in seen:
        seen.add(t)
        print(t if os.path.isabs(t) else os.path.join(sys.argv[2], t))
PY
        if [ -s "$tarlist" ]; then
          say "segments: $MANIFEST names $(rows "$MANIFEST") recording(s) across $(rows "$tarlist") tar(s)"
        else
          # A scope that does not name its tars — runs/dialogue-all/final.jsonl is one,
          # its records are built field by field and used to drop the provenance. Fall
          # back to the id: read every tar the metainfo covers and keep the segments
          # whose parent_id the scope names. Same result, more tars opened. TARS_FROM
          # narrows it if you only want part of the corpus.
          SCOPE_KEY=parent_id
          comm -12 <(ls "$METAINFO_DIR"/*.tar 2>/dev/null | xargs -r -n1 basename | sort -u) \
                   <(ls "$CORPUS"/*.tar 2>/dev/null | xargs -r -n1 basename | sort -u) \
            | sed "s#^#$CORPUS/#" > "$tarlist"
          [ -s "$tarlist" ] || die "$MANIFEST names no source_tar, and no tar is covered by
       both METAINFO_DIR=$METAINFO_DIR and CORPUS=$CORPUS to fall back to."
          say "segments: $MANIFEST names $(rows "$MANIFEST") recording(s) but no source_tar;
       scoping by parent_id over the $(rows "$tarlist") tar(s) the metainfo covers"
        fi
        tars_args=(--tars-from "$tarlist")
        ;;
      *)
        tarlist="$OUT/scope-tars.txt"
        ls -1 $MANIFEST > "$tarlist" 2>/dev/null
        [ -s "$tarlist" ] || die "no tar matched $MANIFEST"
        ;;
    esac
    [ -n "$TARS_FROM" ] && cp "$TARS_FROM" "$tarlist"

    # prepare_long walks tars one at a time in the parent — reading each .idx and each
    # metainfo tar is sequential, and with --manifest-only there is no decoding left to
    # hide it behind. Shard the tar list so independent reads run concurrently.
    segwork="$OUT/segments-work"
    mkdir -p "$segwork"
    n_tars=$(rows "$tarlist")
    shards=$SEGMENT_SHARDS
    [ "$shards" -gt "$n_tars" ] && shards=$n_tars
    [ "$shards" -lt 1 ] && shards=1
    say "segments: naming segments from $n_tars tar(s) in $shards shard(s), no audio cut"
    rm -f "$segwork"/tars.* "$segwork"/manifest.*.jsonl
    split -n "l/$shards" -d -a 3 "$tarlist" "$segwork/tars."
    langs=(); [ -n "$LANGUAGES" ] && langs=(--languages "$LANGUAGES")
    meta=(); [ "$METAINFO_DIR" != none ] && meta=(--metainfo-dir "$METAINFO_DIR")
    seg_rc=0 seg_pids=()
    for part in "$segwork"/tars.*; do
      [ -s "$part" ] || continue
      n=${part##*.}
      "$PY_PREPARE" tools/prepare_long.py --tars-from "$part" "${meta[@]}" "${langs[@]}" \
        --out-dir "$segwork" --manifest "$segwork/manifest.$n.jsonl" --manifest-only \
        --container-types "$VIEW" \
        --segments "$SEGMENTS_MODE" --max-seconds "$MAX_SECONDS" \
        --window-seconds "$WINDOW_SECONDS" --min-seconds "$MIN_SECONDS" \
        --workers "$PREPARE_WORKERS" > "$segwork/seg.$n.log" 2>&1 &
      seg_pids+=($!)
    done
    # Wait on these pids, not `jobs -p`: that would also reap anything else this shell
    # has in the background and report its exit as a shard failure.
    for pid in "${seg_pids[@]}"; do wait "$pid" || seg_rc=1; done
    [ "$seg_rc" = 0 ] || die "a segments shard failed — see $segwork/seg.NNN.log"
    cat "$segwork"/manifest.*.jsonl > "$SEGMANIFEST"
    say "segments: $(rows "$SEGMANIFEST") segment(s) from $shards shard(s)"
    [ -s "$SEGMANIFEST" ] || die "segments stage produced no $SEGMANIFEST"
    if [ -n "$SCOPE" ]; then
      # A tar holds containers the scope does not name — other views, or recordings the
      # long run excluded. Drop their segments rather than annotate past the corpus.
      "$PY_NV" - "$SEGMANIFEST" "$SCOPE" "${SCOPE_KEY:-source}" <<'PY' 2>&1 | tee -a "$LOG" || die "scoping failed"
import json, os, sys
seg, scope, mode = sys.argv[1], sys.argv[2], sys.argv[3]
# (source_tar, source_member) is the join wherever the scope carries it: recording ids
# hold a _pN part number that moves with the segmentation, while the tar member does not.
# A scope built without that provenance joins on parent_id instead, which is stable for
# a container even though it is not for a part of one.
key = (lambda r: r.get("parent_id")) if mode == "parent_id" else \
      (lambda r: (r.get("source_tar"), r.get("source_member")))
scope_key = (lambda r: r.get("id")) if mode == "parent_id" else key
want = set()
for line in open(scope):
    want.add(scope_key(json.loads(line)))
kept = dropped = 0
seen = set()
tmp = seg + ".scoped"
with open(seg) as f, open(tmp, "w") as out:
    for line in f:
        r = json.loads(line)
        k = key(r)
        if k in want:
            out.write(line)
            kept += 1
            seen.add(k)
        else:
            dropped += 1
os.replace(tmp, seg)
missing = len(want) - len(seen)
print(f"  scoped to {scope}: kept {kept} segment(s) over {len(seen)} recording(s), "
      f"dropped {dropped} outside it")
if missing:
    print(f"  {missing} of the scope's {len(want)} recording(s) produced no segment. "
          f"Expected when the tar list is a subset of the corpus (TARS_FROM, or a glob); "
          f"if it was meant to be the whole corpus, check METAINFO_DIR — a container "
          f"whose short view is empty can only be segmented from the metainfo.")
PY
      [ -s "$SEGMANIFEST" ] || die "scoping left no segments; is $SCOPE from this corpus?"
    fi
  fi
  MANIFEST="$SEGMANIFEST"
elif [ -n "$LONG" ]; then
  MANIFEST="$OUT/manifest.jsonl"
fi

total=$(rows "$MANIFEST")
say "manifest=$MANIFEST rows=$total out=$OUT stages=$STAGES"

# ---- prep
NV_MANIFEST="$MANIFEST"
if want prep; then
  prepped="$OUT/manifest-tarorder.jsonl"
  if [ "$(rows "$prepped")" = "$total" ]; then
    say "prep: $prepped already has $total row(s), keeping it"
  else
    say "prep: baking tar offsets, grouping by tar -> $prepped"
    "$PY_NV" tools/prepare_nv_manifest.py --manifest "$MANIFEST" --out "$prepped" \
      --sort-by-tar --tar-dir "$CORPUS" 2>&1 | tee -a "$LOG" || die "prep failed"
  fi
  NV_MANIFEST="$prepped"
fi

# ---- nvasr
NV="$OUT/nv-raw.jsonl"
if want nvasr; then
  if [ "$(rows "$NV")" = "$total" ] && [ "$total" != 0 ]; then
    say "nvasr: $NV already has all $total row(s), keeping it"
  else
    supervise "$NV_MANIFEST" "$OUT/nv-work" \
      || die "nvasr stage stopped making progress — see $OUT/nv-work/nvNN.log"
    cat "$OUT"/nv-work/nv[0-9]*.jsonl > "$NV" || die "merging nv shards failed"
    if [ "$(rows "$NV")" != "$total" ]; then
      # A clip goes unwritten when its audio fails to decode *or* when its batch died —
      # a CUDA OOM leaves the whole batch pending, unretried. Report both causes.
      oom=$(grep -c 'batch of .* failed (OutOfMemoryError' "$OUT"/nv-work/nv[0-9]*.log 2>/dev/null \
            | awk -F: '{s+=$NF} END{printf "%.0f", s+0}')
      say "[warn] $NV has $(rows "$NV")/$total row(s); $oom batch(es) died of CUDA OOM" \
          "(lower NV_PER_GPU or NV_BATCH). Rerunning resumes into exactly the gap."
    fi
  fi
fi

# ---- final: one record per corpus row, the file everything downstream should read
# NVASR works per segment; the corpus record is a recording (long) or a clip
# (short). Merge directly from nv-raw.jsonl.
FINAL="$OUT/final.jsonl"
if want final; then
  if [ ! -s "$NV" ]; then
    say "[warn] final: no $NV yet, skipping"
  elif [ "$FINAL" -nt "$NV" ] && [ "$(rows "$FINAL")" = "$(rows "$SCOPE")" ] && [ "$(rows "$FINAL")" != 0 ]; then
    say "final: $FINAL already covers $(rows "$SCOPE") record(s), keeping it"
  else
    by=id; [ -n "$LONG" ] && by=parent_id
    records="$SCOPE"
    if [ -z "$records" ] || [ ! -s "$records" ]; then
      # A long run given a tar glob has no record list to fold into, so make one from
      # the segments themselves: a row per recording, carrying what the segments agree on.
      records="$OUT/records.jsonl"
      say "final: no record manifest given, deriving one from the segments"
      "$PY_NV" - "$OUT/manifest.jsonl" "$records" <<'PY' || die "deriving records failed"
import json, sys
seen = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    p = r.get("parent_id")
    if p and p not in seen:
        seen[p] = {"id": p, "source_tar": r.get("source_tar"),
                   "source_member": r.get("source_member"),
                   "file_seconds": r.get("parent_duration"), "lang": r.get("lang")}
with open(sys.argv[2], "w") as out:
    for row in seen.values():
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"  {len(seen)} recording(s)")
PY
    fi
    "$PY_NV" tools/merge_nv.py --records "$records" --nv "$NV" \
      --out "$FINAL" --out-tagged "$OUT/final-nv-only.jsonl" --by "$by" \
      ${MANIFEST:+--segments "$MANIFEST"} \
      2>&1 | tee -a "$LOG" || die "final stage failed"
  fi
fi

# ---- stats
if want stats; then
  say "stats:"
  "$PY_NV" - "$NV" <<'PY' 2>&1 | tee -a "$LOG"
import json, sys
from collections import Counter

n = tagged = 0
counts = Counter()
with open(sys.argv[1], encoding="utf-8") as source:
    for line in source:
        if not line.strip():
            continue
        tags = json.loads(line).get("nv_tags") or []
        n += 1
        tagged += bool(tags)
        counts.update(tags)
print(f"  rows annotated      {n}")
print(f"  rows tagged by ASR  {tagged}  ({tagged*100/max(n,1):.2f}%)")
for tag, count in counts.most_common():
    print(f"    {tag:<20} {count:>8}")
PY
fi

say "done -> $OUT"
