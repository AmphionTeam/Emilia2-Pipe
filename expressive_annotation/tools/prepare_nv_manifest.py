#!/usr/bin/env python3
"""Prepare an NVASR manifest with tar offsets for sequential reads."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def cmd_offsets(args) -> int:
    """Bake each row's tar_offset/tar_size in, optionally grouping rows by tar.

    Without the offsets every clip calls tarsource.load_index, whose cache is per
    process and per tar. Baking offsets once avoids repeated index loading.

    --sort-by-tar additionally groups the rows, which is what makes the loader's capped
    handle cache hit instead of reopening.
    """
    from emilia2_expressive.tarsource import _INDEX, load_index, resolve_tar, tar_dir

    root = Path(args.tar_dir).expanduser() if args.tar_dir else tar_dir()
    rows = [json.loads(line) for line in open(args.manifest)]
    print(f"  {len(rows)} row(s) from {args.manifest}", file=sys.stderr)

    # Group by tar first either way: keep one index in memory at a time.
    order = sorted(range(len(rows)), key=lambda i: rows[i].get("source_tar") or "")
    cur, idx, missing, had = None, {}, 0, 0
    for i in order:
        r = rows[i]
        tar = r.get("source_tar")
        if not tar or not r.get("source_member"):
            continue
        if r.get("tar_offset") is not None and r.get("tar_size") is not None:
            had += 1          # a long-audio segment manifest already carries these
            continue
        if tar != cur:
            _INDEX.clear()
            idx = load_index(resolve_tar(tar, root))
            cur = tar
        entry = idx.get(r["source_member"])
        if entry is None:
            missing += 1
        else:
            r["tar_offset"], r["tar_size"] = entry

    if args.sort_by_tar:
        # rel_start last so a long container's segments stay in time order inside the
        # group — they all share one tar_offset, and ordering them is what lets the
        # loader's capped handle cache hit for a whole container at a time.
        rows.sort(key=lambda r: (r.get("source_tar") or "", r.get("tar_offset") or 0,
                                 r.get("rel_start") or 0))
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows)} row(s)"
          + (f", {had} already had offsets" if had else "")
          + (f", {missing} without an index entry" if missing else "")
          + (" (grouped by tar)" if args.sort_by_tar else "")
          + f" -> {args.out}", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    op = argparse.ArgumentParser(description=__doc__)
    op.add_argument("--manifest", required=True)
    op.add_argument("--out", required=True)
    op.add_argument("--sort-by-tar", action="store_true",
                    help="also group rows by (tar, offset) for sequential reads")
    op.add_argument("--tar-dir", default="", help="corpus dir (EMILIA2_EXPRESSIVE_TAR_DIR)")
    return cmd_offsets(op.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
