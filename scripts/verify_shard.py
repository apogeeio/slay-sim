"""Verify integrity, frame parsing, and logit argmax consistency of a STS2T001 .bin.zst shard."""
from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

from spire.proto import parse_frame

SHARD_MAGIC = b"STS2T001"
_U32 = struct.Struct("<I")
_STEP_HDR = struct.Struct("<IiifffhhBI")


def read_exact(stream: io.BufferedReader | Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def verify_shard(path: Path, *, sample_limit: int = 0) -> dict[str, Any]:
    """Decompress shard and verify every step parses cleanly and argmax(logits) == action_idx."""
    dctx = zstd.ZstdDecompressor()
    episodes = 0
    steps = 0
    parse_errors = 0
    argmax_mismatches = 0
    nonfinite_values = 0
    first_meta: dict[str, Any] | None = None
    header: dict[str, Any] = {}

    with open(path, "rb") as raw_fp, dctx.stream_reader(raw_fp) as zr:
        magic = read_exact(zr, len(SHARD_MAGIC))
        if magic != SHARD_MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}, expected {SHARD_MAGIC!r}")
        (hdr_len,) = _U32.unpack(read_exact(zr, _U32.size))
        header = json.loads(read_exact(zr, hdr_len).decode("utf-8"))

        while True:
            b = zr.read(_U32.size)
            if not b:
                break
            if len(b) < _U32.size:
                b += read_exact(zr, _U32.size - len(b))
            (meta_len,) = _U32.unpack(b)
            meta = json.loads(read_exact(zr, meta_len).decode("utf-8"))
            if first_meta is None:
                first_meta = meta
            (n_steps,) = _U32.unpack(read_exact(zr, _U32.size))
            episodes += 1

            for _ in range(n_steps):
                (flen, act, n_actions, val, pwin, ent, _fl, _ac, _kd, llen) = _STEP_HDR.unpack(
                    read_exact(zr, _STEP_HDR.size)
                )
                raw_frame = read_exact(zr, flen)
                lbytes = read_exact(zr, llen)
                steps += 1
                if sample_limit > 0 and steps > sample_limit:
                    continue

                try:
                    fr = parse_frame(raw_frame, verify_hashes=False)
                    if fr.n_actions != n_actions:
                        parse_errors += 1
                except Exception:
                    parse_errors += 1

                logits = np.frombuffer(lbytes, dtype=np.float16)
                if len(logits) != n_actions or not (0 <= act < n_actions):
                    argmax_mismatches += 1
                    continue
                if int(np.argmax(logits)) != act or not np.isfinite(logits[act]):
                    argmax_mismatches += 1
                if not (np.isfinite(val) and np.isfinite(pwin) and np.isfinite(ent)):
                    nonfinite_values += 1

    ok = parse_errors == 0 and argmax_mismatches == 0 and nonfinite_values == 0 and episodes > 0 and steps > 0
    return {
        "shard": str(path),
        "compressed_bytes": path.stat().st_size,
        "header": header,
        "episodes": episodes,
        "steps": steps,
        "parse_errors": parse_errors,
        "argmax_mismatches": argmax_mismatches,
        "nonfinite_values": nonfinite_values,
        "first_episode_meta": first_meta,
        "ok": ok,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shard", type=Path)
    ap.add_argument("--sample-limit", type=int, default=0)
    args = ap.parse_args(argv)
    report = verify_shard(args.shard, sample_limit=args.sample_limit)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
