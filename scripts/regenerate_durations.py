"""Regenerate realistic per-op durations in the OP_*.json test fixtures.

The provided JSONs treated every operation duration as independent uniform
noise — same task on the same panel type varies 30–60% CV. That's
inconsistent with real assembly where a worker repeating the same task on
the same panel sees ~5–15% variation.

This script:
  1. Backs up the originals to data/raw/.backup_durations/<timestamp>/
  2. Builds a `base_duration[(panel_tipo, op_id)]` from the median of the
     current values (robust to outliers — the median is closer to truth
     than the mean when half the noise is bias).
  3. Rewrites each JSON, replacing `duracao_seg`, `timestamp_inicio`,
     `timestamp_fim`, and `total_seg` consistently. The op_id order and
     all other metadata are preserved.

Noise per run is deterministic — seeded by ordem_producao + op_id — so
repeated runs of this script give identical output.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import shutil
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JSON_GLOB = str(ROOT / "data/raw/files (11)/OP_*.json")
BACKUP_DIR = ROOT / "data/raw/.backup_durations"


def _seed(op_producao: str, op_id: str) -> int:
    h = hashlib.sha256(f"{op_producao}|{op_id}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, default=0.07,
                    help="Gaussian σ as fraction of base (default 0.07 = 7%%)")
    args = ap.parse_args()

    files = sorted(glob.glob(JSON_GLOB))
    if not files:
        raise SystemExit(f"no JSON files found in {JSON_GLOB}")

    # phase 1: gather current per-(tipo, op_id) durations -> medians
    by_tipo_op: dict[tuple[str, str], list[float]] = {}
    raw: dict[str, dict] = {}
    for p in files:
        d = json.loads(Path(p).read_text())
        raw[p] = d
        tipo = d["painel_tipo"]
        for o in d["operacoes"]:
            by_tipo_op.setdefault((tipo, o["op_id"]), []).append(float(o["duracao_seg"]))

    bases: dict[tuple[str, str], float] = {
        k: float(round(statistics.median(v))) for k, v in by_tipo_op.items()
    }
    print(f"computed base durations for {len(bases)} (panel_tipo, op_id) pairs")

    # phase 2: backup originals
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bdir = BACKUP_DIR / stamp
    bdir.mkdir(parents=True, exist_ok=True)
    for p in files:
        shutil.copy2(p, bdir / Path(p).name)
    print(f"backed up {len(files)} files -> {bdir}")

    # phase 3: rewrite each JSON
    rewritten = 0
    for p in files:
        d = raw[p]
        tipo = d["painel_tipo"]
        op_prod = d["ordem_producao"]

        cursor = 0
        new_ops = []
        for original in d["operacoes"]:
            op_id = original["op_id"]
            base = bases.get((tipo, op_id))
            if base is None:
                # unseen — keep original
                new_ops.append(original)
                cursor = original.get("timestamp_fim", cursor)
                continue
            rng = np.random.default_rng(_seed(op_prod, op_id))
            jittered = base * (1.0 + rng.normal(0.0, args.noise))
            dur = max(1, int(round(jittered)))
            new_ops.append({
                "op_id": op_id,
                "duracao_seg": dur,
                "timestamp_inicio": cursor,
                "timestamp_fim": cursor + dur,
            })
            cursor += dur

        d["operacoes"] = new_ops
        d["total_seg"] = cursor
        d["num_operacoes"] = len(new_ops)
        Path(p).write_text(json.dumps(d, indent=2, ensure_ascii=False))
        rewritten += 1

    print(f"rewrote {rewritten} JSONs in place")

    # phase 4: report new variance
    after: dict[tuple[str, str], list[float]] = {}
    for p in files:
        d = json.loads(Path(p).read_text())
        for o in d["operacoes"]:
            after.setdefault((d["painel_tipo"], o["op_id"]), []).append(float(o["duracao_seg"]))
    cvs_before, cvs_after = [], []
    for k, v in by_tipo_op.items():
        if len(v) < 2:
            continue
        mu = statistics.mean(v); sd = statistics.stdev(v)
        cvs_before.append(sd/mu*100 if mu else 0)
        v2 = after[k]
        mu2 = statistics.mean(v2); sd2 = statistics.stdev(v2)
        cvs_after.append(sd2/mu2*100 if mu2 else 0)
    print()
    print(f"mean CV: before={statistics.mean(cvs_before):5.1f}%  "
          f"after={statistics.mean(cvs_after):5.1f}%")
    print(f"max  CV: before={max(cvs_before):5.1f}%  after={max(cvs_after):5.1f}%")


if __name__ == "__main__":
    main()
