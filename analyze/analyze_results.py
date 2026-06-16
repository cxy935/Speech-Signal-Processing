#!/usr/bin/env python3
"""Load results/*.csv and print analysis tables."""

from __future__ import annotations

import csv
from pathlib import Path


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(row: dict, key: str) -> float | None:
    v = row.get(key, "")
    if v is None or str(v).strip() == "":
        return None
    return float(v)


def main():
    candidates = sorted(Path("results").glob("experiment_summary*.csv"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise SystemExit("No CSV in results/")
    path = candidates[-1]
    rows = load_csv(path)
    print(f"Using {path} ({len(rows)} runs)\n")

    complete = [r for r in rows if fnum(r, "val_stoi") is not None]
    print(f"Runs with val_stoi: {len(complete)}\n")

    print("=== All runs with validation metrics (sorted by val_stoi) ===")
    for r in sorted(complete, key=lambda x: fnum(x, "val_stoi") or 0, reverse=True):
        print(
            f"{r['run_id'][:42]:42} | {r['structure']:10} | {r['loss_mode']:16} | "
            f"pcgrad={r['pcgrad']:3} | tfa={r.get('tfa_reduction') or '-':>2} | "
            f"ep={r['epoch']:>3} | stoi={fnum(r,'val_stoi'):.4f} | "
            f"pesq={fnum(r,'val_pesq'):.4f} | sisnr={fnum(r,'approx_sisnr_db'):.2f}"
        )


if __name__ == "__main__":
    main()
