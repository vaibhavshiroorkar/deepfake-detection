"""Split clips for the rebuilt lip-sync heads, then place their scores among real clips.

The P-001 sync heads were lost (11-23) and are retrained on public HiFi-AVDF real clips
(`scripts/web_sync_features.py`, then `scripts/train_sync_path.py`). Their scores sit on a new scale,
so the website's lip-sync reference must come from these heads too.

    split:     the manifest into train, val and calib by video pair (a real clip and its generated copy
               always land together), 60/15/25, by a hash of the pair, so it never changes between runs.
    reference: copies the live video calibration, replaces only the sync reference with the new heads'
               check scores on the calib real clips, and reports how the line separates calib fakes.

    uv run python scripts/web_sync_calibrate.py split --manifest data/manifests/hifiavdf.csv --out runs/web-sync/split
    uv run python scripts/web_sync_calibrate.py reference --predictions runs/web-sync/heads \
        --calibration results/web-calibration-v2.json --out results/web-calibration-v3.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np

SHARES = (("train", 0.60), ("val", 0.75), ("calib", 1.0))  # cumulative
SEEDS = (17, 29, 43)


def fold(source: str) -> str:
    """The split of a video pair, from a hash of its name: stable across runs and machines."""
    x = int(hashlib.sha256(source.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return next(name for name, edge in SHARES if x <= edge)


def split(manifest: Path, out: Path) -> dict[str, int]:
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, _ in SHARES:
        chosen = [r for r in rows if fold(r["source"]) == name]
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(chosen)
        counts[name] = len(chosen)
    return counts


def _read(path: Path) -> dict[str, tuple[int, float | None]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            r["clip_id"]: (
                int(r["label"]),
                float(r["probability"]) if r["probability"] else None,
            )
            for r in csv.DictReader(handle)
        }


def clip_scores(predictions: Path, stem: str = "calib") -> dict[str, tuple[int, float]]:
    """clip -> (label, website check score): the mean logit of the three seeds, as the site computes it."""
    from deepfake_detection.webapp.calibration import check_score

    seeds = [_read(predictions / f"sync-{stem}-seed{s}-predictions.csv") for s in SEEDS]
    out = {}
    for clip, (label, _) in seeds[0].items():
        probs = [s[clip][1] for s in seeds]
        if all(p is not None for p in probs):
            out[clip] = (label, check_score(probs))
    return out


def auc(real: list[float], fake: list[float]) -> float:
    """Chance that a fake scores above a real (ties count half)."""
    r, f = np.asarray(real), np.asarray(fake)
    return float(((f[:, None] > r[None, :]) + 0.5 * (f[:, None] == r[None, :])).mean())


def reference(predictions: Path, calibration: Path, out: Path) -> dict:
    scores = clip_scores(predictions)
    real = sorted(v for label, v in scores.values() if label == 0)
    fake = [v for label, v in scores.values() if label == 1]
    if len(real) < 100:
        raise SystemExit(f"only {len(real)} calib real clips; too few to place a line")
    data = json.loads(calibration.read_text(encoding="utf-8"))
    data["references"]["sync"] = {
        "values": real,
        "weights": [1 / len(real)] * len(real),
    }
    line = float(np.quantile(real, data["meta"]["flag_quantile"]))
    report = {
        "calib_real_clips": len(real),
        "calib_fake_clips": len(fake),
        "auc_fake_vs_real": round(auc(real, fake), 4),
        "fakes_past_the_flag_line": round(float(np.mean(np.asarray(fake) > line)), 4),
        "flag_quantile": data["meta"]["flag_quantile"],
    }
    data["meta"]["sync_rebuilt"] = {
        "built": date.today().isoformat(),
        "note": (
            "The P-001 sync heads were lost on 11-23. The sync reference is the rebuilt heads' scores on "
            "held-out HiFi-AVDF real clips (scripts/web_sync_calibrate.py); every other reference, the "
            "combined and fusion references, the outcomes and the parts lines are still those of the "
            "P-001 heads."
        ),
        **report,
    }
    out.write_text(json.dumps(data) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    s = sub.add_parser("split")
    s.add_argument("--manifest", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("reference")
    r.add_argument("--predictions", type=Path, required=True)
    r.add_argument("--calibration", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    if arguments.step == "split":
        print(split(arguments.manifest, arguments.out))
    else:
        print(reference(arguments.predictions, arguments.calibration, arguments.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
