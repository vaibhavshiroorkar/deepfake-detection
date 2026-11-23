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


def _replace(data: dict, check: str, scores: dict[str, tuple[int, float]]) -> dict:
    """Put the real clips' scores in as `check`'s reference; report how the line separates the fakes."""
    real = sorted(v for label, v in scores.values() if label == 0)
    fake = [v for label, v in scores.values() if label == 1]
    if len(real) < 100:
        raise SystemExit(
            f"only {len(real)} {check} real clips; too few to place a line"
        )
    data["references"][check] = {"values": real, "weights": [1 / len(real)] * len(real)}
    line = float(np.quantile(real, data["meta"]["flag_quantile"]))
    return {
        "real_clips": len(real),
        "fake_clips": len(fake),
        "auc_fake_vs_real": round(auc(real, fake), 4) if fake else None,
        "fakes_past_the_flag_line": round(float(np.mean(np.asarray(fake) > line)), 4)
        if fake
        else None,
    }


def _gen_scores(path: Path) -> dict[str, tuple[int, float]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            r["clip_id"]: (int(r["label"]), float(r["logit"]))
            for r in csv.DictReader(handle)
        }


def reference(
    predictions: Path,
    calibration: Path,
    out: Path,
    stems: tuple[str, ...] = ("calib",),
    gen_scores: Path | None = None,
) -> dict:
    """The live calibration with the sync reference (and with `gen_scores`, the gen reference) rebuilt.

    `stems` are the split files whose real clips place the sync line; the train split never does.
    """
    data = json.loads(calibration.read_text(encoding="utf-8"))
    scores = {}
    for stem in stems:
        scores |= clip_scores(predictions, stem)
    report = {"sync": _replace(data, "sync", scores) | {"from": list(stems)}}
    if gen_scores is not None:
        report["gen"] = _replace(data, "gen", _gen_scores(gen_scores))
    report["flag_quantile"] = data["meta"]["flag_quantile"]
    data["meta"]["rebuilt_11_23"] = {
        "built": date.today().isoformat(),
        "note": (
            "The P-001 sync heads and the generated-video head were lost on 11-23 and rebuilt on public "
            "HiFi-AVDF. The sync reference is the rebuilt heads' scores on HiFi-AVDF real clips they were not "
            "trained on; the gen reference, when rebuilt, is the new head's scores on HiFi-AVDF real clips, "
            "each from a head trained without that clip's generator (scripts/web_sync_calibrate.py). The "
            "face and voice references, the combined and fusion references, the outcomes and the parts "
            "lines are unchanged."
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
    r.add_argument("--stems", nargs="+", default=["calib"])
    r.add_argument("--gen-scores", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.step == "split":
        print(split(arguments.manifest, arguments.out))
    else:
        print(
            reference(
                arguments.predictions,
                arguments.calibration,
                arguments.out,
                tuple(arguments.stems),
                arguments.gen_scores,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
