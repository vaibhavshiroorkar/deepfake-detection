"""Retrain the website's generated-video check after its head was lost (11-23), and check its scale.

Uses `scripts/gen_probe.py`'s own recipe (`fit`, `head`, `generator_head`) on the CLIP embeddings that
`scripts/web_check_features.py` took through the website's face path, on every HiFi-AVDF clip, as the
original export did. Writes models/website/gen-probe.json.

The website's lines for this check come from results/gen-probe/cache-scores.csv, the old head's logits.
They stay valid only if the new head gives the same scores, so each HiFi-AVDF clip is scored by a head
trained without its generator (as the old file was) and compared with the old file, clip by clip.

    uv run python scripts/web_gen_retrain.py --features runs/web-checks/features \
        --manifest data/manifests/hifiavdf.csv
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

from deepfake_detection.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "gen_probe", PROJECT_ROOT / "scripts" / "gen_probe.py"
)
gen_probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen_probe)


def load(features: Path, manifest: Path):
    with manifest.open(newline="", encoding="utf-8") as handle:
        labels = {r["clip_id"]: int(r["clip_fake"]) for r in csv.DictReader(handle)}
    ids, x = [], []
    for path in sorted((features / "gen-embeddings").glob("*.npy")):
        if path.stem in labels:
            ids.append(path.stem)
            x.append(np.load(path))
    ids = np.array(ids)
    y = np.array([labels[i] for i in ids])
    gens = np.array([gen_probe.generator(i) for i in ids])
    return ids, np.stack(x), y, gens


def held_out_scores(x, y, gens) -> np.ndarray:
    """Each clip's logit from a head trained without its generator, as cache-scores.csv was made."""
    out = np.zeros(len(y))
    for g in sorted(set(gens)):
        model = gen_probe.fit(x[gens != g], y[gens != g])
        out[gens == g] = model.decision_function(x[gens == g])
    return out


def compare(ids, scores, old_file: Path) -> dict:
    with old_file.open(newline="", encoding="utf-8") as handle:
        old = {
            r["clip_id"]: float(r["face_gen"])
            for r in csv.DictReader(handle)
            if r["face_gen"]
        }
    pairs = [(old[i], s) for i, s in zip(ids, scores, strict=True) if i in old]
    a, b = np.array(pairs).T
    return {
        "clips_compared": len(pairs),
        "pearson": round(float(np.corrcoef(a, b)[0, 1]), 4),
        "mean_old": round(float(a.mean()), 4),
        "mean_new": round(float(b.mean()), 4),
        "std_old": round(float(a.std()), 4),
        "std_new": round(float(b.std()), 4),
        "old_q95": round(float(np.quantile(a, 0.95)), 4),
        "new_q95": round(float(np.quantile(b, 0.95)), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--old", type=Path, default=PROJECT_ROOT / "results/gen-probe/cache-scores.csv"
    )
    parser.add_argument(
        "--out", type=Path, default=PROJECT_ROOT / "models/website/gen-probe.json"
    )
    arguments = parser.parse_args(argv)

    ids, x, y, gens = load(arguments.features, arguments.manifest)
    print(f"{len(ids)} clips: {int(y.sum())} generated, {int((y == 0).sum())} real")
    final = gen_probe.fit(x, y)
    generators, measured = gen_probe.generator_head(x[y == 1], gens[y == 1])
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(
        json.dumps(gen_probe.head(final) | {"generators": generators}) + "\n",
        encoding="utf-8",
    )
    scores = held_out_scores(x, y, gens)
    with (arguments.features / "gen-scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "label", "logit"])
        writer.writerows(
            [i, int(label), f"{s:.6f}"]
            for i, label, s in zip(ids, y, scores, strict=True)
        )
    report = {
        "clips": len(ids),
        "generator_id": measured,
        "against_old_scores": compare(ids, scores, arguments.old),
        "auc_held_out_generator": round(
            float(
                np.mean(
                    [
                        gen_probe.roc_auc_score(y[gens == g], scores[gens == g])
                        for g in sorted(set(gens))
                    ]
                )
            ),
            4,
        ),
    }
    (arguments.features / "gen-retrain.json").write_text(
        json.dumps(report, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
