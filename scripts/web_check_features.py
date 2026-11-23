"""Features of clips for the lip-sync and generated-video checks, taken exactly as the website takes them.

Both checks' trained heads were lost with the old project folder (11-23) and are rebuilt on public
HiFi-AVDF. For each clip, its first 3 s part with sound (`plan_windows`) is cleaned by the neutralizer
once, then:

- lip sync: the 2 s windows at 0 s and 1 s (`scorer.SYNC_STARTS`), mouth crops and frozen AV-HuBERT,
  written in the layout `scripts/train_sync_path.py` reads (index.csv plus one .npz per window);
- generated video: the mean CLIP ViT-L/14 embedding of the face crops the website's face check reads
  (the scorer's own `_face_and_voice`), one row per clip in gen-embeddings.npz.

    uv run python scripts/web_check_features.py --manifest data/manifests/hifiavdf.csv \
        --output runs/web-checks/features

Resumable: a clip already in the index is skipped. Failures are written to the index, never dropped.
`--shard i --of n` runs one of n workers, each with its own index-i.csv; whole pairs come in a fixed
random order, so a run cut short still leaves balanced pairs. `--merge` joins the shards' indexes into
index.csv, the file `train_sync_path.py` reads.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import tempfile
from pathlib import Path

import numpy as np

from deepfake_detection.paths import PROJECT_ROOT

INDEX_FIELDS = ("window_id", "clip_id", "status", "face")
CLIP_DIR = PROJECT_ROOT / "models" / "pretrained" / "clip-vit-large-patch14"


def _order(source: str) -> int:
    # Salted: an unsalted hash is the split's own (web_sync_calibrate.fold), which put every training
    # pair first and left the held-out clips for last (found 11-23).
    return int(hashlib.sha256(f"order:{source}".encode()).hexdigest()[:8], 16)


def _first(row: dict) -> bool:
    """Real clips outside the training split come first: they place the lip-sync line."""
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(
        "web_sync_calibrate", PROJECT_ROOT / "scripts" / "web_sync_calibrate.py"
    )
    calibrate = module_from_spec(spec)
    spec.loader.exec_module(calibrate)
    return row["clip_fake"] == "0" and calibrate.fold(row["source"]) != "train"


def _done(output: Path) -> set[str]:
    """Clips any worker has finished: a clip can move between workers when the work is split anew."""
    done = set()
    for index in output.glob("index-*.csv"):
        with index.open(newline="", encoding="utf-8") as handle:
            done |= {row["clip_id"] for row in csv.DictReader(handle)}
    return done


class _Embeddings:
    """Stands in for the generated-video head inside the scorer: keeps the clip's CLIP embedding."""

    def __init__(self, embed) -> None:
        self.embed, self.last = embed, None

    def __call__(self, batch) -> float:
        self.last = np.asarray(self.embed(batch.values[0]), dtype=np.float32)
        return 0.0


def clip_features(video: Path, workdir: Path, scorer, avhubert, device: str) -> dict:
    """{"windows": [...], "embedding": array or None} for one clip's first part."""
    from deepfake_detection.avsync.features import encode, prepare_window
    from deepfake_detection.preprocessing.neutralize import (
        NeutralSettings,
        plan_windows,
    )
    from deepfake_detection.webapp.scorer import SYNC_STARTS

    parts = plan_windows(video, NeutralSettings())
    if not parts:
        return {
            "windows": [{"status": "no sound part", "face": 0.0}],
            "embedding": None,
        }
    neutral = scorer._neutralize(video, workdir / "neutral.mp4", parts[0][0])
    gen = scorer.replace["gen"]
    gen.last = None
    scorer._face_and_voice(neutral, workdir / "cache")
    windows = []
    for start in SYNC_STARTS:
        face, crops, audio = prepare_window((str(neutral), start))
        if isinstance(face, str):
            windows.append({"start": start, "status": f"failed: {face}", "face": 0.0})
        elif crops is None or audio is None or not len(audio):
            windows.append(
                {"start": start, "status": "no face or no audio", "face": face}
            )
        else:
            features = encode(avhubert, crops, audio, device=device)
            windows.append(
                {
                    "start": start,
                    "status": "ok",
                    "face": face,
                    "lips": features["lips"],
                    "audio": features["audio"],
                }
            )
    return {"windows": windows, "embedding": gen.last}


def merge(output: Path) -> int:
    """Join every shard's index into index.csv; returns the number of windows."""
    rows = []
    for shard in sorted(output.glob("index-*.csv")):
        with shard.open(newline="", encoding="utf-8") as handle:
            rows += list(csv.DictReader(handle))
    with (output / "index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    from deepfake_detection.avsync.features import cache_path, init_worker
    from deepfake_detection.streams.avhubert import load_avhubert
    from deepfake_detection.webapp.candidates import ClipEmbedder
    from deepfake_detection.webapp.scorer import Scorer, verified_avhubert

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    parser.add_argument("--merge", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.merge:
        print(merge(arguments.output))
        return 0

    # The scorer without any trained heads: its preprocessor and face crops are what the site uses.
    scorer = Scorer(device=arguments.device, sync_dir=arguments.output / "no-heads")
    scorer.replace = {"gen": _Embeddings(ClipEmbedder(CLIP_DIR, arguments.device))}
    init_worker(str(PROJECT_ROOT / "models/mediapipe/face_landmarker.task"), 64.0)
    avhubert = (
        load_avhubert(
            verified_avhubert(PROJECT_ROOT / "models/avhubert/base_vox_iter5.pt")
        )
        .to(arguments.device)
        .eval()
    )
    arguments.output.mkdir(parents=True, exist_ok=True)
    index = arguments.output / f"index-{arguments.shard}.csv"
    store = arguments.output / "gen-embeddings"
    store.mkdir(exist_ok=True)
    done = _done(arguments.output)
    with arguments.manifest.open(newline="", encoding="utf-8") as handle:
        rows = sorted(
            csv.DictReader(handle),
            key=lambda r: (not _first(r), _order(r["source"]), r["clip_id"]),
        )
    # Whole pairs (a real clip and its generated copy) in a random but fixed order, so the run can be cut
    # short at any time and still leave balanced pairs from every generator.
    rows = [
        r
        for r in rows
        if _order(r["source"]) % arguments.of == arguments.shard
        and r["clip_id"] not in done
    ]
    print(f"{len(done)} clips done, {len(rows)} to go", flush=True)
    new_index = not index.exists()
    with index.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
        if new_index:
            writer.writeheader()
        for n, row in enumerate(rows, 1):
            workdir = Path(tempfile.mkdtemp(prefix="checks-"))
            try:
                found = clip_features(
                    arguments.data_root / row["video_path"],
                    workdir,
                    scorer,
                    avhubert,
                    arguments.device,
                )
            except Exception as error:  # noqa: BLE001 - one bad clip is recorded, the run goes on
                found = {
                    "windows": [{"status": f"failed: {error}", "face": 0.0}],
                    "embedding": None,
                }
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
            if found["embedding"] is not None:
                np.save(store / f"{row['clip_id']}.npy", found["embedding"])
            for w in found["windows"]:
                window_id = f"{row['clip_id']}@{w.get('start', 0.0)}"
                if w["status"] == "ok":
                    target = cache_path(arguments.output, window_id)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(target, lips=w["lips"], audio=w["audio"])
                writer.writerow(
                    {
                        "window_id": window_id,
                        "clip_id": row["clip_id"],
                        "status": w["status"],
                        "face": f"{float(w['face']):.3f}",
                    }
                )
            handle.flush()
            if n % 50 == 0:
                print(f"{n}/{len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
