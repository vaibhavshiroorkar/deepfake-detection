"""Score one uploaded clip with the three P-001 checks, in this process.

Every step calls the code the study used, so an upload is scored as the paper's
test clips were:

1. neutralizer v4 (`preprocessing.neutralize.neutralize_clip`), native frame size,
   once for every 3 s part of the sound (`plan_windows`), so no part of the video is
   skipped; each part then goes through steps 2 to 4 like one study clip;
2. the P-001 preprocessor (`code_version="p001"`), refused if its hash is not the
   one every P-001 model was trained on;
3. face and voice: the six visual and audio checkpoints through `CachedBranchDataset`,
   exactly as `ddf evaluate branch` reads a cached clip;
4. lip sync: mouth crops and frozen AV-HuBERT for the 2 s windows at 0 s and 1 s
   (P-001 amendment A4), stored as float16 like the feature cache, then the three
   alignment heads; a window needs a face in 80% of its 50 frames.

A check that cannot run returns no score and a reason. The models load once, in
`Scorer.__init__`; a cold start takes about two minutes on two CPU threads. A check whose trained
files are absent is left out with a warning, and every upload gets `UNAVAILABLE` as its reason.
"""

from __future__ import annotations

import logging
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from deepfake_detection.paths import PROJECT_ROOT
from deepfake_detection.webapp.calibration import check_score

P001_PREPROCESSING_HASH = (
    "5f2954fbda2cd643b4da48b8a526b0aa3d9ad831033ac8d22704d78d885df7d1"
)
# The released AV-HuBERT Base checkpoint. Its loader unpickles with weights_only=False, so a changed
# file could run code: it is refused unless it is exactly this file (docs/SECURITY.md).
AVHUBERT_SHA256 = "dee8b0651dbea3a21cda0f2c52b956e3a878d5f6ee503d427d6a4044bb95c9cc"
SEEDS = (17, 29, 43)
SYNC_STARTS = (0.0, 1.0)  # P-001 amendment A4: two 2 s windows of a 3.00 s neutral clip
MIN_FACE = 0.8  # as scripts/train_sync_path.py
WINDOW_FRAMES = 50
HOP = 640  # 16 kHz samples per 25 fps frame
BRANCH_VIEW = {"face": ("visual", "visual_view"), "voice": ("audio", "audio_view")}
UNAVAILABLE = "this check is not available right now"
log = logging.getLogger(__name__)


def verified_avhubert(path: Path) -> Path:
    """`path`, after checking it is the released checkpoint. Raises before anything is unpickled."""
    from deepfake_detection.digest import file_sha256

    if file_sha256(path) != AVHUBERT_SHA256:
        raise RuntimeError(
            f"{path} does not have the released AV-HuBERT SHA-256; refusing to load it"
        )
    return path


MAX_PARTS = 20  # parts checked at most; a longer video is checked at parts spread evenly across it


def spread(parts: list[tuple[float, float]], most: int) -> list[tuple[float, float]]:
    """At most `most` of `parts`, spread evenly from the first to the last, so check time has a ceiling."""
    if len(parts) <= most:
        return parts
    step = (len(parts) - 1) / (most - 1)
    return [parts[round(i * step)] for i in range(most)]


class ClipRefused(ValueError):
    """The clip cannot be checked at all, with a reason a visitor can read."""


@dataclass(frozen=True)
class CheckResult:
    probabilities: (
        tuple[float, ...] | None
    )  # one per seed, or None when the check could not run
    reason: str | None = None
    detail: dict | None = (
        None  # extra findings of the check, such as the generated-video check's generator guess
    )

    @property
    def score(self) -> float | None:
        return (
            None
            if self.probabilities is None
            else check_score(list(self.probabilities))
        )


@dataclass(frozen=True)
class ScoreReport:
    """The three checks of one 3 s part, which runs from `start` to `end` seconds of the upload."""

    checks: dict[str, CheckResult]
    trace: dict = field(default_factory=dict)
    start: float = 0.0
    end: float = 3.0
    explain: dict = field(
        default_factory=dict
    )  # the face heatmaps (webapp.explain), when the face was scored

    def scores(self) -> dict[str, float | None]:
        return {name: result.score for name, result in self.checks.items()}


@dataclass
class _Models:
    preprocessor: object
    branches: dict[str, list[torch.nn.Module]]
    avhubert: torch.nn.Module | None
    heads: list[torch.nn.Module]


class Scorer:
    def __init__(
        self,
        root: Path = PROJECT_ROOT,
        device: str = "cpu",
        sync_dir: Path | None = None,
    ) -> None:
        """`sync_dir` holds sync-seed{17,29,43}.pt; by default the study's P-001 heads."""
        from deepfake_detection.avsync.features import init_worker
        from deepfake_detection.avsync.heads import AlignmentHead
        from deepfake_detection.branches.registry import load_branch
        from deepfake_detection.inference.loading import build_preprocessor
        from deepfake_detection.streams.avhubert import load_avhubert

        self.device = device
        # check -> {name: model}: extra models scored on the same batch as the check's own model
        self.extra: dict[str, dict] = {}
        # check -> model that replaces the study's three seeds for that check (the website's v2 models)
        self.replace: dict[str, object] = {}
        # Checks whose trained files are absent; the site's own replacements (web-models.json) may fill them.
        self.missing: set[str] = set()
        checkpoints = root / "runs" / "p001" / "checkpoints"
        branches = {}
        for check, (branch, _) in BRANCH_VIEW.items():
            files = [checkpoints / f"{branch}-seed{seed}.pt" for seed in SEEDS]
            if not _present(check, files):
                self.missing.add(check)
                continue
            branches[check] = [
                load_branch(f, branch)[0].to(device).eval() for f in files
            ]
        heads, avhubert = [], None
        sync_dir = sync_dir or root / "runs" / "p001" / "sync"
        sync_files = [sync_dir / f"sync-seed{s}.pt" for s in SEEDS]
        landmarker = root / "models" / "mediapipe" / "face_landmarker.task"
        avhubert_file = root / "models" / "avhubert" / "base_vox_iter5.pt"
        if _present("sync", [*sync_files, landmarker, avhubert_file]):
            for path in sync_files:
                state = torch.load(path, map_location="cpu", weights_only=True)
                head = AlignmentHead(width=768)
                head.load_state_dict(state["state_dict"])
                heads.append(head.to(device).eval())
            init_worker(str(landmarker), 64.0)
            avhubert = load_avhubert(verified_avhubert(avhubert_file)).to(device).eval()
        else:
            self.missing.add("sync")
        self.models = _Models(
            preprocessor=build_preprocessor(code_version="p001", device=device),
            branches=branches,
            avhubert=avhubert,
            heads=heads,
        )

    def score(
        self,
        upload: Path,
        workdir: Path,
        progress=lambda stage: None,
        mode: str = "video",
    ) -> list[ScoreReport]:
        """Score every 3 s part of `upload`, writing derived files under `workdir`. The caller deletes `workdir`.

        `progress` gets the stage names the page shows: cleaning, finding the face, scoring,
        each with the part it is on, such as "scoring:2/5". `mode` "voice" runs the voice check alone and
        "picture" the face check alone, on the clip the server made from them; the other checks say why not.
        """
        from deepfake_detection.preprocessing.neutralize import (
            NeutralSettings,
            plan_windows,
        )

        parts = (
            [(0.0, 3.0)]
            if mode == "picture"
            else spread(plan_windows(upload, NeutralSettings()), MAX_PARTS)
        )
        if not parts:
            raise ClipRefused(
                "The clip has less than 3 seconds of sound, so it cannot be cleaned and checked."
            )
        reports = []
        for i, (start, end) in enumerate(parts):
            step = f":{i + 1}/{len(parts)}"
            part_dir = workdir / f"part{i}"
            progress("cleaning" + step)
            neutral = self._neutralize(upload, part_dir / "neutral.mp4", start)
            progress("finding the face" + step)
            checks, explained = self._face_and_voice(
                neutral,
                part_dir / "cache",
                offset=start,
                top=1 if mode == "picture" else 3,
            )
            progress("scoring" + step)
            if mode == "video":
                sync, trace = self._sync(neutral)
            else:
                unused = CheckResult(
                    None,
                    f"not used for a {mode}"
                    if mode == "picture"
                    else "not used for a voice recording",
                )
                sync, trace = unused, {"loudness_db": [], "windows": []}
                checks["face" if mode == "voice" else "voice"] = unused
                if mode == "voice" and "gen" in checks:
                    checks["gen"] = unused
            if mode == "voice":
                explained = {}
            reports.append(
                ScoreReport({**checks, "sync": sync}, trace, start, end, explained)
            )
            shutil.rmtree(part_dir, ignore_errors=True)  # keep at most one part on disk
        return reports

    @staticmethod
    def _neutralize(upload: Path, target: Path, start: float) -> Path:
        from deepfake_detection.preprocessing.neutralize import (
            NeutralSettings,
            neutralize_clip,
        )

        report = neutralize_clip(upload, target, NeutralSettings(), start=start)
        if "error" in report:
            raise RuntimeError(f"neutralizer failed: {report['error']}")
        return target

    def _face_and_voice(
        self, neutral: Path, cache_root: Path, offset: float = 0.0, top: int = 3
    ) -> tuple[dict[str, CheckResult], dict]:
        """The face and voice checks of one cleaned part, and the face heatmaps (empty with no face)."""
        from deepfake_detection.data.datasets import (
            CachedBranchDataset,
            collate_branch_items,
        )
        from deepfake_detection.data.manifest import ClipRecord
        from deepfake_detection.training.input_contract import audio_forward
        from deepfake_detection.views.cache_store import CacheStore

        # An upload has no label. ClipRecord requires a consistent one, so it gets the real
        # placeholder; the label only feeds the loss in training and is never read here.
        record = ClipRecord(
            clip_id="upload",
            dataset="Upload",
            video_path=neutral,
            manipulation_type="RealVideo-RealAudio",
            method="upload",
            source="upload",
            targets=(),
            clip_fake=False,
            video_fake=False,
            audio_fake=False,
        )
        prepared = self.models.preprocessor.prepare(record, neutral)
        if prepared.preprocessing_config_hash != P001_PREPROCESSING_HASH:
            raise RuntimeError(
                f"preprocessing hash {prepared.preprocessing_config_hash} is not the P-001 hash"
            )
        store = CacheStore(cache_root)
        path = store.save(prepared, dataset=record.dataset)
        views = store.available_views(path)
        out = {}
        explained = {}
        for check, (branch, view) in BRANCH_VIEW.items():
            if view not in views:
                out[check] = CheckResult(
                    None,
                    "no steady face was found"
                    if check == "face"
                    else "no usable sound",
                )
                if check == "face" and "gen" in self.replace:
                    out["gen"] = CheckResult(None, "no steady face was found")
                continue
            item = CachedBranchDataset(
                records=[record],
                cache_index={record.clip_id: path},
                cache_store=store,
                branch=branch,
                preprocessing_hash=P001_PREPROCESSING_HASH,
            )[0]
            batch = collate_branch_items([item])
            if check in self.replace:
                out[check] = CheckResult((self.replace[check](batch),))
            elif check not in self.models.branches:
                out[check] = CheckResult(None, UNAVAILABLE)
            else:
                probs = []
                with torch.inference_mode():
                    for model in self.models.branches[check]:
                        logits = audio_forward(
                            model, batch.values.to(self.device), batch.valid_samples
                        ).logits
                        probs.append(float(torch.sigmoid(logits).reshape(-1)[0]))
                out[check] = CheckResult(tuple(probs))
            # Candidate models see the very batch the current model saw, so a comparison is fair.
            for name, candidate in self.extra.get(check, {}).items():
                out[name] = CheckResult((candidate(batch),))
            # The generated-video check reads the very face crops the face check read.
            if check == "face" and "gen" in self.replace:
                gen = self.replace["gen"]
                out["gen"] = CheckResult(
                    (gen(batch),),
                    detail={
                        "generator": getattr(
                            getattr(gen, "model", None), "last_generator", None
                        )
                    },
                )
            if check == "face" and out[check].probabilities is not None:
                explained = self._explain_face(
                    batch.values.to(self.device), neutral, offset, top
                )
        return out, explained

    def _explain_face(
        self, frames: torch.Tensor, neutral: Path, offset: float, top: int
    ) -> dict:
        """Grad-CAM on the face crops, with each crop's time: the preprocessor spreads them evenly over the part."""
        from deepfake_detection.views.timeline import uniform_timestamps
        from deepfake_detection.webapp.explain import explain_face

        duration = self.models.preprocessor.decoder.probe(neutral).duration_sec
        times = uniform_timestamps(duration_sec=duration, count=frames.shape[1])
        live = self.replace.get("face")
        if live is not None:  # heatmaps must explain the model that scored the face
            return explain_face(
                None, frames, times, offset=offset, top=top, maps=live.saliency
            )
        return explain_face(
            self.models.branches["face"], frames, times, offset=offset, top=top
        )

    def _sync(self, neutral: Path) -> tuple[CheckResult, dict]:
        from deepfake_detection.avsync.features import encode, prepare_window

        if not self.models.heads:
            return CheckResult(None, UNAVAILABLE), {"loudness_db": [], "windows": []}
        windows, loudness = [], None
        for start in SYNC_STARTS:
            face, crops, audio = prepare_window((str(neutral), start))
            if loudness is None and audio is not None and len(audio):
                loudness = _loudness_db(audio)
            if isinstance(face, str):
                raise RuntimeError(f"sync window failed: {face}")
            if crops is None or audio is None or not len(audio) or face < MIN_FACE:
                continue
            features = encode(self.models.avhubert, crops, audio, device=self.device)
            lips, sound = features["lips"], features["audio"]
            if lips.shape[0] != WINDOW_FRAMES or sound.shape[0] != WINDOW_FRAMES:
                continue
            windows.append((start, lips.astype(np.float32), sound.astype(np.float32)))
        trace = {"loudness_db": loudness or [], "windows": []}
        if not windows:
            return CheckResult(
                None, "the mouth or the sound could not be followed for 2 seconds"
            ), trace
        lips = torch.from_numpy(np.stack([w[1] for w in windows])).to(self.device)
        sound = torch.from_numpy(np.stack([w[2] for w in windows])).to(self.device)
        per_seed = []
        with torch.no_grad():
            for head in self.models.heads:
                per_seed.append(head.window_score(lips, sound).cpu().numpy())
        misfit = np.stack(per_seed)  # [seeds, windows]
        probabilities = tuple(float(1 - math.exp(-s)) for s in misfit.mean(axis=1))
        trace["windows"] = [
            {"start": w[0], "misfit": float(1 - math.exp(-m))}
            for w, m in zip(windows, misfit.mean(axis=0), strict=True)
        ]
        return CheckResult(probabilities), trace


def _present(check: str, files: list[Path]) -> bool:
    """True when every file exists; otherwise the check is left out, said once in the log."""
    absent = [str(f) for f in files if not f.exists()]
    if absent:
        log.warning("The %s check is off: missing %s", check, ", ".join(absent))
    return not absent


def _loudness_db(audio: np.ndarray) -> list[float]:
    """Speech loudness in dB per 40 ms frame, for the trace."""
    frames = len(audio) // HOP
    rms = np.sqrt(
        (audio[: frames * HOP].reshape(frames, HOP) ** 2).mean(axis=1) + 1e-10
    )
    return [round(float(v), 2) for v in 20 * np.log10(rms)]
