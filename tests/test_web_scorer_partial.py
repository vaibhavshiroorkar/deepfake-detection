"""The website scorer starts with only some of its models and says which checks cannot run.

The trained P-001 checkpoints exist on one PC only. Without them the server must still start, so the
face check's outside source and the downloadable voice model can answer.
"""

import subprocess

from deepfake_detection.webapp.scorer import UNAVAILABLE, Scorer


def _clip(path):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=s=320x240:r=25:d=3.5",
            "-f",
            "lavfi",
            "-i",
            "sine=f=220:d=3.5",
            "-shortest",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_a_scorer_without_trained_models_starts_and_names_the_checks_it_cannot_run(
    tmp_path,
):
    scorer = Scorer(root=tmp_path / "empty", device="cpu")
    assert scorer.missing == {"face", "voice", "sync"}
    report, *_ = scorer.score(_clip(tmp_path / "clip.mp4"), tmp_path / "work")
    assert report.checks["voice"].probabilities is None
    assert report.checks["voice"].reason == UNAVAILABLE
    assert report.checks["sync"].reason == UNAVAILABLE
    assert report.checks["face"].probabilities is None


def test_the_sync_heads_come_from_the_given_folder(tmp_path, caplog):
    with caplog.at_level("WARNING"):
        scorer = Scorer(
            root=tmp_path / "empty", device="cpu", sync_dir=tmp_path / "heads"
        )
    assert "sync" in scorer.missing
    assert str(tmp_path / "heads" / "sync-seed17.pt") in caplog.text
