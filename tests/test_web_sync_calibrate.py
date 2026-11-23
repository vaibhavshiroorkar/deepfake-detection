"""The rebuilt lip-sync heads: pairs never cross splits, and only the sync reference is replaced."""

import csv
import importlib.util
import json

from deepfake_detection.paths import PROJECT_ROOT

SCRIPT = PROJECT_ROOT / "scripts" / "web_sync_calibrate.py"
spec = importlib.util.spec_from_file_location("web_sync_calibrate", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_a_real_clip_and_its_generated_copy_land_in_the_same_split(tmp_path):
    rows = [
        {"clip_id": f"c{i}{kind}", "source": f"pair{i}", "clip_fake": int(kind == "g")}
        for i in range(200)
        for kind in ("r", "g")
    ]
    _write(tmp_path / "m.csv", ["clip_id", "source", "clip_fake"], rows)
    counts = module.split(tmp_path / "m.csv", tmp_path / "split")
    assert sum(counts.values()) == 400 and all(counts.values())
    where = {}
    for name in counts:
        with (tmp_path / "split" / f"{name}.csv").open(encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                where.setdefault(r["source"], set()).add(name)
    assert all(len(s) == 1 for s in where.values())
    assert module.fold("pair7") == module.fold("pair7")


def test_the_reference_step_replaces_only_the_sync_reference(tmp_path):
    for seed in module.SEEDS:
        rows = [
            {"clip_id": f"r{i}", "label": 0, "probability": 0.1 + i / 1000}
            for i in range(150)
        ] + [{"clip_id": f"f{i}", "label": 1, "probability": 0.9} for i in range(20)]
        _write(
            tmp_path / f"sync-calib-seed{seed}-predictions.csv",
            ["clip_id", "label", "probability"],
            rows,
        )
    old = {
        "meta": {"flag_quantile": 0.95},
        "references": {
            "face": {"values": [1.0], "weights": [1.0]},
            "sync": {"values": [9.0], "weights": [1.0]},
        },
    }
    (tmp_path / "v2.json").write_text(json.dumps(old), encoding="utf-8")
    report = module.reference(tmp_path, tmp_path / "v2.json", tmp_path / "v3.json")
    new = json.loads((tmp_path / "v3.json").read_text(encoding="utf-8"))
    assert new["references"]["face"] == old["references"]["face"]
    assert len(new["references"]["sync"]["values"]) == 150
    assert abs(sum(new["references"]["sync"]["weights"]) - 1) < 1e-9
    assert report["sync"]["auc_fake_vs_real"] == 1.0
    assert report["sync"]["fakes_past_the_flag_line"] == 1.0


def test_the_gen_reference_is_rebuilt_only_when_its_scores_are_given(tmp_path):
    test_the_reference_step_replaces_only_the_sync_reference(tmp_path)
    rows = [{"clip_id": f"r{i}", "label": 0, "logit": i / 100} for i in range(120)]
    _write(tmp_path / "gen.csv", ["clip_id", "label", "logit"], rows)
    report = module.reference(
        tmp_path,
        tmp_path / "v2.json",
        tmp_path / "v3.json",
        gen_scores=tmp_path / "gen.csv",
    )
    new = json.loads((tmp_path / "v3.json").read_text(encoding="utf-8"))
    assert len(new["references"]["gen"]["values"]) == 120
    assert report["gen"]["real_clips"] == 120
