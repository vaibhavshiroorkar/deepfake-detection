"""The method figure: every label stays inside its box."""

import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "make_figures", Path(__file__).parents[1] / "scripts" / "make_figures.py"
)
figures = importlib.util.module_from_spec(spec)
sys.modules["make_figures"] = figures
spec.loader.exec_module(figures)


def test_save_writes_a_vector_pdf_beside_the_png(tmp_path, monkeypatch) -> None:
    # The paper needs vector figures; the slides and poster still read the PNG.
    import matplotlib.pyplot as plt

    monkeypatch.setattr(figures, "OUT", tmp_path)
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    assert figures._save(fig, "fig_test.png") == "fig_test.png"
    assert (tmp_path / "fig_test.png").stat().st_size > 0
    pdf = (tmp_path / "fig_test.pdf").read_bytes()
    assert pdf.startswith(b"%PDF")
    # IEEE PDF eXpress rejects Type 3 fonts.
    assert b"/Type3" not in pdf and b"/CIDFontType2" in pdf


def test_no_label_of_the_method_figure_leaves_its_box() -> None:
    fig, pairs = figures.draw_pipeline()
    assert pairs, "the figure registers its labels with their boxes"
    assert figures.overflowing(fig, pairs) == []
