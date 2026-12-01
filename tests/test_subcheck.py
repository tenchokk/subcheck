from pathlib import Path

import pandas as pd

from subcheck import run_all
from subcheck.checks import ERROR, WARNING
from subcheck.cli import main

EXAMPLES = Path(__file__).parent.parent / "examples"


def frame(ids, values, name="target"):
    return pd.DataFrame({"id": pd.array(ids, dtype="string"), name: values})


SAMPLE = frame(["a", "b", "c", "d"], [0.0, 0.0, 0.0, 0.0])


def messages(findings, level=ERROR):
    return [f"{f.check}: {f.message}" for f in findings if f.level == level]


def test_valid_submission_passes():
    findings = run_all(frame(["a", "b", "c", "d"], [0.1, 0.9, 0.4, 0.5]), SAMPLE, ranges=[("target", 0, 1)])
    assert not messages(findings) and not messages(findings, WARNING)


def test_missing_and_extra_columns():
    sub = frame(["a", "b", "c", "d"], [1, 2, 3, 4], name="prediction")
    found = messages(run_all(sub, SAMPLE))
    assert any("missing column" in m for m in found) and any("unexpected column" in m for m in found)


def test_row_count_and_ids():
    sub = frame(["a", "b", "b", "x"], [0.1, 0.2, 0.3, 0.4])
    found = messages(run_all(sub, SAMPLE))
    assert any("appear more than once" in m for m in found)
    assert any("2 expected id(s) are missing" in m for m in found)
    assert any("1 id(s) are not in the sample" in m for m in found)


def test_reordered_ids_warn_unless_strict():
    sub = frame(["d", "c", "b", "a"], [0.1, 0.2, 0.3, 0.4])
    assert messages(run_all(sub, SAMPLE), WARNING)
    assert messages(run_all(sub, SAMPLE, strict_order=True))


def test_nan_inf_and_range():
    sub = frame(["a", "b", "c", "d"], [0.1, float("nan"), float("inf"), 1.5])
    found = messages(run_all(sub, SAMPLE, ranges=[("target", 0, 1)]))
    assert any("empty/NaN" in m for m in found)
    assert any("infinite" in m for m in found)
    assert any("outside [0, 1]" in m for m in found)


def test_text_in_numeric_column():
    sub = frame(["a", "b", "c", "d"], ["0.1", "0.2", "n/a", "0.4"])
    assert any("non-numeric" in m for m in messages(run_all(sub, SAMPLE)))


def test_labels_and_constant():
    sample = frame(["a", "b", "c"], ["x", "x", "x"])
    sub = frame(["a", "b", "c"], ["x", "y", "Z"])
    assert any("outside the allowed labels" in m for m in messages(run_all(sub, sample, labels={"target": ["x", "y"]})))
    constant = run_all(frame(["a", "b", "c"], ["x", "x", "x"]), sample)
    assert any("same value" in m for m in messages(constant, WARNING))


def test_probabilities_must_sum_to_one():
    sub = pd.DataFrame({"id": ["a", "b"], "p0": [0.2, 0.5], "p1": [0.8, 0.6]})
    found = messages(run_all(sub, None, "id", sum_to_one=["p0", "p1"]))
    assert any("1 row(s) do not sum to 1" in m for m in found)


def test_cli_on_example_files(capsys):
    sample = ["--sample", str(EXAMPLES / "sample_submission.csv")]
    rules = ["--range", "confidence:0:1", "--labels", "label:cat,dog,bird"]
    assert main([str(EXAMPLES / "good_submission.csv")] + sample + rules) == 0
    assert main([str(EXAMPLES / "broken_submission.csv")] + sample + rules) == 1
    assert "img_005" in capsys.readouterr().out


def test_ids_keep_leading_zeros(tmp_path):
    (tmp_path / "sample.csv").write_text("id,y\n001,0\n002,0\n")
    (tmp_path / "sub.csv").write_text("id,y\n001,1\n002,3\n")
    assert main([str(tmp_path / "sub.csv"), "--sample", str(tmp_path / "sample.csv")]) == 0
