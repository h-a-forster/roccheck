"""CLI smoke tests for roccheck verify, study --quick, and report."""

from __future__ import annotations

from pathlib import Path

from roccheck.cli import main


def test_cli_verify_passes() -> None:
    assert main(["verify"]) == 0


def test_cli_study_quick_and_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    assert main(["study", "--quick", "--out-dir", str(out_dir), "--pr-n", "500"]) == 0
    for name in (
        "environment.json",
        "oracle_audit.json",
        "pr_inflation.json",
        "ci_coverage.json",
        "paired_and_ties.json",
    ):
        assert (out_dir / name).exists()

    summary_path = tmp_path / "summary.md"
    assert main(["report", "--results-dir", str(out_dir), "--out", str(summary_path)]) == 0
    text = summary_path.read_text(encoding="utf-8")
    assert "Exact Oracle Differential Audit" in text
    assert "Finite-Sample 95% ROC-AUC CI Coverage" in text
