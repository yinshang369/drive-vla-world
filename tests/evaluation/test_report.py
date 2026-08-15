from drive_vla_world.evaluation.report import build_report


def test_report_keeps_sources_separate_and_marks_missing_real_data():
    """Combining synthetic and real values would fabricate a benchmark score."""
    report = build_report({"synthetic": {"metrics": {"ade": {"value": 1.0}}}, "nuscenes_mini": None}, environment={"python": "3.9"})
    assert "combined score" not in report.lower()
    assert "Synthetic" in report and "nuScenes mini" in report and "acceptance incomplete" in report
