from drive_vla_world.evaluation.report import build_ablation_report, build_report


def test_report_keeps_sources_separate_and_marks_missing_real_data():
    """Combining synthetic and real values would fabricate a benchmark score."""
    report = build_report({"synthetic": {"metrics": {"ade": {"value": 1.0}}}, "nuscenes_mini": None}, environment={"python": "3.9"})
    assert "combined score" not in report.lower()
    assert "Synthetic" in report and "nuScenes mini" in report and "acceptance incomplete" in report


def test_ablation_report_renders_all_four_actual_provenance_records():
    records = [
        {
            "name": name,
            "source": "synthetic",
            "status": "completed",
            "config_hash": f"config-{name}",
            "checkpoint_hash": f"checkpoint-{name}",
            "split_manifest_hash": "split-hash",
            "sample_count": 1,
            "training_steps": 2,
            "caveats": ["bounded smoke evidence"],
        }
        for name in ("full", "no_temporal", "no_language", "no_world_loss")
    ]
    report = build_ablation_report(records, environment={"python": "3.9"})
    for record in records:
        assert record["name"] in report
        assert record["config_hash"] in report
        assert record["checkpoint_hash"] in report
    assert "unavailable" not in report.lower()
