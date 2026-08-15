from drive_vla_world.evaluation.ablations import apply_ablation, load_ablation_config


class Model:
    pass


def test_named_ablations_change_their_actual_runtime_behavior():
    """A report-only ablation would falsely attribute effects to a control."""
    model = Model()
    assert apply_ablation(model, "no_temporal").temporal_enabled is False
    assert apply_ablation(model, "no_language").language_enabled is False
    weights = apply_ablation(model, "no_world_loss").loss_weights
    assert weights["occupancy"] == 0.0 and weights["depth"] == 0.0 and weights["waypoints"] > 0


def test_configs_share_base_settings_except_the_named_ablation():
    """A changed base setting would confound an ablation comparison."""
    full = load_ablation_config("full")
    for name in ("no_temporal", "no_language", "no_world_loss"):
        config = load_ablation_config(name)
        assert config["model"] == full["model"] and config["data"] == full["data"]
        assert config["ablation"] == name


def test_config_loader_reads_the_supplied_yaml_root(tmp_path):
    """Ignoring the supplied config file would silently run the wrong experiment."""
    (tmp_path / "configs" / "ablations").mkdir(parents=True)
    (tmp_path / "configs" / "ablations" / "no_world_loss.yaml").write_text("name: no_world_loss\nablation: no_world_loss\nmodel:\n  historical_frames: 9\ndata:\n  source: synthetic\nloss_weights:\n  occupancy: 0.0\n  depth: 0.0\n  waypoints: 1.0\n")
    assert load_ablation_config("no_world_loss", tmp_path)["model"]["historical_frames"] == 9
