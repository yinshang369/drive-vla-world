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
