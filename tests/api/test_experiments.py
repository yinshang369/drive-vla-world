def test_experiments_list_is_source_labelled(client) -> None:
    response = client.get("/experiments")
    assert response.status_code == 200
    records = response.json()
    assert len(records) == 1
    assert records[0]["id"] == "run-abc-1"
    assert records[0]["source_label"] == "Synthetic"
    assert records[0]["has_replay"] is True


def test_experiment_detail_and_metrics_preserve_provenance(client) -> None:
    detail = client.get("/experiments/run-abc-1").json()
    assert detail["source_label"] == "Synthetic"
    assert detail["has_evaluation"] and detail["has_replay"]
    metrics = client.get("/experiments/run-abc-1/metrics").json()
    assert metrics["metrics"]["instruction_consistency_rate"]["value"] == 0.5
    assert metrics["checkpoint_hash"] == "b" * 64


def test_replay_trajectory_and_bev_endpoints(client) -> None:
    replay = client.get("/experiments/run-abc-1/replay").json()
    assert replay["samples"][0]["sample_token"] == "sample-0"
    trajectory = client.get("/experiments/run-abc-1/trajectory/sample-0").json()
    assert trajectory["waypoints"]["target"] == [[1.0, 0.5]]
    assert trajectory["instruction_provenance"] == "fixture_authored"
    bev = client.get("/experiments/run-abc-1/bev/current/sample-0")
    assert bev.status_code == 200
    assert bev.content.startswith(b"\x89PNG")
    missing = client.get("/experiments/run-abc-1/bev/future_9/sample-0")
    assert missing.status_code == 404


def test_failures_trace_and_camera_image(client) -> None:
    failures = client.get("/experiments/run-abc-1/failures").json()
    assert failures[0]["sample_token"] == "s0"
    trace = client.get("/experiments/run-abc-1/trace").json()
    assert trace["events"][-1] == "result"
    image = client.get("/experiments/run-abc-1/image", params={"path": "replay/sample-0/CAM_FRONT.png"})
    assert image.status_code == 200 and image.content.startswith(b"\x89PNG")
    assert client.get("/experiments/missing-run").status_code == 404


def test_datasets_summary_groups_by_label_without_mixing(client) -> None:
    summary = client.get("/datasets/summary").json()
    assert summary["labels"] == {"Synthetic": 1}
