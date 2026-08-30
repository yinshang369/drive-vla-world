def test_experiment_id_with_traversal_segments_is_rejected(client) -> None:
    response = client.get("/experiments/%2E%2E/metrics")
    assert response.status_code == 422


def test_experiment_id_with_invalid_characters_is_rejected(client) -> None:
    assert client.get("/experiments/%7Erootkit/metrics").status_code == 422
    assert client.get("/experiments/" + "a" * 65 + "/metrics").status_code == 422


def test_artifact_image_path_traversal_is_rejected(client) -> None:
    response = client.get("/experiments/run-abc-1/image", params={"path": "../outside.png"})
    assert response.status_code == 422
    absolute = client.get("/experiments/run-abc-1/image", params={"path": "/etc/hosts.png"})
    assert absolute.status_code == 422


def test_dataset_image_requires_configured_root_and_containment(client, artifact_root, tmp_path) -> None:
    missing_root = client.get("/datasets/image", params={"path": "samples/CAM_FRONT/x.png"})
    assert missing_root.status_code == 404
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"\x89PNG-not-really")
    leak = client.get("/datasets/image", params={"path": str(outside)})
    assert leak.status_code == 422


def test_oversized_json_is_rejected(client, artifact_root) -> None:
    big = artifact_root / "run-abc-1" / "evaluation.json"
    big.write_text("[" + "1," * (1024 * 1024 + 1) + "1]", encoding="utf-8")
    assert client.get("/experiments/run-abc-1/metrics").status_code == 413


def test_non_png_image_payload_is_rejected(client, artifact_root) -> None:
    target = artifact_root / "run-abc-1" / "replay" / "sample-0" / "bev_current.png"
    target.write_bytes(b"not-a-png")
    assert client.get("/experiments/run-abc-1/bev/current/sample-0").status_code == 422


def test_long_traces_are_bounded(client, artifact_root) -> None:
    target = artifact_root / "run-abc-1" / "trace.json"
    target.write_text('{"events": [' + ",".join(f'"{i}"' for i in range(2500)) + "]}", encoding="utf-8")
    payload = client.get("/experiments/run-abc-1/trace").json()
    assert len(payload["events"]) == 2000
    assert payload["truncated"] is True
