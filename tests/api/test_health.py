def test_health_reports_configured_roots(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["data_root_configured"] is True


def test_root_points_to_docs(client) -> None:
    assert client.get("/").json()["docs"] == "/docs"
