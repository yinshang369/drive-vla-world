import json


def _parse_sse(response) -> list:
    events = []
    for block in response.text.split("\n\n"):
        lines = [line for line in block.splitlines() if line]
        if not lines:
            continue
        event = next((line[len("event: "):] for line in lines if line.startswith("event: ")), None)
        data = next((line[len("data: "):] for line in lines if line.startswith("data: ")), None)
        events.append((event, json.loads(data) if data else None))
    return events


def test_stream_has_exactly_one_terminal_result_event(client) -> None:
    response = client.post("/runs/stream", json={"steps": 1, "seed": 7})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(response)
    assert events[0][0] == "start"
    terminal = [event for event in events if event[0] == "result"]
    assert len(terminal) == 1
    assert events[-1][0] == "result"
    assert terminal[0][1]["status"] in {"completed", "failed"}


def test_stream_rejects_unbounded_steps(client) -> None:
    assert client.post("/runs/stream", json={"steps": 999, "seed": 7}).status_code == 422
