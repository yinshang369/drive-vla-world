# DriveVLA-World Workbench and Interview Delivery Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a safe local experiment workbench, visual replay UI, reproducible scripts, and an evidence-aligned Chinese interview handbook.

**Architecture:** FastAPI reads bounded artifact records and streams named progress events; Vue renders camera, BEV, trajectory, metric, failure, and trace views. Documentation derives claims only from checked-in evidence summaries.

**Tech Stack:** FastAPI, Pydantic 2, Uvicorn, Vue 3, TypeScript, Vite, Vitest.

## Global Constraints

- API reads only beneath configured runtime/evidence roots and caps JSON, image, and trace sizes.
- UI labels expert, synthetic, and nuScenes-mini results separately.
- The interview handbook explains formulas, tensor shapes, trade-offs, failure cases, and honest project boundaries.
- Frontend production build and all backend/API tests must pass before handoff.

---

### Task 1: Artifact-backed FastAPI contracts

**Files:**
- Create: `src/drive_vla_world/api.py`, `service.py`, `artifact_reader.py`, `settings.py`
- Test: `tests/api/test_health.py`, `test_experiments.py`, `test_artifact_security.py`, `test_stream.py`

**Interfaces:**
- Produces: `GET /health`, `/datasets/summary`, `/experiments`, `/experiments/{id}`, `/experiments/{id}/metrics`, `/trajectory`, `/bev/{horizon}`, `/trace`; `POST /runs/stream` SSE.

- [ ] **Step 1: Write failing contract, traversal, and terminal-event tests**

```python
def test_artifact_traversal_is_rejected(client):
    response = client.get("/experiments/..%2Fsecret/metrics")
    assert response.status_code == 422

def test_stream_has_one_terminal_result(client):
    events = parse_sse(client.post("/runs/stream", json=synthetic_request()))
    assert sum(e.event == "result" for e in events) == 1
    assert events[-1].event == "result"
```

- [ ] **Step 2: Run API tests and verify missing application failure**

Run: `pytest tests/api -v`
Expected: import failures for API modules.

- [ ] **Step 3: Implement strict Pydantic schemas, resolved-root containment, byte/event caps, typed errors, artifact service, and ordered SSE**

Experiment IDs match `^[a-zA-Z0-9_-]{1,64}$`; images are at most 4 MB; JSON responses are at most 2 MB; traces expose at most 2,000 events.

- [ ] **Step 4: Run API tests**

Run: `pytest tests/api -v`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/drive_vla_world tests/api
git commit -m "feat: expose bounded experiment API"
```

### Task 2: Vue experiment and replay workbench

**Files:**
- Create: `frontend/package.json`, `vite.config.ts`, `src/main.ts`, `src/App.vue`, `src/api.ts`, `src/types.ts`
- Create: `frontend/src/components/CameraGrid.vue`, `BevReplay.vue`, `TrajectoryPanel.vue`, `MetricTable.vue`, `FailureGallery.vue`, `PipelineTrace.vue`
- Test: `frontend/src/**/*.test.ts`

**Interfaces:**
- Consumes: FastAPI JSON/SSE contracts from Task 1.
- Produces: experiment selection, horizon replay, source-labeled metrics, failure inspection, and pipeline trace.

- [ ] **Step 1: Write failing Vitest component tests**

```typescript
it('labels synthetic metrics and never presents them as nuScenes', async () => {
  const wrapper = mount(MetricTable, { props: { metrics: syntheticMetrics } })
  expect(wrapper.text()).toContain('Synthetic')
  expect(wrapper.text()).not.toContain('nuScenes mini result')
})

it('changes occupancy frame when horizon advances', async () => {
  const wrapper = mount(BevReplay, { props: { frames } })
  await wrapper.get('[data-test=next-horizon]').trigger('click')
  expect(wrapper.get('[data-test=horizon]').text()).toBe('t+1')
})
```

- [ ] **Step 2: Run frontend tests and confirm component imports fail**

Run: `npm --prefix frontend test -- --run`
Expected: failures because components do not exist.

- [ ] **Step 3: Implement typed API client, six-camera layout, canvas BEV overlay, waypoint plot, metric/ablation table, failure cards, and trace timeline**

Use semantic HTML, keyboard-operable replay controls, non-color-only legends, and explicit loading/empty/error states. Do not render server-provided HTML.

- [ ] **Step 4: Run frontend tests and production build**

Run: `npm --prefix frontend test -- --run` and `npm --prefix frontend run build`.
Expected: both exit 0 without warnings treated as errors.

- [ ] **Step 5: Commit**

```bash
git add frontend
git commit -m "feat: add DriveVLA-World replay workbench"
```

### Task 3: Windows launch scripts and process-safe smoke

**Files:**
- Create: `scripts/Start-DriveVLAWorld.ps1`, `scripts/Stop-DriveVLAWorld.ps1`, `scripts/Verify-DriveVLAWorld.ps1`
- Test: `tests/scripts/test_script_contracts.py`

**Interfaces:**
- Produces: identity-checked local backend/frontend start, stop, and complete verification commands.

- [ ] **Step 1: Write failing script-contract tests**

```python
def test_stop_script_requires_pid_executable_and_start_time():
    script = Path("scripts/Stop-DriveVLAWorld.ps1").read_text()
    assert "ExecutablePath" in script and "StartTimeUtc" in script and "InstanceId" in script
```

- [ ] **Step 2: Run contract tests and confirm files are missing**

Run: `pytest tests/scripts/test_script_contracts.py -v`
Expected: file-not-found failures.

- [ ] **Step 3: Implement dependency checks, random instance ID, port validation, health polling, PID metadata, and strict identity-matched shutdown**

The stop script must refuse termination when PID, executable path, UTC start time, role, or instance ID differs from the recorded metadata.

- [ ] **Step 4: Run start/health/stop smoke**

Run: `powershell -File scripts/Start-DriveVLAWorld.ps1`, request backend `/health` and frontend `/`, then `powershell -File scripts/Stop-DriveVLAWorld.ps1`.
Expected: both endpoints respond, only recorded processes terminate, and PID files are removed.

- [ ] **Step 5: Commit**

```bash
git add scripts tests/scripts
git commit -m "feat: add safe local launch workflow"
```

### Task 4: Evidence-aligned documentation and interview handbook

**Files:**
- Create: `README.md`, `ARCHITECTURE.md`, `METRICS.md`, `EXPERIMENTS.md`, `DEMO_SCRIPT.md`, `LIMITATIONS.md`, `RESUME.md`, `INTERVIEW.md`, `THIRD_PARTY_NOTICES.md`, `LICENSE`
- Test: `tests/docs/test_documentation.py`

**Interfaces:**
- Consumes: checked-in `eval_results/*.json`, configuration files, source interfaces.
- Produces: complete project and interview narrative without unsupported claims.

- [ ] **Step 1: Write failing documentation integrity tests**

```python
def test_resume_numbers_exist_in_evidence():
    evidence = load_all_evidence("eval_results")
    for number in numeric_claims(Path("RESUME.md").read_text()):
        assert number in evidence.numeric_values

def test_interview_handbook_covers_core_shapes_and_ablations():
    text = Path("INTERVIEW.md").read_text(encoding="utf-8")
    for phrase in ["Lift-Splat", "SE(3)", "ConvGRU", "100×100", "无时序", "无语言", "无世界模型"]:
        assert phrase in text
```

- [ ] **Step 2: Run documentation tests and confirm missing files fail**

Run: `pytest tests/docs/test_documentation.py -v`
Expected: file-not-found failures.

- [ ] **Step 3: Write project docs and a Chinese interview handbook modeled after Code Review Agent**

`INTERVIEW.md` must cover: 60-second and 3-minute introductions; tensor shapes through every stage; calibration and SE(3) derivation; lift-splat mechanics; depth supervision; temporal ego warp; ConvGRU; occupancy and trajectory losses; ADE/FDE/mIoU limitations; all four ablations; 6 GB optimization; data leakage prevention; failure cases; VLA/world-model boundaries; 25 technical questions with evidence-based answers; and honest follow-up work.

- [ ] **Step 4: Run docs tests, link scan, and full verification**

Run: `pytest -v`, `npm --prefix frontend test -- --run`, `npm --prefix frontend run build`, and `powershell -File scripts/Verify-DriveVLAWorld.ps1`.
Expected: all exit 0; real-data acceptance is explicitly marked incomplete if no nuScenes-mini artifact exists.

- [ ] **Step 5: Commit**

```bash
git add README.md ARCHITECTURE.md METRICS.md EXPERIMENTS.md DEMO_SCRIPT.md LIMITATIONS.md RESUME.md INTERVIEW.md THIRD_PARTY_NOTICES.md LICENSE tests/docs
git commit -m "docs: add DriveVLA-World interview package"
```
