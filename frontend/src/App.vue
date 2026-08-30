<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { api } from './api'
import { resolveSourceLabel, type ExperimentSummary, type FailureRecord, type ReplayIndex, type TracePayload } from './types'
import CameraGrid from './components/CameraGrid.vue'
import BevReplay from './components/BevReplay.vue'
import TrajectoryPanel from './components/TrajectoryPanel.vue'
import MetricTable from './components/MetricTable.vue'
import FailureGallery from './components/FailureGallery.vue'
import PipelineTrace from './components/PipelineTrace.vue'

const health = ref<{ status: string; artifact_root: string; data_root_configured: boolean } | null>(null)
const experiments = ref<ExperimentSummary[]>([])
const selectedId = ref('')
const metrics = ref<Awaited<ReturnType<typeof api.metrics>> | null>(null)
const failures = ref<FailureRecord[]>([])
const trace = ref<TracePayload | null>(null)
const replay = ref<ReplayIndex | null>(null)
const selectedSample = ref('')
const ablations = ref<Array<{ id: string; records: Array<Record<string, unknown>> }>>([])
const streamEvents = ref<Array<{ event: string; data: Record<string, unknown> }>>([])

const selectedExperiment = computed(() => experiments.value.find((item) => item.id === selectedId.value) ?? null)
const sourceLabel = computed(() => (selectedExperiment.value ? resolveSourceLabel(selectedExperiment.value) : ''))
const sample = computed(() => replay.value?.samples.find((entry) => entry.sample_token === selectedSample.value) ?? null)

function cameraResolver(channel: string, entry: { artifact_path?: string; data_path?: string }): string | null {
  if (!selectedId.value) return null
  if (entry.artifact_path) return api.cameraUrl(selectedId.value, entry.artifact_path)
  if (entry.data_path) return api.datasetImageUrl(entry.data_path)
  return null
}

async function select(id: string) {
  selectedId.value = id
  metrics.value = null; failures.value = []; trace.value = null; replay.value = null
  selectedSample.value = ''
  const experiment = experiments.value.find((item) => item.id === id)
  if (!experiment) return
  const loads = [
    api.metrics(id).then((value) => (metrics.value = value)).catch(() => {}),
    api.replay(id).then((value) => {
      replay.value = value
      selectedSample.value = value.samples[0]?.sample_token ?? ''
    }).catch(() => {}),
    api.failures(id).then((value) => (failures.value = value)).catch(() => {}),
    api.trace(id).then((value) => (trace.value = value)).catch(() => {}),
  ]
  await Promise.all(loads)
}

function runSmoke() {
  streamEvents.value = []
  api.streamRun({ steps: 6, seed: 7 }, {
    onEvent: (event, data) => streamEvents.value.push({ event, data }),
  })
}

onMounted(async () => {
  health.value = await api.health().catch(() => null)
  experiments.value = await api.experiments().catch(() => [])
  ablations.value = await api.ablations().catch(() => [])
  if (experiments.value.length) await select(experiments.value[0].id)
})
</script>

<template>
  <main class="workbench">
    <header>
      <h1>DriveVLA-World Workbench</h1>
      <p v-if="health" class="health">
        {{ health.status }} · artifact root <code>{{ health.artifact_root }}</code> ·
        {{ health.data_root_configured ? 'data root configured' : 'no data root (synthetic only)' }}
      </p>
    </header>

    <section class="selector">
      <label>Experiment
        <select :value="selectedId" @change="select(($event.target as HTMLSelectElement).value)">
          <option v-for="item in experiments" :key="item.id" :value="item.id">
            {{ item.id }} · {{ item.source_label }} · {{ item.status }}
          </option>
        </select>
      </label>
      <button @click="runSmoke">Run bounded synthetic smoke (SSE)</button>
    </section>

    <section v-if="streamEvents.length" class="stream">
      <h2>Smoke stream</h2>
      <p v-for="(item, index) in streamEvents" :key="index" :data-event="item.event">
        {{ item.event }}: {{ JSON.stringify(item.data) }}
      </p>
    </section>

    <section v-if="replay && sample" class="replay">
      <h2>Replay · {{ sample.sample_token }} <span class="badge">{{ sourceLabel }}</span></h2>
      <p class="instruction">
        instruction <code>{{ sample.instruction }}</code>
        <span class="provenance">({{ sample.instruction_provenance }})</span>
        · scene {{ sample.scene_token }}
      </p>
      <div class="grid-2">
        <CameraGrid :cameras="sample.cameras" :resolver="cameraResolver" />
        <BevReplay :sample="sample" :bev-url="(horizon: string) => api.bevUrl(selectedId, horizon, sample!.sample_token)" />
      </div>
      <TrajectoryPanel :waypoints="sample.waypoints" />
    </section>

    <section v-if="metrics" class="metrics">
      <h2>Metrics</h2>
      <MetricTable :metrics="metrics.metrics" :experiment="{ source: selectedExperiment!.source, source_label: selectedExperiment!.source_label }" />
      <p class="meta">samples {{ metrics.sample_count }} · checkpoint <code>{{ metrics.checkpoint_hash.slice(0, 12) }}</code> · split <code>{{ metrics.split_manifest_hash.slice(0, 12) }}</code></p>
    </section>

    <section class="grid-2">
      <div v-if="ablations.length">
        <h2>Ablation comparison</h2>
        <div v-for="comparison in ablations" :key="comparison.id">
          <h3>{{ comparison.id }}</h3>
          <table>
            <thead><tr><th>name</th><th>status</th><th>steps</th><th>samples</th></tr></thead>
            <tbody>
              <tr v-for="record in comparison.records" :key="String(record.name)">
                <td>{{ record.name }}</td><td>{{ record.status }}</td>
                <td>{{ record.training_steps ?? 'n/a' }}</td><td>{{ record.sample_count ?? 'n/a' }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <div>
        <h2>Failure cases</h2>
        <FailureGallery :failures="failures" />
      </div>
    </section>

    <section v-if="trace">
      <h2>Pipeline trace</h2>
      <PipelineTrace :trace="trace" />
    </section>
  </main>
</template>

<style>
body { background: #101216; color: #e8eaed; font-family: 'Segoe UI', system-ui, sans-serif; margin: 0; }
.workbench { max-width: 1080px; margin: 0 auto; padding: 20px; }
h1 { font-size: 20px; } h2 { font-size: 15px; margin-top: 22px; }
.health, .meta { color: #9aa0a6; font-size: 12px; }
.selector { display: flex; gap: 12px; align-items: end; margin: 12px 0; }
select { background: #1d2026; color: #e8eaed; border: 1px solid #2a2f36; border-radius: 6px; padding: 6px; min-width: 340px; }
button { background: #2f6fed; color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; cursor: pointer; }
.grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.badge { background: #2f6fed; padding: 2px 10px; border-radius: 10px; font-size: 12px; }
.instruction .provenance { color: #b98900; }
.stream p { margin: 2px 0; font-size: 12px; color: #cfd4da; }
table { border-collapse: collapse; }
th, td { text-align: left; padding: 4px 10px; border-bottom: 1px solid #2a2f36; font-size: 13px; }
code { background: #1d2026; padding: 1px 5px; border-radius: 4px; }
</style>
