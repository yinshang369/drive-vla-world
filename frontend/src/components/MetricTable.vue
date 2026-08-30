<script setup lang="ts">
import { computed } from 'vue'
import type { MetricValue } from '../types'
import { resolveSourceLabel } from '../types'

const props = defineProps<{
  metrics: Record<string, MetricValue>
  experiment: { source: string; source_label?: string; fixture?: boolean }
}>()

const sourceLabel = computed(() => resolveSourceLabel(props.experiment))

const FOCUS_KEYS = [
  'occupancy_miou',
  'occupancy_miou/future',
  'dynamic_iou/vehicle',
  'dynamic_iou/pedestrian',
  'ade',
  'fde',
  'instruction_consistency_rate',
  'collision_proxy_rate',
]

const rows = computed(() => {
  const entries = Object.entries(props.metrics)
  const focus = FOCUS_KEYS.filter((key) => key in props.metrics)
  const rest = entries.filter(([key]) => !FOCUS_KEYS.includes(key))
  return [...focus.map((key) => [key, props.metrics[key]] as const), ...rest]
})
</script>

<template>
  <section class="metric-table">
    <header>
      <span class="badge" :data-source="sourceLabel">{{ sourceLabel }}</span>
      <span class="disclaimer">Metrics are source-labelled and never combined across sources.</span>
    </header>
    <table>
      <thead>
        <tr><th>metric</th><th>value</th><th>valid denominator</th></tr>
      </thead>
      <tbody>
        <tr v-for="[name, metric] in rows" :key="name">
          <td class="name">{{ name }}</td>
          <td class="value">{{ metric.value === null ? 'n/a' : metric.value.toFixed(4) }}</td>
          <td>{{ metric.validity_denominator ?? 'n/a' }}</td>
        </tr>
      </tbody>
    </table>
  </section>
</template>

<style scoped>
.badge { padding: 2px 10px; border-radius: 10px; font-weight: 600; margin-right: 10px; background: #333; color: #fff; }
.badge[data-source='Synthetic'] { background: #2f6fed; }
.badge[data-source='fake-native fixture'] { background: #b98900; }
.badge[data-source='nuScenes-mini'] { background: #2c9c5c; }
.disclaimer { color: #9aa0a6; font-size: 12px; }
table { width: 100%; border-collapse: collapse; margin-top: 8px; }
th, td { text-align: left; padding: 4px 10px; border-bottom: 1px solid #2a2f36; font-size: 13px; }
td.value { font-variant-numeric: tabular-nums; }
td.name { color: #cfd4da; }
</style>
