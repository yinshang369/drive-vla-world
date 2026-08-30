<script setup lang="ts">
import { computed } from 'vue'

const props = defineProps<{
  waypoints: { predicted: number[][] | null; target: number[][] | null }
}>()

// Ego frame: x forward, y left.  The SVG is drawn in metres around the origin.
const SPAN = 32 // metres shown across

function toPoints(rows: number[][] | null): string {
  if (!rows) return ''
  return rows
    .map(([x, y]) => `${(SPAN / 2 + Math.max(-SPAN / 2, Math.min(SPAN / 2, y))).toFixed(2)},${(SPAN - Math.max(-SPAN / 2, Math.min(SPAN / 2, x))).toFixed(2)}`)
    .join(' ')
}

const predictedPoints = computed(() => toPoints(props.waypoints.predicted))
const targetPoints = computed(() => toPoints(props.waypoints.target))
const rows = computed(() => {
  const target = props.waypoints.target ?? []
  const predicted = props.waypoints.predicted ?? []
  return target.map((point, index) => ({
    index: index + 1,
    x: point[0],
    y: point[1],
    predicted: predicted[index] ?? null,
  }))
})
</script>

<template>
  <div class="trajectory-panel">
    <svg viewBox="0 0 32 32" data-testid="trajectory-svg">
      <line x1="16" y1="0" x2="16" y2="32" class="axis" />
      <line x1="0" y1="16" x2="32" y2="16" class="axis" />
      <polyline v-if="targetPoints" :points="targetPoints" class="target" />
      <polyline v-if="predictedPoints" :points="predictedPoints" class="predicted" />
    </svg>
    <table>
      <thead><tr><th>#</th><th>target x,y</th><th>predicted x,y</th></tr></thead>
      <tbody>
        <tr v-for="row in rows" :key="row.index">
          <td>{{ row.index }}</td>
          <td>{{ row.x.toFixed(2) }}, {{ row.y.toFixed(2) }}</td>
          <td>{{ row.predicted ? `${row.predicted[0].toFixed(2)}, ${row.predicted[1].toFixed(2)}` : 'n/a' }}</td>
        </tr>
      </tbody>
    </table>
  </div>
</template>

<style scoped>
.trajectory-panel { display: flex; gap: 12px; align-items: flex-start; }
svg { width: 200px; height: 200px; background: #14161a; border-radius: 6px; flex-shrink: 0; }
.axis { stroke: #26292f; stroke-width: 0.2; }
polyline.target { fill: none; stroke: #60dc70; stroke-width: 0.6; }
polyline.predicted { fill: none; stroke: #f06060; stroke-width: 0.6; stroke-dasharray: 1 0.6; }
table { border-collapse: collapse; font-size: 12px; }
th, td { padding: 3px 8px; border-bottom: 1px solid #2a2f36; text-align: left; }
</style>
