<script setup lang="ts">
import { computed, ref } from 'vue'
import type { ReplaySample } from '../types'

const props = defineProps<{ sample: ReplaySample; bevUrl: (horizon: string) => string }>()

const HORIZON_LABELS: Record<string, string> = {
  current: 'current',
  future_1: '+1',
  future_2: '+2',
  future_3: '+3',
}

const horizons = computed(() => Object.keys(props.sample.bev).filter((key) => key in HORIZON_LABELS))
const selected = ref('current')
const source = computed(() => props.bevUrl(props.sample.bev[selected.value] ?? selected.value))
</script>

<template>
  <div class="bev-replay">
    <div class="horizons">
      <button
        v-for="horizon in horizons"
        :key="horizon"
        :class="{ active: horizon === selected }"
        @click="selected = horizon"
      >{{ HORIZON_LABELS[horizon] }}</button>
    </div>
    <img :src="source" alt="BEV occupancy" data-testid="bev-image" />
    <p class="legend">
      <span class="dot predicted" /> predicted waypoint
      <span class="dot target" /> ground-truth waypoint
      <span class="dot vehicle" /> vehicle
      <span class="dot pedestrian" /> pedestrian
    </p>
  </div>
</template>

<style scoped>
.horizons { display: flex; gap: 6px; margin-bottom: 6px; }
button { background: #1d2026; color: #9aa0a6; border: 1px solid #2a2f36; border-radius: 6px; padding: 3px 12px; cursor: pointer; }
button.active { color: #fff; border-color: #4b93ff; }
img { width: 100%; max-width: 320px; display: block; border-radius: 6px; }
.legend { font-size: 11px; color: #9aa0a6; display: flex; gap: 12px; align-items: center; }
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; }
.dot.predicted { background: #f06060; }
.dot.target { background: #60dc70; }
.dot.vehicle { background: #d64a4a; }
.dot.pedestrian { background: #4a7ad6; }
</style>
