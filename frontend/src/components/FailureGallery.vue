<script setup lang="ts">
import { computed } from 'vue'
import type { FailureRecord } from '../types'

const props = defineProps<{ failures: FailureRecord[] }>()

const sorted = computed(() =>
  [...props.failures].sort(
    (a, b) =>
      (b.ade ?? -1) - (a.ade ?? -1) ||
      (b.collision_proxy ?? -1) - (a.collision_proxy ?? -1),
  ),
)
</script>

<template>
  <div class="failure-gallery">
    <p v-if="!sorted.length" class="empty">No failure records were stored for this run.</p>
    <ul>
      <li v-for="record in sorted" :key="record.sample_token" data-testid="failure-record">
        <span class="token">{{ record.sample_token }}</span>
        <span class="scene">{{ record.scene_token }}</span>
        <span class="ade">ADE {{ record.ade?.toFixed(2) ?? 'n/a' }}</span>
        <span class="collision" :class="{ hit: (record.collision_proxy ?? 0) > 0 }">
          collision-proxy {{ record.collision_proxy?.toFixed(2) ?? 'n/a' }}
        </span>
      </li>
    </ul>
  </div>
</template>

<style scoped>
.empty { color: #555; }
ul { list-style: none; margin: 0; padding: 0; max-height: 320px; overflow: auto; }
li { display: flex; gap: 12px; padding: 5px 8px; border-bottom: 1px solid #22262c; font-size: 12px; align-items: baseline; }
.token { color: #e8eaed; min-width: 130px; }
.scene { color: #9aa0a6; min-width: 110px; }
.ade, .collision { font-variant-numeric: tabular-nums; color: #cfd4da; }
.collision.hit { color: #f06060; }
</style>
