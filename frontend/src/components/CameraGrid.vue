<script setup lang="ts">
import { computed } from 'vue'
import type { CameraEntry } from '../types'

const props = defineProps<{
  cameras: Record<string, CameraEntry>
  resolver: (channel: string, entry: CameraEntry) => string | null
}>()

const CHANNEL_ORDER = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

const cells = computed(() =>
  CHANNEL_ORDER.map((channel) => ({
    channel,
    url: props.cameras[channel] ? props.resolver(channel, props.cameras[channel]) : null,
  })),
)
</script>

<template>
  <div class="camera-grid">
    <figure v-for="cell in cells" :key="cell.channel" :data-channel="cell.channel">
      <figcaption>{{ cell.channel }}</figcaption>
      <img v-if="cell.url" :src="cell.url" :alt="cell.channel" />
      <div v-else class="missing">no camera artifact</div>
    </figure>
  </div>
</template>

<style scoped>
.camera-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
figure { margin: 0; }
figcaption { font-size: 11px; color: #9aa0a6; margin-bottom: 2px; }
img { width: 100%; display: block; border-radius: 4px; background: #000; }
.missing { height: 60px; display: flex; align-items: center; justify-content: center; color: #555; font-size: 11px; background: #16181c; border-radius: 4px; }
</style>
