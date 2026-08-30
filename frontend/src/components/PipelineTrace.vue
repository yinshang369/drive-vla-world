<script setup lang="ts">
import type { TracePayload } from '../types'

defineProps<{ trace: TracePayload }>()
</script>

<template>
  <div class="pipeline-trace">
    <p v-if="trace.truncated" class="truncated">Trace truncated to the first {{ trace.events.length }} events.</p>
    <ol data-testid="trace-events">
      <li v-for="(event, index) in trace.events" :key="`${event}-${index}`">{{ event }}</li>
    </ol>
  </div>
</template>

<style scoped>
.truncated { color: #b98900; font-size: 12px; }
ol { margin: 0; padding-left: 20px; font-size: 12px; color: #cfd4da; max-height: 300px; overflow: auto; }
li { padding: 1px 0; }
</style>
