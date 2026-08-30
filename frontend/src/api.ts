// Thin fetch wrappers over the bounded read-only API.
import type { ExperimentSummary, ReplayIndex, ReplaySample, TracePayload, FailureRecord, MetricValue } from './types'

const BASE = '/api'

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${BASE}${path}`)
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}))
    throw new Error(detail.error ?? `${response.status} ${response.statusText}`)
  }
  return response.json() as Promise<T>
}

export const api = {
  health: () => getJson<{ status: string; artifact_root: string; data_root_configured: boolean }>('/health'),
  experiments: () => getJson<ExperimentSummary[]>('/experiments'),
  experiment: (id: string) => getJson<Record<string, unknown>>(`/experiments/${id}`),
  metrics: (id: string) =>
    getJson<{ source: string; sample_count: number; checkpoint_hash: string; split_manifest_hash: string; metrics: Record<string, MetricValue>; provenance?: Record<string, unknown>; replay_index?: string }>(`/experiments/${id}/metrics`),
  failures: (id: string) => getJson<FailureRecord[]>(`/experiments/${id}/failures`),
  trace: (id: string) => getJson<TracePayload>(`/experiments/${id}/trace`),
  replay: (id: string) => getJson<ReplayIndex>(`/experiments/${id}/replay`),
  replaySample: (id: string, sample: string) => getJson<ReplaySample>(`/experiments/${id}/replay/${sample}`),
  ablations: () => getJson<Array<{ id: string; records: Array<Record<string, unknown>>; has_report: boolean }>>('/ablations'),
  bevUrl: (id: string, horizon: string, sample: string) => `${BASE}/experiments/${id}/bev/${horizon}/${sample}`,
  cameraUrl: (id: string, relativePath: string) => `${BASE}/experiments/${id}/image?path=${encodeURIComponent(relativePath)}`,
  datasetImageUrl: (relativePath: string) => `${BASE}/datasets/image?path=${encodeURIComponent(relativePath)}`,

  streamRun(
    body: { steps: number; seed: number },
    handlers: { onEvent: (event: string, data: Record<string, unknown>) => void },
  ): { close: () => void } {
    const controller = new AbortController()
    void (async () => {
      const response = await fetch(`${BASE}/runs/stream`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(body),
        signal: controller.signal,
      })
      if (!response.body) return
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      for (;;) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        let separator = buffer.indexOf('\n\n')
        while (separator >= 0) {
          const block = buffer.slice(0, separator)
          buffer = buffer.slice(separator + 2)
          let event = 'message'
          let data = ''
          for (const line of block.split('\n')) {
            if (line.startsWith('event: ')) event = line.slice(7)
            if (line.startsWith('data: ')) data = line.slice(6)
          }
          if (data) handlers.onEvent(event, JSON.parse(data) as Record<string, unknown>)
          separator = buffer.indexOf('\n\n')
        }
      }
    })()
    return { close: () => controller.abort() }
  },
}
