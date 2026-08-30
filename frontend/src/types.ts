// Shared contracts mirroring the bounded FastAPI surface.

export interface ExperimentSummary {
  id: string
  source: string
  source_label: string
  status: string
  created: string
  has_evaluation: boolean
  has_replay: boolean
}

export interface MetricValue {
  value: number | null
  numerator?: number
  validity_denominator?: number
  source?: string
}

export interface CameraEntry {
  artifact_path?: string
  data_path?: string
}

export interface ReplaySample {
  sample_token: string
  scene_token: string
  instruction: string
  instruction_provenance: string
  cameras: Record<string, CameraEntry>
  waypoints: { predicted: number[][] | null; target: number[][] | null }
  bev: Record<string, string>
  metrics: Record<string, number | null>
}

export interface ReplayIndex {
  schema_version: number
  source: string
  source_label: string
  config_hash: string
  instruction_provenance: string
  samples: ReplaySample[]
}

export interface FailureRecord {
  scene_token: string
  sample_token: string
  ade: number | null
  collision_proxy: number | null
  dynamic_iou: number | null
}

export interface TracePayload {
  events: string[]
  truncated?: boolean
}

// The three-way source distinction is enforced in the UI layer: a run may be
// labelled Synthetic, fake-native fixture, or nuScenes-mini - never mixed.
export const SOURCE_LABELS = ['Synthetic', 'fake-native fixture', 'nuScenes-mini'] as const
export type SourceLabel = (typeof SOURCE_LABELS)[number]

export function resolveSourceLabel(experiment: { source: string; source_label?: string; fixture?: boolean }): SourceLabel {
  if (experiment.source === 'synthetic') return 'Synthetic'
  if (experiment.fixture === true || experiment.source_label === 'fake-native fixture') return 'fake-native fixture'
  if (experiment.source === 'nuscenes_mini') return 'nuScenes-mini'
  return 'nuScenes-mini'
}
