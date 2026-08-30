import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import BevReplay from './components/BevReplay.vue'
import TrajectoryPanel from './components/TrajectoryPanel.vue'
import FailureGallery from './components/FailureGallery.vue'
import PipelineTrace from './components/PipelineTrace.vue'
import { resolveSourceLabel } from './types'

describe('BevReplay', () => {
  const sample = {
    sample_token: 's0',
    scene_token: 'sc0',
    instruction: 'turn left',
    instruction_provenance: 'trajectory_heuristic',
    cameras: {},
    waypoints: { predicted: [[1, 0]], target: [[1, 0.5]] },
    bev: { current: 'replay/s0/bev_current.png', future_1: 'replay/s0/bev_future_1.png' },
    metrics: {},
  }

  it('switches horizon images on selection', async () => {
    const wrapper = mount(BevReplay, {
      props: { sample, bevUrl: (horizon: string) => `img-${horizon}` },
    })
    expect(wrapper.find('[data-testid="bev-image"]').attributes('src')).toBe('img-replay/s0/bev_current.png')
    const buttons = wrapper.findAll('button')
    await buttons[1].trigger('click')
    expect(wrapper.find('[data-testid="bev-image"]').attributes('src')).toBe('img-replay/s0/bev_future_1.png')
  })
})

describe('TrajectoryPanel', () => {
  it('renders one row per ground-truth waypoint plus predicted overlay', () => {
    const wrapper = mount(TrajectoryPanel, {
      props: {
        waypoints: {
          predicted: [[1, 0.1], [2, 0.2]],
          target: [[1, 0.5], [2, 1.0], [3, 1.5]],
        },
      },
    })
    expect(wrapper.findAll('tbody tr')).toHaveLength(3)
    expect(wrapper.find('polyline.target').exists()).toBe(true)
    expect(wrapper.find('polyline.predicted').exists()).toBe(true)
  })
})

describe('FailureGallery', () => {
  it('sorts failures by descending ADE', () => {
    const wrapper = mount(FailureGallery, {
      props: {
        failures: [
          { scene_token: 'a', sample_token: 'low', ade: 0.5, collision_proxy: 0, dynamic_iou: 0.1 },
          { scene_token: 'b', sample_token: 'high', ade: 9.1, collision_proxy: 0, dynamic_iou: 0.1 },
        ],
      },
    })
    const records = wrapper.findAll('[data-testid="failure-record"]')
    expect(records[0].text()).toContain('high')
  })
})

describe('PipelineTrace', () => {
  it('renders ordered trace events', () => {
    const wrapper = mount(PipelineTrace, { props: { trace: { events: ['dataset', 'forward', 'result'] } } })
    const items = wrapper.findAll('[data-testid="trace-events"] li')
    expect(items.map((item) => item.text())).toEqual(['dataset', 'forward', 'result'])
  })
})

describe('resolveSourceLabel', () => {
  it('enforces the three-way distinction without mixing', () => {
    expect(resolveSourceLabel({ source: 'synthetic' })).toBe('Synthetic')
    expect(resolveSourceLabel({ source: 'nuscenes_mini', fixture: true })).toBe('fake-native fixture')
    expect(resolveSourceLabel({ source: 'nuscenes_mini' })).toBe('nuScenes-mini')
  })
})
