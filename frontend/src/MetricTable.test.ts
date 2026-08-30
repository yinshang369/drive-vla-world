import { describe, expect, it } from 'vitest'
import { mount } from '@vue/test-utils'
import MetricTable from './components/MetricTable.vue'

const syntheticMetrics = {
  occupancy_miou: { value: 0.42, validity_denominator: 8 },
  instruction_consistency_rate: { value: 0.75, validity_denominator: 8 },
  ade: { value: 1.25, validity_denominator: 8 },
}

describe('MetricTable', () => {
  it('labels synthetic metrics and never presents them as nuScenes', () => {
    const wrapper = mount(MetricTable, {
      props: {
        metrics: syntheticMetrics,
        experiment: { source: 'synthetic', source_label: 'Synthetic' },
      },
    })
    expect(wrapper.text()).toContain('Synthetic')
    expect(wrapper.text()).not.toContain('nuScenes-mini')
    expect(wrapper.find('[data-source="Synthetic"]').exists()).toBe(true)
  })

  it('renders the documented metric names including consistency rate', () => {
    const wrapper = mount(MetricTable, {
      props: {
        metrics: syntheticMetrics,
        experiment: { source: 'synthetic' },
      },
    })
    expect(wrapper.text()).toContain('instruction_consistency_rate')
    expect(wrapper.text()).toContain('occupancy_miou')
    expect(wrapper.text()).not.toContain('instruction_adherence_rate')
  })

  it('shows n/a for absent values instead of inventing numbers', () => {
    const wrapper = mount(MetricTable, {
      props: {
        metrics: { fde: { value: null, validity_denominator: 0 } },
        experiment: { source: 'nuscenes_mini' },
      },
    })
    expect(wrapper.text()).toContain('n/a')
    expect(wrapper.find('[data-source="nuScenes-mini"]').exists()).toBe(true)
  })
})
