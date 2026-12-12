import { afterEach, describe, expect, it, vi } from 'vitest'
import { mountElement, resetGlobals } from './_harness.tsx'
import { Readouts } from './FigureParts.tsx'
import { TrainControls } from './TrainControls.tsx'

afterEach(resetGlobals)

describe('Readouts', () => {
  it('titles groups and marks a coloured readout', async () => {
    const m = await mountElement(
      <Readouts
        items={[
          { label: 'loss', value: 1, group: 'train', colour: 'red' },
          { label: 'error', value: 2, group: 'test' },
        ]}
      />,
    )
    expect(m.text()).toContain('train')
    expect(m.text()).toContain('test')
    expect(m.elements().filter((e) => e.tag === 'dl')).toHaveLength(2)
  })
})

describe('TrainControls', () => {
  it('trains, and stops while running when it can', async () => {
    const train = vi.fn()
    const stop = vi.fn()
    const press = async (el: Parameters<typeof mountElement>[0]): Promise<string> => {
      const m = await mountElement(el)
      const [button] = m.elements().filter((e) => e.tag === 'button')
      expect(button).toBeDefined()
      ;(button?.props as unknown as { onClick: () => void } | undefined)?.onClick()
      return m.text()
    }
    expect(await press(<TrainControls onTrain={train} />)).toContain('Train')
    expect(await press(<TrainControls onTrain={train} onStop={stop} running progress={2} />)).toContain('Stop')
    expect([train.mock.calls.length, stop.mock.calls.length]).toEqual([1, 1])
  })
})
