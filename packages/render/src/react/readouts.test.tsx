import { act, useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { inAct, mountElement, mountHook, resetGlobals } from './_harness.tsx'
import { Readouts } from './FigureParts.tsx'
import { useSettled } from './session/parts.tsx'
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

describe('the options of the training row and the readouts', () => {
  it('says Retrain after a run, fills the button while there is no current one, and places the actions', async () => {
    const primary = async (el: Parameters<typeof mountElement>[0]) => {
      const m = await mountElement(el)
      const [button] = m.elements().filter((e) => e.tag === 'button')
      return { text: m.text(), filled: button?.props['data-primary'] === true }
    }
    const noop = () => undefined
    expect((await primary(<TrainControls onTrain={noop} />)).filled).toBe(false)
    const fresh = await primary(<TrainControls onTrain={noop} trained={false} actions={<span>preset</span>} />)
    expect(fresh).toEqual({ text: expect.stringContaining('preset'), filled: true })
    const after = await primary(<TrainControls onTrain={noop} trained />)
    expect(after).toEqual({ text: expect.stringContaining('Retrain'), filled: false })
    expect((await primary(<TrainControls onTrain={noop} trained stale />)).filled).toBe(true)
  })

  it('shows declared groups in order with their notes, with or without values', async () => {
    const m = await mountElement(
      <Readouts
        columns={3}
        groups={[
          { title: 'at t', items: [{ label: 'accuracy', value: 0.9 }] },
          { title: 'probabilities', items: [], note: 'no probabilities' },
          { title: 'ranking', items: [{ label: 'AUROC', value: 0.95 }], note: 'every t' },
        ]}
      />,
    )
    const text = m.text()
    expect(text.indexOf('at t')).toBeLessThan(text.indexOf('probabilities'))
    expect(text.indexOf('probabilities')).toBeLessThan(text.indexOf('ranking'))
    expect(text).toContain('no probabilities')
    expect(text).toContain('every t')
    expect(m.elements().filter((e) => e.tag === 'dl')).toHaveLength(2)
  })
})

describe('useSettled', () => {
  it('takes at once a change that immediateWhen accepts, and waits for the others', async () => {
    vi.useFakeTimers()
    const options = { immediateWhen: (held: readonly number[], next: readonly number[]) => held.length !== next.length }
    let value: readonly number[] = [1]
    const hook = await mountHook(() => {
      const [, redraw] = useState(0)
      return { settled: useSettled(value, 100, options), redraw }
    })
    const set = (next: readonly number[]) => {
      value = next
      return inAct(() => hook.current.redraw((n) => n + 1))
    }
    await set([1, 2])
    expect(hook.current.settled).toEqual([1, 2])
    await set([1, 3])
    expect(hook.current.settled).toEqual([1, 2])
    await act(async () => {
      await vi.advanceTimersByTimeAsync(100)
    })
    expect(hook.current.settled).toEqual([1, 3])
    vi.useRealTimers()
  })
})
