// The optimiser state of the variational loops is a tree of tensors: every optimiser of the table gives one, the wrapper checks it
// where it leaves the optimiser, and a state that is not a tree of tensors is refused with its path.
import { describe, expect, it } from 'vitest'
import { OmaiError } from '../../../base/index.ts'
import { adam, optimisers, schedules } from '../../../optim/index.ts'
import { completeOption } from '../../../space/index.ts'
import { tensor } from '../../../tensor/index.ts'
import { type OptimiserState, optimiserState, typedOptimiser } from './optimiser-state.ts'

const params = { a: tensor([1, 2]), b: tensor(0.5) }
const grads = { a: tensor([0.1, -0.2]), b: tensor(0.3) }

describe('optimiser state', () => {
  it('is a tree of tensors for every optimiser of the table, at its start and after a step', () => {
    for (const name of optimisers.names) {
      const make = optimisers.make(completeOption(optimisers, { kind: name }))
      const optimiser = typedOptimiser(make(schedules.make(completeOption(schedules, { kind: 'constant' }))(0.05)))
      const start: OptimiserState = optimiser.init(params)
      const step = optimiser.update(grads, start, params)
      expect(step.updates, name).toBeDefined()
      expect(() => optimiserState(step.state), name).not.toThrow()
    }
  })

  it('keeps the numbers of the optimiser it wraps', () => {
    const inner = adam({ learningRate: 0.1 })
    const typed = typedOptimiser(inner)
    const a = inner.update(grads, inner.init(params), params)
    const b = typed.update(grads, typed.init(params), params)
    expect(b.updates).toEqual(a.updates)
    expect(typed.name).toBe(inner.name)
  })

  it('refuses a state with a function or a class instance in it, naming where', () => {
    expect(() => optimiserState({ count: 0, mu: { w: () => 1 } })).toThrow(/state\.mu\.w is not a tensor/)
    expect(() => optimiserState([new Map()])).toThrow(OmaiError)
    const broken = typedOptimiser({
      name: 'broken',
      init: () => ({ f: () => 1 }),
      update: (g) => ({ updates: g, state: 0 }),
    })
    expect(() => broken.init(params)).toThrow(/init\.f/)
  })

  it('accepts the leaves its links add: counts, undefined for a link with no state, strings, null', () => {
    expect(optimiserState([undefined, { count: 3 }, null, 'x', true])).toEqual([
      undefined,
      { count: 3 },
      null,
      'x',
      true,
    ])
  })
})
