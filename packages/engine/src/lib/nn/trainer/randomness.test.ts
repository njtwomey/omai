import { describe, expect, it } from 'vitest'
import { createContext, setDefaultContext } from '../../context/index.ts'
import { generate } from '../../data/index.ts'
import { moons } from '../../datasets/index.ts'
import type { LearnData } from '../../estimator/estimator.ts'
import { crossEntropy } from '../../losses/index.ts'
import { adam } from '../../optim/index.ts'
import { key } from '../../random/index.ts'
import { toFlat } from '../../tensor/index.ts'
import { ReLU } from '../module/activations.ts'
import { mlp, Sequential } from '../module/containers.ts'
import { Linear } from '../module/layers.ts'
import { Dropout } from '../module/regularisation.ts'
import { defineTrainer } from './_define-trainer.ts'

// One owner of randomness (decision D1 of the December 2026 review): a step draws only from its step key, a module
// built without a key inside a fit takes its key from the fit, and a missing key is resolved once, at the public edge.

const draw = (n: number, seed: number): LearnData => {
  const d = generate(moons, { knobs: { n, noise: 0.1 }, key: key(seed) }).data
  return { x: d.x, y: d.y }
}
const train = draw(120, 1)
// A fit keeps the network it built for a dataset object: a new object makes each fit build its own.
const fresh = (): LearnData => ({ ...train })

interface Hyper {
  readonly p: number
  readonly batch: number
}

/** A small classifier whose network is built without a key: its weights come from the fit. */
const net = defineTrainer<Hyper>({
  name: 'randomness-net',
  kind: 'classifier',
  defaults: { p: 0, batch: 30 },
  model: (_data, h) => new Sequential(new Linear(2, 8), new ReLU(), new Dropout(h.p), new Linear(8, 2)),
  objective: () => (p, t) => crossEntropy(p, t),
  optimiser: (lr) => adam({ learningRate: lr }),
  settings: (h) => ({ learningRate: 0.05, epochs: 30, batchSize: h.batch }),
})

type Params = Record<string, Record<string, unknown>>
const weightsOf = (params: unknown): number[] =>
  Object.values(params as Params).flatMap((layer) =>
    Object.values(layer).flatMap((t) => toFlat(t as Parameters<typeof toFlat>[0])),
  )
const paramsOf = (fitted: { readonly params: { readonly params: unknown } }): string =>
  JSON.stringify(fitted.params.params)
const largest = (a: readonly number[], b: readonly number[]): number =>
  Math.max(...a.map((v, i) => Math.abs(v - (b[i] ?? Number.NaN))))

/** The largest change a fork at step 10 on seed 4 makes to the weights at step 20, against the run on seed 3. */
const forkChange = (h: Partial<Hyper>): number => {
  const s = net.with(h).session(train, { key: key(3), mode: 'live' })
  s.advance({ steps: 20 })
  const fork = s.fork(10, { seed: 4 })
  fork.advance({ steps: 10 })
  return largest(weightsOf(fork.state.params), weightsOf(s.state.params))
}

describe('one owner of randomness', () => {
  it('a fork on another seed draws a new minibatch order from the fork on', () => {
    expect(forkChange({ batch: 30 })).toBeGreaterThan(1e-3)
  })

  it('a fork on another seed draws new dropout masks, and with no dropout and one batch it continues the run', () => {
    expect(forkChange({ batch: 120, p: 0.5 })).toBeGreaterThan(1e-3)
    expect(forkChange({ batch: 120, p: 0 })).toBeLessThan(1e-9)
  })

  it('a fit with an explicit key is unaffected by the default context, a module built without a key included', () => {
    const before = paramsOf(net.fit(fresh(), { key: key(3) }))
    const previous = setDefaultContext(createContext({ seed: 99 }))
    try {
      expect(paramsOf(net.fit(fresh(), { key: key(3) }))).toEqual(before)
    } finally {
      setDefaultContext(previous)
    }
  })

  it('two fits on one key in one process agree whatever ran between them', () => {
    const first = paramsOf(net.fit(fresh(), { key: key(5) }))
    // Modules built at top level draw from the default context's counter, and another fit runs on another key.
    mlp([2, 4, 2])
    new Linear(3, 3)
    net.with({ p: 0.5 }).fit(fresh(), { key: key(6) })
    expect(paramsOf(net.fit(fresh(), { key: key(5) }))).toEqual(first)
    expect(paramsOf(net.fit(fresh(), { key: key(6) }))).not.toEqual(first)
  })
})
