// HMC and NUTS take the gradient of the log density through valueAndGrad, which runs inside the arena of small tensors. Every
// transition of a chain, and a whole run with warm-up, are the same bits with the arena on and with it off (the pins of
// integrators.pins.test.ts hold in both modes too).

import { describe, expect, it } from 'vitest'
import { withArena } from '../../../testing/arena.ts'
import { hashOf } from '../../../testing/pins.ts'
import { toJson } from '../../base/index.ts'
import { foldIn, key, normal } from '../../random/index.ts'
import {
  cast,
  greater,
  isValue,
  matmul,
  mul,
  reshape,
  slice,
  softplus,
  square,
  sub,
  sum,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import type { MCMCKernel } from '../chains.ts'
import { target } from '../target.ts'
import { type HMCState, hmcKernel } from './hmc.ts'
import { nuts, nutsKernel } from './nuts.ts'

// A logistic regression on 40 points and 6 coefficients: the vectors of the model are 320 bytes, inside the arena's window.
const rows = 40
const dim = 6
const design = normal(key(1), [rows, dim])
const label = reshape(cast(greater(slice(design, [0, 0], [rows, 1]), 0), 'float64'), [rows])
const logistic = target((theta: Value) => {
  const logits = reshape(matmul(design, reshape(theta, [dim, 1])), [rows])
  return sub(sum(sub(mul(label, logits), softplus(logits))), mul(0.5, sum(square(theta))))
}, dim)
const start = new Float64Array(dim).fill(0.1)

function plain(v: unknown): unknown {
  if (isValue(v)) return { shape: v.shape, data: Float64Array.from(toFlat(v)) }
  if (Array.isArray(v)) return v.map(plain)
  if (typeof v === 'object' && v !== null && !ArrayBuffer.isView(v)) {
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)]))
  }
  return v
}

/** Every transition of a chain from `start`, as a hash of the states and infos (written without loss, -0 included). */
function chain(kernel: MCMCKernel<HMCState>, steps: number): string {
  let state = kernel.init(start)
  const out: unknown[] = []
  for (let i = 0; i < steps; i++) {
    const r = kernel.step(foldIn(key(7), i), state)
    state = r.state
    out.push({ position: state.position, logDensity: state.logDensity, grad: state.grad, info: r.info })
  }
  return hashOf(JSON.stringify(toJson(plain(out) as never)))
}

describe('the Hamiltonian samplers are bit-identical with and without the arena', () => {
  it('HMC: every transition', () => {
    const run = () => chain(hmcKernel(logistic, { stepSize: 0.1, numIntegrationSteps: 6 }), 25)
    expect(withArena(true, run)).toBe(withArena(false, run))
  })

  it('NUTS: every transition', () => {
    const run = () => chain(nutsKernel(logistic, { stepSize: 0.1 }), 25)
    expect(withArena(true, run)).toBe(withArena(false, run))
  })

  it('NUTS with window adaptation: the draws, the statistics and the tuned parameters of two chains', () => {
    const run = () => {
      const c = nuts(logistic, { key: key(5), numChains: 2, numWarmup: 40, numDraws: 30 })
      return hashOf(JSON.stringify(toJson(plain([c.draws, c.stats, c.warmup, c.parameters]) as never)))
    }
    expect(withArena(true, run)).toBe(withArena(false, run))
  })
})
