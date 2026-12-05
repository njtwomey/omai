// Every draw and every recorded state of the Hamiltonian samplers, pinned bit for bit: the integrators, the metrics, the
// momentum draws, HMC and NUTS (the tree building, the U-turn checks and the progressive sampling) and the window
// adaptation. The vector helpers work in place and through the shared BLAS kernels; none of that may move a number.
// The pins were taken from the code before that work.

import { describe, expect, it } from 'vitest'
import { bitExact, hashOf } from '../../../testing/pins.ts'
import { toJson } from '../../base/index.ts'
import { foldIn, key } from '../../random/index.ts'
import {
  add,
  asTensor,
  div,
  eye,
  isValue,
  linspace,
  mul,
  neg,
  square,
  sum,
  tensor,
  toFlat,
  type Value,
} from '../../tensor/index.ts'
import type { MCMCKernel } from '../chains.ts'
import { numericTarget, target } from '../target.ts'
import { type HMCState, hmcKernel } from './hmc.ts'
import { euclideanMetric, hamiltonianTrajectory, integrator, integratorState, leapfrog } from './integrators.ts'
import { nuts, nutsKernel } from './nuts.ts'

const dim = 4
const scales = toFlat(linspace(0.5, 2, dim))
const logp = (x: Float64Array): number => {
  let s = 0
  for (let i = 0; i < dim; i++) s -= 0.5 * ((x[i] ?? 0) / (scales[i] ?? 1)) ** 2
  return s
}
const gradp = (x: Float64Array): number[] => toFlat(div(neg(asTensor(x)), square(tensor(scales))))
const gaussian = numericTarget(logp, dim, { grad: gradp })
const quartic = target((x: Value) => neg(add(sum(mul(square(square(x)), 0.25)), mul(sum(x), 0.5))), dim)
const start = toFlat(linspace(-0.3, 0.6, dim))
const momentum = toFlat(linspace(0.8, -0.4, dim))
const diagonal = toFlat(square(tensor(scales)))
const dense = add(mul(eye(dim), 0.9), 0.05)

/** A value with its tensors as shapes and typed arrays, which `toJson` writes without loss (-0 included). */
function plain(v: unknown): unknown {
  if (isValue(v)) return { shape: v.shape, data: Float64Array.from(toFlat(v)) }
  if (Array.isArray(v)) return v.map(plain)
  if (typeof v === 'object' && v !== null && !ArrayBuffer.isView(v)) {
    return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, plain(x)]))
  }
  return v
}

/** Every transition of a chain from `start`: the state and the info, under keys folded from one key. */
function chain(kernel: MCMCKernel<HMCState>, n: number): unknown[] {
  let state = kernel.init(start)
  const out: unknown[] = []
  for (let i = 0; i < n; i++) {
    const r = kernel.step(foldIn(key(7), i), state)
    state = r.state
    out.push({ position: state.position, logDensity: state.logDensity, grad: state.grad, info: r.info })
  }
  return out
}

const runs: Record<string, () => unknown> = {
  'a leapfrog trajectory, diagonal metric': () =>
    hamiltonianTrajectory(
      leapfrog(gaussian, euclideanMetric(diagonal, dim)),
      integratorState(gaussian, start, momentum),
      0.3,
      12,
    ),
  'a Yoshida trajectory, dense metric': () =>
    hamiltonianTrajectory(
      integrator(quartic, euclideanMetric(dense, dim), 'yoshida'),
      integratorState(quartic, start, momentum),
      0.2,
      8,
    ),
  'momenta drawn with a diagonal and a dense metric': () => [
    euclideanMetric(diagonal, dim).sampleMomentum(key(3)),
    euclideanMetric(dense, dim).sampleMomentum(key(3)),
  ],
  'HMC, diagonal metric, the trajectories recorded': () =>
    chain(
      hmcKernel(gaussian, {
        stepSize: 0.25,
        numIntegrationSteps: 6,
        inverseMassMatrix: diagonal,
        recordTrajectory: true,
      }),
      12,
    ),
  'HMC, dense metric, Omelyan': () =>
    chain(
      hmcKernel(quartic, { stepSize: 0.3, numIntegrationSteps: 4, inverseMassMatrix: dense, integrator: 'omelyan' }),
      12,
    ),
  'NUTS, identity metric': () => chain(nutsKernel(gaussian, { stepSize: 0.3 }), 20),
  'NUTS, diagonal metric': () => chain(nutsKernel(gaussian, { stepSize: 0.5, inverseMassMatrix: diagonal }), 20),
  'NUTS, dense metric, McLachlan, on a target with an autodiff gradient': () =>
    chain(nutsKernel(quartic, { stepSize: 0.4, inverseMassMatrix: dense, integrator: 'mcLachlan' }), 12),
  'NUTS with divergences': () => chain(nutsKernel(gaussian, { stepSize: 3, divergenceThreshold: 2 }), 12),
  'NUTS after window adaptation': () => {
    const c = nuts(gaussian, { key: key(11), numChains: 1, numWarmup: 40, numDraws: 15 })
    return [c.draws, c.stats]
  },
}

// Taken from the code before the vector helpers changed.
const pins: Record<string, string> = {
  'a leapfrog trajectory, diagonal metric': '0af55df372385597',
  'a Yoshida trajectory, dense metric': 'a8724c531113ddbf',
  'momenta drawn with a diagonal and a dense metric': '8780ef3e089e5c04',
  'HMC, diagonal metric, the trajectories recorded': '8d0a2ab3055fc46d',
  'HMC, dense metric, Omelyan': '7ba2c7febcd353fc',
  'NUTS, identity metric': '2c625db8436c2548',
  'NUTS, diagonal metric': 'e47fdf94f1f39b40',
  'NUTS, dense metric, McLachlan, on a target with an autodiff gradient': '40450636e343fea4',
  'NUTS with divergences': '7bb8c2d405ec770a',
  'NUTS after window adaptation': 'f996cf292b3f6321',
}

describe.skipIf(!bitExact)('Hamiltonian samplers pinned bit for bit', () => {
  for (const [name, run] of Object.entries(runs)) {
    it(name, () => {
      expect(hashOf(JSON.stringify(toJson(plain(run()) as never)))).toBe(pins[name])
    })
  }
})
