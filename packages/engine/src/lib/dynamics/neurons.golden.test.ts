import { describe, it } from 'vitest'
import { type GoldenFn, runFixture } from '../../testing/systems.ts'
import { fromStorage, type Tensor, tensor, toFlat, type Value } from '../tensor/index.ts'
import {
  fitzHughNagumoNeuron,
  hodgkinHuxleyNeuron,
  izhikevichNeuron,
  leakyIntegrateAndFireNeuron,
  type NeuronModel,
  type NeuronState,
  neuronAlgorithm,
} from './neurons.ts'

const quiet = { log: () => undefined, emit: () => undefined, wants: () => false } as never

/** The spike times of a run to the last time of the grid, and the states at the grid times (multiples of dt). */
function run(model: NeuronModel, dt: number, grid: readonly number[]): { spikes: Tensor; states: Value } {
  const last = grid.at(-1) ?? 0
  const total = Math.round(last / dt)
  const alg = neuronAlgorithm(model, { dt, steps: total })
  let s: NeuronState = alg.init(null as never)
  const wanted = new Map(grid.map((t, i) => [Math.round(t / dt), i]))
  const rows = new Float64Array(grid.length * s.y.length)
  for (let k = 1; k <= total; k++) {
    s = alg.step(s, quiet)
    const at = wanted.get(k)
    if (at !== undefined) rows.set(s.y, at * s.y.length)
  }
  return { spikes: tensor(s.spikes) as Tensor, states: fromStorage(rows, [grid.length, s.y.length], 'float64') }
}

/** The spike times only, to the end of a run of the given length. */
function spikesOf(model: NeuronModel, dt: number, end: number): Tensor {
  return run(model, dt, [end]).spikes
}

const number = (p: Readonly<Record<string, unknown>>, name: string): number => p[name] as number

const FNS: Readonly<Record<string, GoldenFn>> = {
  'hh-spikes': (_inputs, p) => spikesOf(hodgkinHuxleyNeuron({ current: number(p, 'current') }), number(p, 'dt'), 40),
  'hh-trace': ([grid], p) =>
    run(hodgkinHuxleyNeuron({ current: number(p, 'current') }), number(p, 'dt'), toFlat(grid as Tensor)).states,
  'fhn-spikes': (_inputs, p) => spikesOf(fitzHughNagumoNeuron({ current: number(p, 'current') }), number(p, 'dt'), 200),
  'fhn-trace': ([grid], p) =>
    run(fitzHughNagumoNeuron({ current: number(p, 'current') }), number(p, 'dt'), toFlat(grid as Tensor)).states,
  'izhikevich-spikes': (_inputs, p) => spikesOf(izhikevichNeuron(izhikevichOf(p)), number(p, 'dt'), 300),
  'izhikevich-trace': ([grid], p) =>
    run(izhikevichNeuron(izhikevichOf(p)), number(p, 'dt'), toFlat(grid as Tensor)).states,
  'lif-spikes': (_inputs, p) =>
    spikesOf(leakyIntegrateAndFireNeuron({ current: number(p, 'current') }), number(p, 'dt'), 150),
}

function izhikevichOf(p: Readonly<Record<string, unknown>>): {
  a: number
  b: number
  c: number
  d: number
  current: number
} {
  return { a: number(p, 'a'), b: number(p, 'b'), c: number(p, 'c'), d: number(p, 'd'), current: number(p, 'current') }
}

describe('dynamics/neurons against scipy.integrate and closed forms', { timeout: 60_000 }, () => {
  runFixture('dynamics/neurons', FNS, it)
})
