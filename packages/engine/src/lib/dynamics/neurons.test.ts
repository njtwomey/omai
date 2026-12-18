import { describe, expect, it } from 'vitest'
import { type Tensor, tensor, toFlat } from '../tensor/index.ts'
import { encodeState, observedRun, runAlgorithm } from '../trace/index.ts'
import { classifyFixedPoint, fieldJacobian, fixedPoints, nullclines } from './fields.ts'
import {
  fitzHughNagumoField,
  fitzHughNagumoHopf,
  fitzHughNagumoNeuron,
  hodgkinHuxleyField,
  hodgkinHuxleyGates,
  hodgkinHuxleyNeuron,
  interspikeIntervals,
  izhikevichField,
  izhikevichNeuron,
  izhikevichPresets,
  leakyIntegrateAndFireNeuron,
  lifInterspikeInterval,
  type NeuronModel,
  neuronAlgorithm,
  neuronChannels,
} from './neurons.ts'

/** The spike times of a model over a time at a step. */
const spikesOf = (model: NeuronModel, end: number, dt: number): number[] => [
  ...runAlgorithm(neuronAlgorithm(model, { dt, steps: Math.round(end / dt) }), { maxSteps: Math.round(end / dt) + 1 })
    .state.spikes,
]

describe('the Hodgkin-Huxley neuron', () => {
  it('has the gates of the squid axon at rest, finite where the rate formulas are 0 / 0', () => {
    const rest = hodgkinHuxleyGates(-65)
    expect(rest.mInf).toBeCloseTo(0.0529, 4)
    expect(rest.hInf).toBeCloseTo(0.5961, 4)
    expect(rest.nInf).toBeCloseTo(0.3177, 4)
    // alpha_m is 1 at -40 mV and alpha_n 0.1 at -55 mV, from either side.
    const alphaM = (v: number): number => {
      const g = hodgkinHuxleyGates(v)
      return g.mInf / g.tauM
    }
    expect(alphaM(-40)).toBeCloseTo(1, 12)
    expect(alphaM(-40 + 1e-4)).toBeCloseTo(1, 3)
    const alphaN = (v: number): number => {
      const g = hodgkinHuxleyGates(v)
      return g.nInf / g.tauN
    }
    expect(alphaN(-55)).toBeCloseTo(0.1, 12)
    expect(alphaN(-55 - 1e-4)).toBeCloseTo(0.1, 3)
    // The sodium gate opens with depolarisation and the potassium gate follows more slowly.
    expect(hodgkinHuxleyGates(0).mInf).toBeGreaterThan(rest.mInf)
    expect(hodgkinHuxleyGates(0).tauN).toBeGreaterThan(hodgkinHuxleyGates(0).tauM)
  })

  it('rests with no current, and its resting state is a stable equilibrium', () => {
    const model = hodgkinHuxleyNeuron()
    const run = runAlgorithm(neuronAlgorithm(model, { dt: 0.1, steps: 300 }), { maxSteps: 301 })
    expect(run.state.spikes).toEqual([])
    expect(Math.abs((run.state.y[0] ?? 0) + 65)).toBeLessThan(0.5)
    const [rest] = fixedPoints(model.field, { seeds: [model.start] })
    expect(rest?.stable).toBe(true)
    expect(toFlat(rest?.point as Tensor)[0]).toBeCloseTo(-65, 0)
  })

  it('fires above a threshold current and faster as the current grows, each spike a full action potential', () => {
    // Below the threshold for repetitive firing the cell answers the step in current with one spike at most.
    expect(spikesOf(hodgkinHuxleyNeuron({ current: 2 }), 200, 0.05)).toEqual([])
    expect(spikesOf(hodgkinHuxleyNeuron({ current: 5 }), 200, 0.05).length).toBe(1)
    const counts = [7, 10, 20].map((current) => spikesOf(hodgkinHuxleyNeuron({ current }), 100, 0.05).length)
    expect(counts[0]).toBeGreaterThan(0)
    expect(counts[1]).toBeGreaterThan(counts[0] ?? 0)
    expect(counts[2]).toBeGreaterThan(counts[1] ?? 0)
    // The potential overshoots 0 mV well beyond the threshold and the gates stay between 0 and 1.
    const out = observedRun(
      neuronAlgorithm(hodgkinHuxleyNeuron({ current: 10 }), { dt: 0.05, steps: 600 }),
      neuronChannels,
      { 'neuron/voltage': true, 'neuron/state': true },
      { maxSteps: 601 },
    )
    const volts = toFlat(out.observed['neuron/voltage'].values)
    expect(Math.max(...volts)).toBeGreaterThan(20)
    expect(Math.min(...volts)).toBeLessThan(-70)
    for (const state of out.observed['neuron/state'].values)
      for (const gate of toFlat(state).slice(1)) expect(gate).toBeGreaterThanOrEqual(0)
  })

  it('has the same spikes at a finer step, and a step that is too large ends the run as diverged', () => {
    const coarse = spikesOf(hodgkinHuxleyNeuron({ current: 10 }), 60, 0.05)
    const fine = spikesOf(hodgkinHuxleyNeuron({ current: 10 }), 60, 0.01)
    expect(coarse.length).toBe(fine.length)
    for (const [k, t] of coarse.entries()) expect(t).toBeCloseTo(fine[k] ?? 0, 3)
    // At 0.2 ms the fast sodium gate is beyond what RK4 integrates stably: the state overflows and the run stops.
    const big = runAlgorithm(neuronAlgorithm(hodgkinHuxleyNeuron({ current: 10 }), { dt: 0.2, steps: 300 }), {
      maxSteps: 301,
    })
    expect(big.status).toBe('diverged')
    expect(big.state.step).toBeLessThan(100)
  })

  it('follows a current that changes in time: silent, then a pulse, then silent', () => {
    const pulse = hodgkinHuxleyNeuron({ current: (t) => (t >= 20 && t < 60 ? 15 : 0) })
    const spikes = spikesOf(pulse, 120, 0.05)
    expect(spikes.length).toBeGreaterThan(0)
    for (const t of spikes) {
      expect(t).toBeGreaterThan(20)
      expect(t).toBeLessThan(62)
    }
  })

  it('has a field that agrees with its Jacobian at rest: every eigenvalue in the left half plane', () => {
    const model = hodgkinHuxleyNeuron()
    const eigenvalues = classifyFixedPoint(fieldJacobian(model.field, tensor([...model.start]), 0)).eigenvalues.re
    expect(Math.max(...eigenvalues)).toBeLessThan(0)
    expect(hodgkinHuxleyField({ current: 10 })(0, tensor([-65, 0.05, 0.6, 0.32])).shape).toEqual([4])
  })
})

describe('the FitzHugh-Nagumo neuron', () => {
  it('changes stability where the Jacobian has a purely imaginary pair', () => {
    const [lower, upper] = fitzHughNagumoHopf()
    expect(lower).toBeCloseTo(0.3313, 4)
    expect(upper).toBeCloseTo(1.4187, 4)
    const kind = (current: number): string => {
      const field = fitzHughNagumoField({ current })
      return fixedPoints(field, { seeds: [[-1, -0.5]] })[0]?.type ?? 'none'
    }
    expect(kind(lower - 0.05)).toBe('stable-spiral')
    expect(kind(lower + 0.05)).toBe('unstable-spiral')
    expect(kind(upper - 0.05)).toBe('unstable-spiral')
    expect(kind(upper + 0.05)).toBe('stable-spiral')
    expect(() => fitzHughNagumoHopf({ b: 20, tau: 10 })).toThrow('below 1')
  })

  it('fires with a regular period between the two currents and not outside them', () => {
    // Outside them the one excursion from the start at the origin is all there is, and the state ends at the rest.
    for (const current of [0.2, 1.6]) {
      const run = runAlgorithm(neuronAlgorithm(fitzHughNagumoNeuron({ current }), { dt: 0.05, steps: 6000 }), {
        maxSteps: 6001,
      })
      expect(run.state.spikes.length).toBeLessThanOrEqual(1)
      const [rest] = fixedPoints(fitzHughNagumoField({ current }), { seeds: [Array.from(run.state.y)] })
      const gap = toFlat(rest?.point as Tensor).map((x, i) => Math.abs(x - (run.state.y[i] ?? 0)))
      expect(Math.max(...gap)).toBeLessThan(1e-3)
    }
    const spikes = spikesOf(fitzHughNagumoNeuron({ current: 0.5 }), 400, 0.05)
    const gaps = interspikeIntervals(spikes)
    expect(gaps.length).toBeGreaterThan(5)
    // After the first turn the orbit is the limit cycle: the period no longer changes.
    const settled = gaps.slice(2)
    expect(Math.max(...settled) - Math.min(...settled)).toBeLessThan(1e-3)
  })

  it('has the cubic and the line for nullclines, crossing at the equilibrium', () => {
    const current = 0.5
    const [vNull, wNull] = nullclines(fitzHughNagumoField({ current }), [-2.5, 2.5], [-1.5, 2.5], 201)
    expect(vNull?.length).toBeGreaterThan(0)
    expect(wNull?.length).toBeGreaterThan(0)
    for (const line of vNull ?? []) {
      for (const [v, w] of line) expect(w).toBeCloseTo(v - (v * v * v) / 3 + current, 1)
    }
    for (const line of wNull ?? []) {
      for (const [v, w] of line) expect(w).toBeCloseTo((v + 0.7) / 0.8, 1)
    }
  })
})

describe('the Izhikevich neuron', () => {
  it('has the nullclines of a parabola and a line, and an equilibrium that disappears with enough current', () => {
    expect(fixedPoints(izhikevichField({ current: 0 }), { seeds: [[-70, -14]] })[0]?.stable).toBe(true)
    // The parabola 0.04 v^2 + (5 - b) v + 140 + I stops meeting the line: the discriminant (5 - b)^2 - 0.16 (140 + I) < 0.
    expect(fixedPoints(izhikevichField({ current: 30 }), { seeds: [[-70, -14]] })).toEqual([])
  })

  it('resets to c and adds d to the recovery variable at each spike', () => {
    const { a, b, c, d } = izhikevichPresets.regularSpiking
    const model = izhikevichNeuron({ a, b, c, d, current: 10 })
    const out = observedRun(
      neuronAlgorithm(model, { dt: 0.05, steps: 2000 }),
      neuronChannels,
      { 'neuron/state': true, 'neuron/spike': true },
      { maxSteps: 2001 },
    )
    const spikes = out.observed['neuron/spike'].values
    expect(spikes.length).toBeGreaterThan(2)
    const states = out.observed['neuron/state'].values
    const before = states[Math.floor((spikes[1]?.time ?? 0) / 0.05) - 1]
    const after = states[Math.ceil((spikes[1]?.time ?? 0) / 0.05)]
    // Just after a spike the potential is back near c, and the recovery variable has jumped by about d.
    expect(Math.abs(toFlat(after as Tensor)[0] ?? 0) - Math.abs(c)).toBeLessThan(2)
    expect((toFlat(after as Tensor)[1] ?? 0) - (toFlat(before as Tensor)[1] ?? 0)).toBeGreaterThan(d - 1)
  })

  it('shows the firing patterns of the paper: adaptation, no adaptation, bursts', () => {
    const intervals = (name: keyof typeof izhikevichPresets): number[] =>
      interspikeIntervals(spikesOf(izhikevichNeuron({ ...izhikevichPresets[name], current: 10 }), 400, 0.05))
    const regular = intervals('regularSpiking')
    expect(regular.at(-1)).toBeGreaterThan((regular[0] ?? 0) * 1.5)
    const fast = intervals('fastSpiking')
    expect(Math.max(...fast.slice(2)) / Math.min(...fast.slice(2))).toBeLessThan(1.2)
    // Chattering: stereotyped bursts, so the gaps are of two very different sizes.
    const chatter = intervals('chattering')
    expect(Math.max(...chatter) / Math.min(...chatter)).toBeGreaterThan(3)
  })
})

describe('the leaky integrate-and-fire neuron', () => {
  it('fires at the interval of its closed form and not below the rheobase', () => {
    const model = leakyIntegrateAndFireNeuron({ current: 2.5 })
    const spikes = spikesOf(model, 200, 0.1)
    const gaps = interspikeIntervals(spikes)
    expect(spikes[0]).toBeCloseTo(10 * Math.log(25 / 5), 5)
    for (const gap of gaps) expect(gap).toBeCloseTo(lifInterspikeInterval({ current: 2.5 }), 5)
    // The rheobase is (threshold - rest) / R = 2 nA.
    expect(lifInterspikeInterval({ current: 2 })).toBe(Number.POSITIVE_INFINITY)
    expect(spikesOf(leakyIntegrateAndFireNeuron({ current: 1.9 }), 200, 0.1)).toEqual([])
    expect(spikesOf(leakyIntegrateAndFireNeuron({ current: 2.1 }), 400, 0.1).length).toBeGreaterThan(0)
  })

  it('is held at the reset for the refractory time after a spike', () => {
    const model = leakyIntegrateAndFireNeuron({ current: 5, refractory: 5 })
    const out = observedRun(
      neuronAlgorithm(model, { dt: 0.5, steps: 120 }),
      neuronChannels,
      { 'neuron/voltage': true, 'neuron/spike': true, 'neuron/t': true },
      { maxSteps: 121 },
    )
    const first = out.observed['neuron/spike'].values[0]?.time ?? 0
    const volts = toFlat(out.observed['neuron/voltage'].values)
    const times = toFlat(out.observed['neuron/t'].values)
    for (const [k, t] of times.entries()) if (t > first && t < first + 4.9) expect(volts[k]).toBe(-70)
    expect(interspikeIntervals(spikesOf(model, 100, 0.1))[0]).toBeCloseTo(
      lifInterspikeInterval({ current: 5, refractory: 5 }),
      4,
    )
  })
})

describe('the neuron algorithm', () => {
  it('logs the time, the potential, the whole state, the spike count and the rate, and an event for each spike', () => {
    const out = observedRun(
      neuronAlgorithm(hodgkinHuxleyNeuron({ current: 10 }), { dt: 0.05, steps: 600 }),
      neuronChannels,
      'all',
      { maxSteps: 601 },
    )
    const t = toFlat(out.observed['neuron/t'].values)
    expect(t.at(-1)).toBeCloseTo(30, 10)
    expect(out.observed['neuron/state'].values[0]?.shape).toEqual([4])
    const spikes = out.observed['neuron/spike'].values
    const count = toFlat(out.observed['neuron/spikes'].values)
    expect(count.at(-1)).toBe(spikes.length)
    expect(spikes[0]?.interval).toBe(spikes[0]?.time)
    expect(spikes[1]?.interval).toBeCloseTo((spikes[1]?.time ?? 0) - (spikes[0]?.time ?? 0), 12)
    expect(toFlat(out.observed['neuron/rate'].values).at(-1)).toBeCloseTo((1000 * spikes.length) / 30, 10)
    expect(toFlat(out.observed['neuron/current'].values).every((x) => x === 10)).toBe(true)
  })

  it('is one run however it is cut: substeps change what is integrated, not what is logged, and a pause resumes', () => {
    const model = fitzHughNagumoNeuron({ current: 0.5 })
    const whole = runAlgorithm(neuronAlgorithm(model, { dt: 0.1, steps: 400 }), { maxSteps: 401 })
    const split = runAlgorithm(neuronAlgorithm(model, { dt: 0.2, steps: 200, substeps: 2 }), { maxSteps: 201 })
    expect(split.state.t).toBeCloseTo(whole.state.t, 10)
    expect(split.state.spikes.length).toBe(whole.state.spikes.length)
    const alg = neuronAlgorithm(model, { dt: 0.1, steps: 400 })
    const first = runAlgorithm(alg, { maxSteps: 150 })
    const stored = JSON.parse(JSON.stringify(encodeState(alg, first.state)))
    const resumed = runAlgorithm(alg, { maxSteps: 251, start: { state: stored, step: 150, serialised: true } })
    expect(resumed.state.spikes).toEqual(whole.state.spikes)
    expect(Array.from(resumed.state.y)).toEqual(Array.from(whole.state.y))
  })

  it('ends diverged when the state is not a number, and refuses a step or a start that cannot be used', () => {
    const run = runAlgorithm(
      neuronAlgorithm({ ...fitzHughNagumoNeuron(), start: [Number.NaN, 0] }, { dt: 1, steps: 5 }),
      {
        maxSteps: 6,
      },
    )
    expect(run.status).toBe('diverged')
    expect(() => neuronAlgorithm(fitzHughNagumoNeuron(), { dt: 0, steps: 5 })).toThrow('dt must be positive')
    expect(() => neuronAlgorithm(fitzHughNagumoNeuron(), { dt: 1, steps: 0 })).toThrow('whole numbers')
    expect(() => neuronAlgorithm(fitzHughNagumoNeuron(), { dt: 1, steps: 5, start: [1, 2, 3] })).toThrow('2 components')
  })
})
