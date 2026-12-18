/**
 * Models of a neuron's membrane as vector fields and as a stepped simulation: Hodgkin and Huxley's squid axon (voltage and
 * three gates), Izhikevich's two-variable model with its reset and the firing patterns of the paper, the FitzHugh-Nagumo
 * relaxation oscillator and the leaky integrate-and-fire neuron, each with an applied current that may change in time.
 * The fields are written in tensor operations, so the phase-plane tools (nullclines, fixed points and their
 * classification, streamlines) work on them; `neuronAlgorithm` integrates a model at a fixed step, finds each spike by
 * interpolating the crossing of the threshold, applies the reset of the models that have one, and logs the voltage, the
 * gates, the current, the count of spikes and every spike as an event.
 */

import { type Json, OmaiError } from '../base/index.ts'
import {
  abs,
  add,
  asTensor,
  div,
  exp,
  item,
  less,
  mul,
  sigmoid,
  split,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  tensor,
  toFlat,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type Contract,
  channels,
  defineContract,
  divergedIfNotFinite,
  event,
  type RealSteps,
  type Stepped,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannel,
  stepChannels,
  type TensorSteps,
  tensor as tensorSource,
  valueTypes,
  withContract,
} from '../trace/index.ts'
import { type ButcherTableau, RK4, rkStep } from './ode/explicit.ts'
import type { OdeVectorField } from './ode/problem.ts'

/** An applied current: a constant, or a function of the time in milliseconds. */
export type Current = number | ((t: number) => number)

const currentAt = (current: Current | undefined): ((t: number) => number) =>
  typeof current === 'function' ? current : () => current ?? 0

/** What the tape's configuration says of a current. */
const describeCurrent = (current: Current | undefined): Json =>
  typeof current === 'function' ? 'function' : (current ?? 0)

/** The components of a state vector, as scalars. */
const components = (y: Value): Value[] => split(y, y.shape[0] ?? 1).map((c) => sum(c))

/** A neuron to simulate: its field, where it starts, what a spike is and what a spike does to the state. */
export interface NeuronModel {
  /** The name of the model. */
  readonly name: string
  /** The field `dy/dt = f(t, y)` of the state; component 0 is the membrane potential. */
  readonly field: OdeVectorField
  /** The state at rest. */
  readonly start: readonly number[]
  /** The names of the components of the state, the voltage first. */
  readonly components: readonly string[]
  /** The applied current at a time. */
  readonly current: (t: number) => number
  /** A spike is the voltage rising through this value. */
  readonly threshold: number
  /** For models that reset at a spike: the state to go on from, given the state at the threshold. */
  readonly reset?: (y: readonly number[]) => readonly number[]
  /** How long after a spike the state is held at the reset (default 0). */
  readonly refractory?: number
  /** The parameters, for the tape's configuration. */
  readonly parameters: Json
}

// Hodgkin-Huxley

/** The parameters of {@link hodgkinHuxleyField}: the squid giant axon at 6.3 degrees C, in the modern sign convention. */
export interface HodgkinHuxleyParameters {
  /** The applied current in microamperes per square centimetre (default 0). */
  readonly current?: Current
  /** The membrane capacitance, microfarads per square centimetre (default 1). */
  readonly capacitance?: number
  /** The maximal sodium, potassium and leak conductances, millisiemens per square centimetre (defaults 120, 36, 0.3). */
  readonly gNa?: number
  readonly gK?: number
  readonly gLeak?: number
  /** The reversal potentials in millivolts (defaults 50, -77, -54.387). */
  readonly eNa?: number
  readonly eK?: number
  readonly eLeak?: number
}

/** `x / (1 - exp(-x / scale))`, which is `scale` at 0 where the formula is 0 / 0. */
function vtrap(x: Value, scale: number): Value {
  const near = less(abs(x), 1e-6)
  const away = where(near, 1, x)
  return where(near, scale, div(away, sub(1, exp(mul(away, -1 / scale)))))
}

/** The six rate functions of the gates at a membrane potential, per millisecond. */
function hodgkinHuxleyRates(v: Value): { [k in 'alphaM' | 'betaM' | 'alphaH' | 'betaH' | 'alphaN' | 'betaN']: Value } {
  const shifted = add(v, 65)
  return {
    alphaM: mul(vtrap(add(v, 40), 10), 0.1),
    betaM: mul(exp(mul(shifted, -1 / 18)), 4),
    alphaH: mul(exp(mul(shifted, -1 / 20)), 0.07),
    betaH: sigmoid(mul(add(v, 35), 0.1)),
    alphaN: mul(vtrap(add(v, 55), 10), 0.01),
    betaN: mul(exp(mul(shifted, -1 / 80)), 0.125),
  }
}

/**
 * The gates of the Hodgkin-Huxley membrane at a potential: the steady state of each gate and the time it takes to
 * approach it (ms).
 *
 * @param v - The membrane potential in millivolts.
 * @returns The steady states `mInf`, `hInf`, `nInf` and the time constants `tauM`, `tauH`, `tauN`.
 * @concept hodgkin-huxley
 * @index function Gate steady states and time constants of the Hodgkin-Huxley neuron.
 * @example
 * ```ts
 * import { hodgkinHuxleyGates } from 'omai-engine/dynamics'
 * const rest = hodgkinHuxleyGates(-65)
 * const steady = [rest.mInf, rest.hInf, rest.nInf]
 * steady.map((x) => Math.round(x * 1e4) / 1e4) // => [0.0529, 0.5961, 0.3177]
 * ```
 */
export function hodgkinHuxleyGates(v: number): {
  readonly mInf: number
  readonly hInf: number
  readonly nInf: number
  readonly tauM: number
  readonly tauH: number
  readonly tauN: number
} {
  const r = hodgkinHuxleyRates(asTensor(v, 'float64'))
  const at = (x: Value): number => item(x as Tensor)
  const [aM, bM, aH, bH, aN, bN] = [at(r.alphaM), at(r.betaM), at(r.alphaH), at(r.betaH), at(r.alphaN), at(r.betaN)]
  return {
    mInf: aM / (aM + bM),
    hInf: aH / (aH + bH),
    nInf: aN / (aN + bN),
    tauM: 1 / (aM + bM),
    tauH: 1 / (aH + bH),
    tauN: 1 / (aN + bN),
  }
}

/**
 * The Hodgkin-Huxley equations on `(v, m, h, n)`: the membrane potential and the sodium activation, sodium
 * inactivation and potassium activation gates, `C v' = I - gNa m^3 h (v - eNa) - gK n^4 (v - eK) - gLeak (v - eLeak)`
 * and `x' = alpha_x (1 - x) - beta_x x` for each gate. Below a current of about 6 the membrane rests near -65 mV; above
 * it fires repeatedly, faster as the current grows.
 *
 * @param parameters - The current, capacitance, conductances and reversal potentials.
 * @returns The vector field.
 * @concept hodgkin-huxley
 * @index function Hodgkin-Huxley neuron vector field.
 * @example
 * ```ts
 * import { hodgkinHuxleyField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * // At rest, with no current, the potential moves by well under a millivolt a millisecond.
 * Math.abs(toFlat(hodgkinHuxleyField()(0, tensor([-65, 0.0529, 0.5961, 0.3177])))[0] ?? 1) < 0.1 // => true
 * ```
 */
export function hodgkinHuxleyField(parameters: HodgkinHuxleyParameters = {}): OdeVectorField {
  const { capacitance = 1, gNa = 120, gK = 36, gLeak = 0.3, eNa = 50, eK = -77, eLeak = -54.387 } = parameters
  const current = currentAt(parameters.current)
  return (t, y) => {
    const [v, m, h, n] = components(y) as [Value, Value, Value, Value]
    const r = hodgkinHuxleyRates(v)
    const sodium = mul(mul(mul(mul(m, m), m), h), mul(sub(v, eNa), gNa))
    const potassium = mul(square(square(n)), mul(sub(v, eK), gK))
    const leak = mul(sub(v, eLeak), gLeak)
    const dv = mul(sub(sub(sub(current(t), sodium), potassium), leak), 1 / capacitance)
    const gate = (x: Value, a: Value, b: Value): Value => sub(mul(sub(1, x), a), mul(x, b))
    return stack([dv, gate(m, r.alphaM, r.betaM), gate(h, r.alphaH, r.betaH), gate(n, r.alphaN, r.betaN)])
  }
}

/**
 * The Hodgkin-Huxley neuron at rest, ready to simulate: it starts at -65 mV with the gates at their steady states, and a
 * spike is the potential rising through 0 mV. The sodium gate is fast, so the step must be small: 0.05 ms or less (at
 * 0.1 ms the fourth-order method overflows inside the first spike and the run ends as diverged). Repetitive firing
 * begins near 6.3 uA/cm2; just below it the cell answers the step in current with one spike.
 *
 * @param parameters - As {@link hodgkinHuxleyField}.
 * @returns The model.
 * @concept hodgkin-huxley
 * @index function Hodgkin-Huxley neuron model to simulate.
 * @example
 * ```ts
 * import { hodgkinHuxleyNeuron } from 'omai-engine/dynamics'
 * hodgkinHuxleyNeuron({ current: 10 }).components // => ['v', 'm', 'h', 'n']
 * ```
 */
export function hodgkinHuxleyNeuron(parameters: HodgkinHuxleyParameters = {}): NeuronModel {
  const rest = hodgkinHuxleyGates(-65)
  return {
    name: 'hodgkin-huxley',
    field: hodgkinHuxleyField(parameters),
    start: [-65, rest.mInf, rest.hInf, rest.nInf],
    components: ['v', 'm', 'h', 'n'],
    current: currentAt(parameters.current),
    threshold: 0,
    parameters: {
      capacitance: parameters.capacitance ?? 1,
      gNa: parameters.gNa ?? 120,
      gK: parameters.gK ?? 36,
      gLeak: parameters.gLeak ?? 0.3,
      eNa: parameters.eNa ?? 50,
      eK: parameters.eK ?? -77,
      eLeak: parameters.eLeak ?? -54.387,
      current: describeCurrent(parameters.current),
    },
  }
}

// Izhikevich

/** The parameters of {@link izhikevichField}. */
export interface IzhikevichParameters {
  /** The time scale of the recovery variable (default 0.02). */
  readonly a?: number
  /** How strongly the recovery variable follows the potential (default 0.2). */
  readonly b?: number
  /** The potential after a spike, mV (default -65). */
  readonly c?: number
  /** What a spike adds to the recovery variable (default 8). */
  readonly d?: number
  /** The applied current (default 0). */
  readonly current?: Current
}

/** The firing patterns of Izhikevich's paper, by name. */
export type IzhikevichPreset =
  | 'regularSpiking'
  | 'intrinsicallyBursting'
  | 'chattering'
  | 'fastSpiking'
  | 'lowThresholdSpiking'
  | 'thalamoCortical'
  | 'resonator'

/**
 * The parameters `a`, `b`, `c` and `d` of the cortical and thalamic firing patterns of Izhikevich (2003): regular
 * spiking with adaptation, bursts that start a train, chattering bursts, fast spiking without adaptation, low-threshold
 * spiking, thalamo-cortical and resonator neurons.
 *
 * @index table Izhikevich firing patterns by name.
 * @example
 * ```ts
 * import { izhikevichPresets } from 'omai-engine/dynamics'
 * Object.keys(izhikevichPresets).length // => 7
 * ```
 */
export const izhikevichPresets: Readonly<Record<IzhikevichPreset, Required<Omit<IzhikevichParameters, 'current'>>>> = {
  regularSpiking: { a: 0.02, b: 0.2, c: -65, d: 8 },
  intrinsicallyBursting: { a: 0.02, b: 0.2, c: -55, d: 4 },
  chattering: { a: 0.02, b: 0.2, c: -50, d: 2 },
  fastSpiking: { a: 0.1, b: 0.2, c: -65, d: 2 },
  lowThresholdSpiking: { a: 0.02, b: 0.25, c: -65, d: 2 },
  thalamoCortical: { a: 0.02, b: 0.25, c: -65, d: 0.05 },
  resonator: { a: 0.1, b: 0.26, c: -65, d: 2 },
}

/**
 * Izhikevich's quadratic neuron on `(v, u)`: `v' = 0.04 v^2 + 5 v + 140 - u + I` and `u' = a (b v - u)`. The reset (`v` to
 * `c` and `u` up by `d` when `v` reaches 30 mV) belongs to {@link izhikevichNeuron}: the field alone is the smooth part,
 * whose nullclines are a parabola and a line.
 *
 * @param parameters - `a`, `b` and the current (`c` and `d` belong to the reset).
 * @returns The vector field.
 * @concept izhikevich-neuron
 * @index function Izhikevich neuron vector field.
 * @example
 * ```ts
 * import { izhikevichField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(izhikevichField({ current: 10 })(0, tensor([-70, -14]))) // => [10, 0]
 * ```
 */
export function izhikevichField(parameters: IzhikevichParameters = {}): OdeVectorField {
  const { a = 0.02, b = 0.2 } = parameters
  const current = currentAt(parameters.current)
  return (t, y) => {
    const [v, u] = components(y) as [Value, Value]
    const dv = add(sub(add(add(mul(square(v), 0.04), mul(v, 5)), 140), u), current(t))
    return stack([dv, mul(sub(mul(v, b), u), a)])
  }
}

/**
 * Izhikevich's neuron to simulate: it starts at rest (`v = c`, `u = b c`), a spike is `v` rising through 30 mV, and
 * then `v` is set to `c` and `u` raised by `d`. The parameters of the named patterns are in {@link izhikevichPresets}.
 *
 * @param parameters - `a`, `b`, `c`, `d` and the current.
 * @returns The model.
 * @concept izhikevich-neuron
 * @index function Izhikevich neuron model to simulate.
 * @example
 * ```ts
 * import { izhikevichNeuron, izhikevichPresets } from 'omai-engine/dynamics'
 * izhikevichNeuron({ ...izhikevichPresets.fastSpiking, current: 10 }).start // => [-65, -13]
 * ```
 */
export function izhikevichNeuron(parameters: IzhikevichParameters = {}): NeuronModel {
  const { b = 0.2, c = -65, d = 8 } = parameters
  return {
    name: 'izhikevich',
    field: izhikevichField(parameters),
    start: [c, b * c],
    components: ['v', 'u'],
    current: currentAt(parameters.current),
    threshold: 30,
    reset: (y) => [c, (y[1] ?? 0) + d],
    parameters: { a: parameters.a ?? 0.02, b, c, d, current: describeCurrent(parameters.current) },
  }
}

// FitzHugh-Nagumo

/** The parameters of {@link fitzHughNagumoField}. */
export interface FitzHughNagumoParameters {
  /** The offset of the recovery variable's nullcline (default 0.7). */
  readonly a?: number
  /** The slope of the recovery variable's decay (default 0.8). */
  readonly b?: number
  /** The time scale of the recovery variable: how much slower it is (default 12.5). */
  readonly tau?: number
  /** The applied current (default 0). */
  readonly current?: Current
}

/**
 * The FitzHugh-Nagumo equations on `(v, w)`: `v' = v - v^3 / 3 - w + I` and `w' = (v + a - b w) / tau`. The potential
 * has a cubic nullcline and the slow recovery variable a line; where they cross for a current between the two values of
 * {@link fitzHughNagumoHopf} the equilibrium is unstable and the orbit settles on a limit cycle, a train of spikes.
 *
 * @param parameters - `a`, `b`, `tau` and the current.
 * @returns The vector field.
 * @concept fitzhugh-nagumo
 * @index function FitzHugh-Nagumo neuron vector field.
 * @example
 * ```ts
 * import { fitzHughNagumoField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * const rate = toFlat(fitzHughNagumoField({ current: 0.5 })(0, tensor([0, 0])))
 * rate.map((x) => Math.round(x * 1e6) / 1e6) // => [0.5, 0.056]
 * ```
 */
export function fitzHughNagumoField(parameters: FitzHughNagumoParameters = {}): OdeVectorField {
  const { a = 0.7, b = 0.8, tau = 12.5 } = parameters
  const current = currentAt(parameters.current)
  return (t, y) => {
    const [v, w] = components(y) as [Value, Value]
    const cubic = mul(mul(mul(v, v), v), 1 / 3)
    return stack([add(sub(sub(v, cubic), w), current(t)), div(sub(add(v, a), mul(w, b)), tau)])
  }
}

/**
 * The currents at which the equilibrium of the FitzHugh-Nagumo neuron changes stability (Hopf bifurcations): the
 * Jacobian's trace `1 - v^2 - b / tau` vanishes at `v = -+ sqrt(1 - b / tau)`, and the equilibrium condition gives the
 * current there. The neuron fires repeatedly for a current between the two.
 *
 * @param parameters - `a`, `b` and `tau`.
 * @returns The lower and the upper current.
 * @throws OmaiError with code `value` when `b / tau` is not below 1, where the equilibrium is never unstable.
 * @concept fitzhugh-nagumo
 * @index function Currents between which the FitzHugh-Nagumo neuron fires.
 * @example
 * ```ts
 * import { fitzHughNagumoHopf } from 'omai-engine/dynamics'
 * fitzHughNagumoHopf().map((x) => Math.round(x * 1e4) / 1e4) // => [0.3313, 1.4187]
 * ```
 */
export function fitzHughNagumoHopf(parameters: FitzHughNagumoParameters = {}): [number, number] {
  const { a = 0.7, b = 0.8, tau = 12.5 } = parameters
  if (!(b / tau < 1)) throw new OmaiError('value', 'fitzHughNagumoHopf: b / tau must be below 1')
  const s = Math.sqrt(1 - b / tau)
  const at = (v: number): number => (v + a) / b - v + (v * v * v) / 3
  return [at(-s), at(s)]
}

/**
 * The FitzHugh-Nagumo neuron to simulate, starting from the origin; a spike is `v` rising through 1.
 *
 * @param parameters - As {@link fitzHughNagumoField}.
 * @returns The model.
 * @concept fitzhugh-nagumo
 * @index function FitzHugh-Nagumo neuron model to simulate.
 * @example
 * ```ts
 * import { fitzHughNagumoNeuron } from 'omai-engine/dynamics'
 * fitzHughNagumoNeuron({ current: 0.5 }).threshold // => 1
 * ```
 */
export function fitzHughNagumoNeuron(parameters: FitzHughNagumoParameters = {}): NeuronModel {
  return {
    name: 'fitzhugh-nagumo',
    field: fitzHughNagumoField(parameters),
    start: [0, 0],
    components: ['v', 'w'],
    current: currentAt(parameters.current),
    threshold: 1,
    parameters: {
      a: parameters.a ?? 0.7,
      b: parameters.b ?? 0.8,
      tau: parameters.tau ?? 12.5,
      current: describeCurrent(parameters.current),
    },
  }
}

// Leaky integrate and fire

/** The parameters of the leaky integrate-and-fire neuron. */
export interface LeakyIntegrateAndFireParameters {
  /** The membrane time constant, ms (default 10). */
  readonly tau?: number
  /** The resting potential, mV (default -70). */
  readonly rest?: number
  /** The potential that makes a spike, mV (default -50). */
  readonly threshold?: number
  /** The potential after a spike, mV (default -70). */
  readonly reset?: number
  /** The membrane resistance, megaohms (default 10). */
  readonly resistance?: number
  /** The time after a spike with the potential held at the reset, ms (default 2). */
  readonly refractory?: number
  /** The applied current in nanoamperes (default 0). */
  readonly current?: Current
}

/**
 * The leaky integrate-and-fire neuron on `(v)`: `tau v' = rest - v + R I`, a linear field whose potential relaxes
 * towards `rest + R I`. The spike and the reset belong to the model ({@link leakyIntegrateAndFireNeuron}), not the field.
 *
 * @param parameters - The time constant, rest, resistance and current.
 * @returns The vector field.
 * @concept integrate-and-fire
 * @index function Leaky integrate-and-fire neuron vector field.
 * @example
 * ```ts
 * import { leakyIntegrateAndFireField } from 'omai-engine/dynamics'
 * import { tensor, toFlat } from 'omai-engine/tensor'
 * toFlat(leakyIntegrateAndFireField({ current: 2 })(0, tensor([-70]))) // => [2]
 * ```
 */
export function leakyIntegrateAndFireField(parameters: LeakyIntegrateAndFireParameters = {}): OdeVectorField {
  const { tau = 10, rest = -70, resistance = 10 } = parameters
  const current = currentAt(parameters.current)
  return (t, y) => div(add(sub(rest, y), resistance * current(t)), tau)
}

/**
 * The leaky integrate-and-fire neuron to simulate: it starts at rest, a spike is the potential rising through the
 * threshold, and then it is held at the reset for the refractory time.
 *
 * @param parameters - As {@link leakyIntegrateAndFireField}, with the threshold, reset and refractory time.
 * @returns The model.
 * @concept integrate-and-fire
 * @index function Leaky integrate-and-fire neuron model to simulate.
 * @example
 * ```ts
 * import { leakyIntegrateAndFireNeuron } from 'omai-engine/dynamics'
 * leakyIntegrateAndFireNeuron({ current: 2.5 }).threshold // => -50
 * ```
 */
export function leakyIntegrateAndFireNeuron(parameters: LeakyIntegrateAndFireParameters = {}): NeuronModel {
  const { tau = 10, rest = -70, threshold = -50, reset = -70, resistance = 10, refractory = 2 } = parameters
  return {
    name: 'integrate-and-fire',
    field: leakyIntegrateAndFireField(parameters),
    start: [rest],
    components: ['v'],
    current: currentAt(parameters.current),
    threshold,
    reset: () => [reset],
    refractory,
    parameters: { tau, rest, threshold, reset, resistance, refractory, current: describeCurrent(parameters.current) },
  }
}

/**
 * The time between the spikes of the leaky integrate-and-fire neuron driven by a constant current, in closed form: the
 * potential climbs from the reset towards `rest + R I`, so it takes `tau ln((rest + R I - reset) / (rest + R I -
 * threshold))` to reach the threshold, plus the refractory time. Infinite when the current is below the rheobase
 * `(threshold - rest) / R`.
 *
 * @param parameters - The neuron's parameters with a constant current.
 * @returns The interval in milliseconds.
 * @concept integrate-and-fire
 * @index function Interspike interval of the leaky integrate-and-fire neuron.
 * @example
 * ```ts
 * import { lifInterspikeInterval } from 'omai-engine/dynamics'
 * // A drive of 25 mV against a gap of 20 mV: 2 + 10 ln 5 milliseconds.
 * lifInterspikeInterval({ current: 2.5 }) // => 18.094379124341003
 * ```
 */
export function lifInterspikeInterval(
  parameters: Omit<LeakyIntegrateAndFireParameters, 'current'> & { readonly current: number },
): number {
  const { tau = 10, rest = -70, threshold = -50, reset = -70, resistance = 10, refractory = 2, current } = parameters
  const target = rest + resistance * current
  if (!(target > threshold)) return Number.POSITIVE_INFINITY
  return refractory + tau * Math.log((target - reset) / (target - threshold))
}

/**
 * The gaps between successive spike times.
 *
 * @param spikes - Spike times, ascending.
 * @returns One fewer gaps than spikes.
 * @index function Gaps between successive spike times.
 * @example
 * ```ts
 * import { interspikeIntervals } from 'omai-engine/dynamics'
 * interspikeIntervals([1, 4, 6, 12]) // => [3, 2, 6]
 * ```
 */
export function interspikeIntervals(spikes: readonly number[]): number[] {
  return spikes.slice(1).map((t, i) => t - (spikes[i] ?? 0))
}

// The simulation

/** Options of {@link neuronAlgorithm}. */
export interface NeuronOptions {
  /** The time between steps of the algorithm, ms: what the tape records at (0.05 or less for Hodgkin-Huxley). */
  readonly dt: number
  /** The steps to take. */
  readonly steps: number
  /** Integrator steps per algorithm step (default 1). */
  readonly substeps?: number
  /** The Runge-Kutta method (default RK4). */
  readonly method?: ButcherTableau
  /** A start state other than the model's rest. */
  readonly start?: TensorLike
}

/** The state of {@link neuronAlgorithm}. */
export interface NeuronState {
  /** The time, ms. */
  readonly t: number
  /** Steps taken. */
  readonly step: number
  /** The state of the neuron. */
  readonly y: readonly number[]
  /** The times of the spikes so far, ms. */
  readonly spikes: readonly number[]
  /** The time until which the state is held at its reset. */
  readonly held: number
}

/** The paths of {@link neuronAlgorithm}. */
export type NeuronPath =
  | 'neuron/t'
  | 'neuron/voltage'
  | 'neuron/current'
  | 'neuron/state'
  | 'neuron/spikes'
  | 'neuron/rate'
  | 'neuron/spike'

/** What a neuron run logs. */
export const neuronContract: Contract<NeuronState, NeuronPath> = defineContract({
  'neuron/t': scalar({ description: 'time', unit: 'ms', quantity: 'progress' }),
  'neuron/voltage': scalar({ description: 'the membrane potential', unit: 'mV' }),
  'neuron/current': scalar({ description: 'the applied current' }),
  'neuron/state': tensorSource({
    role: 'state',
    shape: ['n'],
    description: 'the whole state: the potential and the gates or recovery variable',
  }),
  'neuron/spikes': scalar({ description: 'spikes so far' }),
  'neuron/rate': scalar({ description: 'spikes per second since the start', unit: 'Hz' }),
  'neuron/spike': event({
    description: 'the potential rose through the threshold',
    context: { time: 'when, ms', interval: 'since the spike before, or since the start for the first, ms' },
  }),
})

/** One record of the `neuron/spike` channel. */
export type SpikeRecord = { readonly time: number; readonly interval: number }

/** What {@link neuronAlgorithm} writes. */
export interface NeuronChannels {
  readonly 'neuron/t': RealSteps
  readonly 'neuron/voltage': RealSteps
  readonly 'neuron/current': RealSteps
  readonly 'neuron/spikes': RealSteps
  readonly 'neuron/rate': RealSteps
  readonly 'neuron/state': TensorSteps<'float64'>
  readonly 'neuron/spike': Stepped<readonly SpikeRecord[]>
}

/**
 * The channels of {@link neuronAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { neuronChannels } from 'omai-engine/dynamics'
 * Object.keys(neuronChannels).length // => 7
 * ```
 */
export const neuronChannels: ChannelTable<NeuronChannels> = {
  'neuron/t': stepChannels.real(neuronContract['neuron/t'].description),
  'neuron/voltage': stepChannels.real(neuronContract['neuron/voltage'].description),
  'neuron/current': stepChannels.real(neuronContract['neuron/current'].description),
  'neuron/spikes': stepChannels.real(neuronContract['neuron/spikes'].description),
  'neuron/rate': stepChannels.real(neuronContract['neuron/rate'].description),
  'neuron/state': stepChannels.float64(neuronContract['neuron/state'].description, 'n'),
  'neuron/spike': stepChannel(
    neuronContract['neuron/spike'].description,
    valueTypes.record({ time: valueTypes.real(), interval: valueTypes.real() }),
  ),
}

/** The point in `[0, 1]` at which the cubic through two values and their slopes reaches `level`, by bisection. */
function crossing(v0: number, v1: number, d0: number, d1: number, level: number): number {
  const at = (s: number): number => {
    const s2 = s * s
    const s3 = s2 * s
    return (2 * s3 - 3 * s2 + 1) * v0 + (s3 - 2 * s2 + s) * d0 + (-2 * s3 + 3 * s2) * v1 + (s3 - s2) * d1
  }
  let lo = 0
  let hi = 1
  for (let i = 0; i < 60; i++) {
    const mid = 0.5 * (lo + hi)
    if (at(mid) < level) lo = mid
    else hi = mid
  }
  return hi
}

/**
 * Simulate a neuron as a stepped algorithm: the field is integrated at a fixed step by an explicit Runge-Kutta method,
 * the moment the potential rises through the threshold is found by interpolating the step's cubic, the state is carried
 * to that moment, a model with a reset is reset there and the rest of the step is integrated from it (held first for the
 * refractory time). Each step logs the time, the potential, the current, the whole state, the spikes counted and their
 * rate, and each spike is an event with its time and the interval since the one before.
 *
 * @param model - The neuron.
 * @param options - The step, the number of steps, integrator steps per step and the method.
 * @returns The algorithm; its state holds the spike times.
 * @throws OmaiError with code `value` for a non-positive step, a bad count or a start of the wrong length.
 * @concept spiking-neuron
 * @index algorithm Simulate a spiking neuron model step by step.
 * @example
 * ```ts
 * import { leakyIntegrateAndFireNeuron, neuronAlgorithm } from 'omai-engine/dynamics'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = leakyIntegrateAndFireNeuron({ current: 2.5 })
 * const run = runAlgorithm(neuronAlgorithm(model, { dt: 0.5, steps: 100 }), { maxSteps: 100 })
 * run.state.spikes.map((t) => Math.round(t * 100) / 100) // => [16.09, 34.19]
 * ```
 */
export function neuronAlgorithm(model: NeuronModel, options: NeuronOptions): Algorithm<NeuronState, NeuronPath> {
  const { dt, steps } = options
  const substeps = options.substeps ?? 1
  const method = options.method ?? RK4
  if (!(dt > 0)) throw new OmaiError('value', 'neuronAlgorithm: dt must be positive')
  if (!(Number.isInteger(steps) && steps >= 1 && Number.isInteger(substeps) && substeps >= 1))
    throw new OmaiError('value', 'neuronAlgorithm: steps and substeps must be whole numbers, one or more')
  const start = options.start === undefined ? [...model.start] : Array.from(toFlat(asTensor(options.start)))
  if (start.length !== model.start.length)
    throw new OmaiError('shape', `neuronAlgorithm: the start must have ${model.start.length} components`)
  const h = dt / substeps
  const stateOf = (y: ArrayLike<number>): Value => asTensor(Array.from(y), 'float64')
  const advance = (t: number, y: readonly number[], len: number): number[] =>
    Array.from(toFlat(rkStep(model.field, t, stateOf(y), len, method)))
  const slope = (t: number, y: readonly number[]): number => toFlat(model.field(t, stateOf(y)))[0] ?? 0

  /** From `from` to `to`, with the times of the spikes found on the way. */
  const integrate = (
    from: number,
    to: number,
    y0: readonly number[],
    held0: number,
  ): { y: number[]; held: number; spikes: number[] } => {
    let t = from
    let y = [...y0]
    let held = held0
    const spikes: number[] = []
    for (let guard = 0; t < to && guard < 1000; guard++) {
      if (t < held) {
        t = Math.min(held, to)
        continue
      }
      const next = advance(t, y, to - t)
      const crossed = (y[0] ?? 0) < model.threshold && (next[0] ?? 0) >= model.threshold
      if (!crossed) return { y: next, held, spikes }
      const len = to - t
      const s = crossing(y[0] ?? 0, next[0] ?? 0, slope(t, y) * len, slope(to, next) * len, model.threshold)
      const at = t + s * len
      spikes.push(at)
      if (model.reset === undefined) return { y: next, held, spikes }
      y = [...model.reset(at > t ? advance(t, y, at - t) : y)]
      held = at + (model.refractory ?? 0)
      t = at
    }
    return { y, held, spikes }
  }

  return {
    name: 'dynamics/neuron',
    config: { model: model.name, parameters: model.parameters, dt, steps, substeps, method: method.name } as Json,
    schema: withContract(channels({}), neuronContract),
    init: () => ({ t: 0, step: 0, y: [...start], spikes: [], held: 0 }),
    step: (s, ctx) => {
      const step = s.step + 1
      let y: readonly number[] = s.y
      let held = s.held
      let t = s.t
      const found: number[] = []
      for (let k = 1; k <= substeps; k++) {
        const to = (s.step * substeps + k) * h
        const part = integrate(t, to, y, held)
        y = part.y
        held = part.held
        found.push(...part.spikes)
        t = to
      }
      const spikes = [...s.spikes, ...found]
      let before = s.spikes.at(-1) ?? 0
      for (const time of found) {
        ctx.emit('neuron/spike', { time, interval: time - before })
        before = time
      }
      ctx.log('neuron/t', t)
      ctx.log('neuron/voltage', y[0] ?? 0)
      ctx.log('neuron/current', model.current(t))
      ctx.log('neuron/state', tensor([...y]))
      ctx.log('neuron/spikes', spikes.length)
      ctx.log('neuron/rate', (1000 * spikes.length) / t)
      return { t, step, y, spikes, held }
    },
    done: (s) => divergedIfNotFinite(s.t, s.y) ?? (s.step >= steps ? 'completed' : undefined),
    reason: (_s, _t, status) => (status === 'completed' ? `the last of ${steps} steps was taken` : undefined),
    serialise: (s) => stateToJson(s),
    deserialise: (j: Json) => stateFromJson(j) as NeuronState,
  }
}
