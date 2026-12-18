/**
 * A simulator as a problem to invert: a prior over a few parameters and a program that turns parameters into one
 * observation, with no likelihood needed. `simulatorProblem` builds one from independent priors and a vectorised
 * simulator, `programSimulator` reads one off a probabilistic program (its latent sites are the parameters and its
 * observed sites the observation), and `simulatePairs` draws the (parameters, observation) pairs a method learns from.
 */

import { OmaiError } from '../../base/index.ts'
import type { Distribution, Support } from '../../dists/index.ts'
import { foldIn, type Key, key as makeKey } from '../../random/index.ts'
import {
  add,
  asTensor,
  concat,
  primalOf,
  reshape,
  sliceAxis,
  stack,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  unstack,
  type Value,
  zeros,
} from '../../tensor/index.ts'
import { type ProgramTrace, type SampleSite, seed, substitute, traceOf, uncondition } from '../handlers.ts'
import type { Model } from '../primitives.ts'

/** A prior and a simulator: what likelihood-free inference needs and no more. */
export interface SimulatorProblem {
  /** The parameters' names, one per column of `theta`. */
  readonly names: readonly string[]
  /** The support of each parameter, so that a bounded one is fitted on an unbounded scale. */
  readonly supports: readonly Support[]
  /** `n` draws of the parameters from the prior, `[n, d]`. */
  samplePrior(key: Key, n: number): Tensor
  /** One observation per row of parameters: `[n, d]` to `[n, m]`. */
  simulate(theta: Tensor, key: Key): Tensor
  /** Parameters and observations drawn together, when that is cheaper than one after the other. */
  joint?(key: Key, n: number): SimulatorPairs
  /** The log prior density of each row of parameters, `[n]`, when it is known. */
  logPrior?(theta: Tensor): Tensor
}

/** Parameters `[n, d]` and the observation simulated from each row, `[n, m]`. */
export interface SimulatorPairs {
  readonly theta: Tensor
  readonly x: Tensor
}

/** What {@link simulatorProblem} takes. */
export interface SimulatorProblemOptions {
  /** The prior of each parameter, independent and scalar, in the order of the columns of `theta`. */
  readonly priors: Readonly<Record<string, Distribution>>
  /** One observation for each row of `theta` `[n, d]`: `[n, m]` (or `[n]` for a single number). */
  readonly simulate: (theta: Tensor, key: Key) => TensorLike
}

/** A batch of observations as a matrix `[n, m]`. */
function rows(x: TensorLike, n: number, what: string): Tensor {
  const t = primalOf(asTensor(x))
  if (t.shape.length === 1 && t.shape[0] === n) return reshape(t, [n, 1]) as Tensor
  if (t.shape.length >= 2 && t.shape[0] === n) return reshape(t, [n, -1]) as Tensor
  throw new OmaiError('shape', `${what}: the simulator must return one row per row of parameters (${n} rows)`, {
    shape: [...t.shape],
  })
}

/**
 * A simulator problem from independent scalar priors and a vectorised simulator.
 *
 * @param options - The priors by parameter name and the simulator.
 * @returns The problem.
 * @throws OmaiError with code `value` for no parameters or a prior that is not a scalar law.
 * @concept simulation-based-inference
 * @index structure Simulator with a prior, for inference without a likelihood.
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { simulatorProblem, simulatePairs } from 'omai-engine/probprog/sbi'
 * import { add, broadcastTo } from 'omai-engine/tensor'
 * import { key, normal as noise } from 'omai-engine/random'
 * // Five observations of an unknown mean.
 * const problem = simulatorProblem({
 *   priors: { mean: normal(0, 1) },
 *   simulate: (theta, k) => add(broadcastTo(theta, [theta.shape[0] ?? 0, 5]), noise(k, [theta.shape[0] ?? 0, 5])),
 * })
 * simulatePairs(problem, key(0), 3).x.shape // => [3, 5]
 * ```
 */
export function simulatorProblem(options: SimulatorProblemOptions): SimulatorProblem {
  const names = Object.keys(options.priors)
  if (names.length === 0) throw new OmaiError('value', 'simulatorProblem: no parameters')
  const priors = names.map((n) => options.priors[n] as Distribution)
  for (const [i, p] of priors.entries())
    if (p.batchShape.length > 0 || p.eventShape.length > 0)
      throw new OmaiError('value', `simulatorProblem: the prior of ${names[i]} must be a scalar distribution`)
  return {
    names,
    supports: priors.map((p) => p.support),
    samplePrior: (key, n) =>
      primalOf(
        stack(
          priors.map((p, i) => p.sample(foldIn(key, i), [n])),
          1,
        ),
      ),
    simulate: (theta, key) => rows(options.simulate(theta, key), theta.shape[0] ?? 0, 'simulatorProblem'),
    logPrior: (theta) =>
      primalOf(
        priors.reduce<Value>(
          (acc, p, i) => add(acc, p.logProb(sum(take(theta, [i], 1), 1))),
          zeros([theta.shape[0] ?? 0]),
        ),
      ) as Tensor,
  }
}

/**
 * Draws of the parameters from the prior and of one observation from each.
 *
 * @param problem - The simulator problem.
 * @param key - The randomness.
 * @param n - How many pairs.
 * @returns `theta` `[n, d]` and `x` `[n, m]`.
 * @concept simulation-based-inference
 * @example
 * ```ts
 * import { uniform } from 'omai-engine/dists'
 * import { simulatorProblem, simulatePairs } from 'omai-engine/probprog/sbi'
 * import { key } from 'omai-engine/random'
 * import { square } from 'omai-engine/tensor'
 * const problem = simulatorProblem({ priors: { a: uniform(-1, 1) }, simulate: (theta) => square(theta) })
 * simulatePairs(problem, key(0), 4).theta.shape // => [4, 1]
 * ```
 */
export function simulatePairs(problem: SimulatorProblem, key: Key, n: number): SimulatorPairs {
  if (problem.joint !== undefined) return problem.joint(key, n)
  const theta = problem.samplePrior(foldIn(key, 0), n)
  return { theta, x: rows(problem.simulate(theta, foldIn(key, 1)), n, 'simulatePairs') }
}

/** The options of {@link programSimulator}. */
export interface ProgramSimulatorOptions {
  /** The latent sites to infer (default every latent sample site); the others are integrated out by the simulation. */
  readonly parameters?: readonly string[]
}

interface Column {
  readonly site: string
  readonly name: string
  readonly offset: number
  readonly support: Support
}

/** The bounds of one element of a support whose bounds are arrays. */
function elementSupport(support: Support, offset: number, size: number, site: string): Support {
  const at = (v: Value): number => {
    const flat = toFlat(primalOf(v))
    return flat[flat.length === size ? offset : 0] as number
  }
  switch (support.kind) {
    case 'interval':
      return { kind: 'interval', low: asTensor(at(support.low)), high: asTensor(at(support.high)) }
    case 'greaterThan':
      return { kind: 'greaterThan', low: asTensor(at(support.low)) }
    case 'lessThan':
      return { kind: 'lessThan', high: asTensor(at(support.high)) }
    case 'real':
    case 'positive':
    case 'nonNegative':
    case 'unitInterval':
    case 'circular':
      return support
    default:
      throw new OmaiError(
        'not-implemented',
        `programSimulator: the site ${site} has the support ${support.kind}; each parameter must be a number of its own`,
      )
  }
}

/**
 * A probabilistic program read as a simulator: its latent sites are the parameters (drawn from their priors as the
 * program says) and its observed sites, flattened in the order the program writes them, are the observation. The
 * values observed in `data` are ignored: every simulation draws them afresh. The supports of the parameters are read
 * from one run of the program.
 *
 * @param model - The program.
 * @param data - Its data.
 * @param options - Which latent sites to infer.
 * @returns The problem, with `joint` drawing pairs by running the program once per pair.
 * @throws OmaiError with code `value` for a program with no latent or no observed site.
 * @concept simulation-based-inference
 * @index function A probabilistic program read as a simulator for likelihood-free inference.
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { observe, plate, sample } from 'omai-engine/probprog'
 * import { programSimulator, simulatePairs } from 'omai-engine/probprog/sbi'
 * import { key } from 'omai-engine/random'
 * const model = () => {
 *   const mu = sample('mu', normal(0, 1))
 *   plate('n', 3, () => observe('y', normal(mu, 1), [0, 0, 0]))
 * }
 * const problem = programSimulator(model, undefined)
 * const pairs = simulatePairs(problem, key(0), 2)
 * pairs.x.shape // => [2, 3]
 * problem.names // => ['mu']
 * ```
 */
export function programSimulator<D = void>(
  model: Model<D>,
  data: D,
  options: ProgramSimulatorOptions = {},
): SimulatorProblem {
  const probe = traceOf(seed(model, makeKey(0)), data)
  const sites = [...probe.sites.values()].filter((s): s is SampleSite => s.type === 'sample' && !s.isFactor)
  const latent = sites.filter((s) => !s.isObserved && (options.parameters?.includes(s.name) ?? true))
  const observed = sites.filter((s) => s.isObserved).map((s) => s.name)
  if (latent.length === 0) throw new OmaiError('value', 'programSimulator: the program has no latent site to infer')
  if (observed.length === 0) throw new OmaiError('value', 'programSimulator: the program observes nothing')
  const columns: Column[] = []
  const shapes = new Map<string, readonly number[]>()
  for (const s of latent) {
    const shape = s.value.shape
    const size = shape.reduce((a, b) => a * b, 1)
    shapes.set(s.name, shape)
    for (let j = 0; j < size; j++)
      columns.push({
        site: s.name,
        name: shape.length === 0 ? s.name : `${s.name}[${j}]`,
        offset: j,
        support: elementSupport(s.fn.support, j, size, s.name),
      })
  }
  const valuesOf = (trace: ProgramTrace, names: readonly string[]): Value =>
    concat(
      names.map((name) => {
        const s = trace.sites.get(name)
        if (s === undefined || s.type !== 'sample')
          throw new OmaiError('value', `programSimulator: a run has no site ${name}`)
        return reshape(primalOf(s.value), [-1])
      }),
      0,
    )
  const latentNames = latent.map((s) => s.name)
  const free = uncondition(model)
  const stackRows = (list: readonly Value[]): Tensor => primalOf(stack(list, 0))
  const joint = (key: Key, n: number): SimulatorPairs => {
    const theta: Value[] = []
    const x: Value[] = []
    for (let i = 0; i < n; i++) {
      const t = traceOf(seed(free, foldIn(key, i)), data)
      theta.push(valuesOf(t, latentNames))
      x.push(valuesOf(t, observed))
    }
    return { theta: stackRows(theta), x: stackRows(x) }
  }
  const sitesAt = (row: Tensor): Record<string, Value> => {
    const out: Record<string, Value> = {}
    let at = 0
    for (const name of latentNames) {
      const shape = shapes.get(name) ?? []
      const size = shape.reduce((a, b) => a * b, 1)
      out[name] = reshape(sliceAxis(row, 0, at, at + size), shape)
      at += size
    }
    return out
  }
  return {
    names: columns.map((c) => c.name),
    supports: columns.map((c) => c.support),
    joint,
    samplePrior: (key, n) => joint(key, n).theta,
    simulate: (theta, key) =>
      stackRows(
        unstack(theta, 0).map((row, i) =>
          valuesOf(traceOf(seed(substitute(free, sitesAt(row as Tensor)), foldIn(key, i)), data), observed),
        ),
      ),
  }
}
