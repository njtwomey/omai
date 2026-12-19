/**
 * Is an amortised posterior calibrated? It answers for any observation at once, so it can be checked on hundreds of
 * simulated ones: `sbcOfPosterior` hands `sbc` and `sbcMethod` their simulator, fit and share (the ranks of each
 * parameter must be uniform), and `expectedCoverage` reads from an `sbcMethod` run how often the true parameters fall
 * inside the highest-density region of each level, which looks at all the parameters together.
 */

import { OmaiError } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import type { Key } from '../../random/index.ts'
import { greater, item, mean, mul, primalOf, sliceAxis, type Tensor, tensor, toFlat } from '../../tensor/index.ts'
import { session } from '../../trace/index.ts'
import type { SbcSimulation } from '../validation/sbc.ts'
import { type Coverage, sbcMethod } from '../validation/sbc-method.ts'
import type { NeuralPosterior } from './npe.ts'
import { type SimulatorProblem, simulatePairs } from './problem.ts'

/** What calibration needs of a posterior: the draws and the log density at any observation. */
export type AmortisedPosterior = Pick<NeuralPosterior, 'sample' | 'logProb'>

export type { Coverage } from '../validation/sbc-method.ts'

/** The simulator and the fit that `sbc` and `sbcMethod` take, and the share `sbcMethod` reads coverage from. */
export interface PosteriorSbc {
  /** One draw of the parameters from the prior and of the observation from it. */
  readonly simulate: (key: Key) => SbcSimulation<Tensor>
  /** `draws` posterior draws of each parameter at the observation. */
  readonly fit: (x: Tensor, key: Key) => Readonly<Record<string, ArrayLike<number>>>
  /** The posterior mass with a higher density than the true parameters at the observation, over `draws` draws. */
  readonly share: (x: Tensor, truth: Readonly<Record<string, number>>, key: Key) => number
}

/**
 * The simulator and the fit of simulation-based calibration for a posterior over a simulator problem, to spread into
 * `sbc` (all the replications at once) or `sbcMethod` (one per step, watched).
 *
 * @param problem - The prior and the simulator.
 * @param posterior - The posterior to check.
 * @param draws - The posterior draws per replication (default 63): at least the `numRanks` of the check.
 * @returns `simulate`, `fit` and `share`.
 * @concept posterior-validation
 * @index function Simulation-based calibration of an amortised posterior on its own simulator.
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { sbc } from 'omai-engine/probprog/validation'
 * import { sbcOfPosterior, simulatorProblem } from 'omai-engine/probprog/sbi'
 * import { key, normal as noise } from 'omai-engine/random'
 * import { add, mul, sum, take, zeros } from 'omai-engine/tensor'
 * // m ~ N(0, 1), x ~ N(m, 1): the exact posterior is N(x / 2, 1 / 2), and it is calibrated.
 * const problem = simulatorProblem({ priors: { m: normal(0, 1) }, simulate: (t, k) => add(t, noise(k, t.shape)) })
 * const exact = {
 *   sample: (k, x, n) => add(mul(x, 0.5), noise(k, [n, 1], { scale: Math.SQRT1_2 })),
 *   logProb: (theta) => zeros([theta.shape[0]]),
 * }
 * const options = { replications: 100, numRanks: 63, nullSimulations: 500, key: key(1) }
 * sbc({ ...sbcOfPosterior(problem, exact), ...options }).passes // => true
 * ```
 */
export function sbcOfPosterior(problem: SimulatorProblem, posterior: AmortisedPosterior, draws = 63): PosteriorSbc {
  return {
    simulate: (key) => {
      const { theta, x } = simulatePairs(problem, key, 1)
      const values = toFlat(theta)
      return {
        data: primalOf(sliceAxis(x, 0, 0, 1)) as Tensor,
        truth: Object.fromEntries(problem.names.map((name, j) => [name, values[j] as number])),
      }
    },
    fit: (x, key) => {
      const sample = posterior.sample(key, x, draws)
      return Object.fromEntries(
        problem.names.map((name, j) => [name, toFlat(primalOf(sliceAxis(sample, 1, j, j + 1)))]),
      )
    },
    share: (x, truth, key) => {
      const sample = posterior.sample(key, x, draws)
      const theta = tensor([problem.names.map((name) => truth[name] ?? Number.NaN)])
      const above = greater(posterior.logProb(sample, x), posterior.logProb(theta, x))
      return item(mean(mul(above, 1)))
    },
  }
}

/** The options of {@link expectedCoverage}. */
export interface CoverageOptions {
  /** Simulated observations (default 200). */
  readonly replications?: number
  /** Posterior draws per observation that measure the region (default 200). */
  readonly draws?: number
  /** The credibility levels (default 0.5, 0.8, 0.9, 0.95). */
  readonly levels?: readonly number[]
  readonly key?: Key
}

/**
 * The expected coverage of an amortised posterior (Hermans et al. 2022): for simulated parameters and observations, the
 * share of the posterior mass denser than the true parameters; the truth is in the highest-density region of level `c`
 * exactly when that share is below `c`. Coverage below the level means an overconfident posterior, above it a cautious
 * one. It is a reading of an `sbcMethod` run over `sbcOfPosterior`: the same replications give the ranks of each
 * parameter, and a replication whose draws or densities are not numbers is left out (`replications` counts the rest).
 *
 * @param problem - The prior and the simulator.
 * @param posterior - The posterior to check.
 * @param options - Replications, draws, levels and the key.
 * @returns The coverage at each level.
 * @throws OmaiError with code `value` for no replications or draws.
 * @concept posterior-validation
 * @index function Expected coverage of highest-density regions of an amortised posterior.
 * @example
 * ```ts
 * import { normal } from 'omai-engine/dists'
 * import { expectedCoverage, simulatorProblem } from 'omai-engine/probprog/sbi'
 * import { key, normal as noise } from 'omai-engine/random'
 * import { add, mul, reshape, square, sub } from 'omai-engine/tensor'
 * const problem = simulatorProblem({ priors: { m: normal(0, 1) }, simulate: (t, k) => add(t, noise(k, t.shape)) })
 * const exact = {
 *   sample: (k, x, n) => add(mul(x, 0.5), noise(k, [n, 1], { scale: Math.SQRT1_2 })),
 *   logProb: (theta, x) => reshape(mul(square(sub(theta, mul(x, 0.5))), -1), [-1]),
 * }
 * const result = expectedCoverage(problem, exact, { replications: 100, levels: [0.5], key: key(0) })
 * Math.abs(result.coverage[0] - 0.5) < 0.15 // => true
 * ```
 */
export function expectedCoverage(
  problem: SimulatorProblem,
  posterior: AmortisedPosterior,
  options: CoverageOptions = {},
): Coverage {
  const replications = options.replications ?? 200
  const draws = options.draws ?? 200
  const levels = options.levels ?? [0.5, 0.8, 0.9, 0.95]
  if (replications < 1 || draws < 1)
    throw new OmaiError('value', 'expectedCoverage: replications and draws must be above 0')
  const key = resolveKey(options, 'expectedCoverage')
  const numRanks = Math.min(draws, 63)
  const method = sbcMethod({ ...sbcOfPosterior(problem, posterior, draws), numRanks, replications })
  const run = session(method, { mode: 'eager', steps: replications, key, logs: 'off' })
  return method.coverage(run.state, levels) as Coverage
}
