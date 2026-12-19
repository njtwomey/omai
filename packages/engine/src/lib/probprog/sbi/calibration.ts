/**
 * Is an amortised posterior calibrated? It answers for any observation at once, so it can be checked on hundreds of
 * simulated ones: `sbcOfPosterior` hands `sbc` and `sbcMethod` their simulator and fit (the ranks of each parameter must
 * be uniform), and `expectedCoverage` counts how often the true parameters fall inside the highest-density region of
 * each level, which looks at all the parameters together.
 */

import { OmaiError } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import { foldIn, type Key } from '../../random/index.ts'
import { greater, mean, mul, primalOf, sliceAxis, type Tensor, toFlat } from '../../tensor/index.ts'
import type { SbcSimulation } from '../validation/sbc.ts'
import type { NeuralPosterior } from './npe.ts'
import { type SimulatorProblem, simulatePairs } from './problem.ts'

/** What calibration needs of a posterior: the draws and the log density at any observation. */
export type AmortisedPosterior = Pick<NeuralPosterior, 'sample' | 'logProb'>

/** The simulator and the fit that `sbc` and `sbcMethod` take. */
export interface PosteriorSbc {
  /** One draw of the parameters from the prior and of the observation from it. */
  readonly simulate: (key: Key) => SbcSimulation<Tensor>
  /** `draws` posterior draws of each parameter at the observation. */
  readonly fit: (x: Tensor, key: Key) => Readonly<Record<string, ArrayLike<number>>>
}

/**
 * The simulator and the fit of simulation-based calibration for a posterior over a simulator problem, to spread into
 * `sbc` (all the replications at once) or `sbcMethod` (one per step, watched).
 *
 * @param problem - The prior and the simulator.
 * @param posterior - The posterior to check.
 * @param draws - The posterior draws per replication (default 63): at least the `numRanks` of the check.
 * @returns `simulate` and `fit`.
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

/** How often the truth fell inside the highest-density region of each level. */
export interface Coverage {
  readonly levels: readonly number[]
  /** The share of replications whose truth was inside the region of that level: the level itself when calibrated. */
  readonly coverage: readonly number[]
  /** The binomial standard error of each share under calibration, `sqrt(level (1 - level) / replications)`. */
  readonly standardErrors: readonly number[]
  /** For each replication, the posterior mass with a higher density than the truth: uniform when calibrated. */
  readonly ranks: readonly number[]
  readonly replications: number
}

/**
 * The expected coverage of an amortised posterior (Hermans et al. 2022): for simulated parameters and observations, the
 * share of the posterior mass denser than the true parameters; the truth is in the highest-density region of level `c`
 * exactly when that share is below `c`. Coverage below the level means an overconfident posterior, above it a cautious
 * one.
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
  const root = resolveKey(options, 'expectedCoverage')
  const { theta, x } = simulatePairs(problem, foldIn(root, 0), replications)
  const ranks: number[] = []
  for (let r = 0; r < replications; r++) {
    const observation = primalOf(sliceAxis(x, 0, r, r + 1))
    const sample = posterior.sample(foldIn(root, r + 1), observation, draws)
    const truth = posterior.logProb(sliceAxis(theta, 0, r, r + 1), observation)
    const above = greater(posterior.logProb(sample, observation), truth)
    ranks.push(toFlat(mean(mul(above, 1)))[0] as number)
  }
  const coverage = levels.map((level) => ranks.filter((rank) => rank < level).length / replications)
  const standardErrors = levels.map((level) => Math.sqrt((level * (1 - level)) / replications))
  return { levels: [...levels], coverage, standardErrors, ranks, replications }
}
