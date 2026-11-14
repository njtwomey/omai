/**
 * What a target of the variational suite is, and how one is declared. A target is a posterior with an answer that does not come
 * from the method under test and a stated difficulty: a model (a spec bound to its data, or a program), the quantities it asks
 * about, a reference (an exact closed form, a quadrature, an analytic marginal or a stored run of a sampler with its
 * provenance, never a variational fit), the difficulty tags, a tolerance rung with its reason, and the expectations that say
 * which settings are declared to differ from the reference, by how much and why (a mean-field guide on a correlated Gaussian is
 * narrower by a known factor; a point mass has no spread by design). `defineViTarget` checks a declaration when it is built and
 * returns it frozen, so a wrong target fails when its file loads. The reference is computed when asked and kept for the process.
 */

import { OmaiError } from '../../../base/index.ts'
import type { Tensor } from '../../../tensor/index.ts'
import type { Config } from '../../../trace/index.ts'
import type { BenchmarkModel, BenchmarkTruth, TruthKind } from '../../models/benchmark.ts'
import type { ViSettingSelector } from './vi-settings.ts'
import type { ViTolerance } from './vi-tolerance.ts'

/**
 * The difficulty a target stands for: what makes the posterior hard for a variational fit. `conjugate` (a closed form: every
 * guide that can represent the posterior must be exact), `correlated` (strong dependence a diagonal guide cannot hold),
 * `funnel` (a scale that depends on a location), `heavy-tails`, `multimodal`, `discrete-latent`, `non-conjugate`, `constrained`
 * (a support the guide must respect), `high-dimensional`, `subsampled` (a plate so large that the fit draws batches from it, with
 * the full-data posterior as the reference), `hierarchical`, `nonparametric` (a Gaussian process) and
 * `identifiability` (a posterior over weights that determine a function but are not themselves identified).
 */
export type ViDifficulty =
  | 'conjugate'
  | 'correlated'
  | 'funnel'
  | 'heavy-tails'
  | 'multimodal'
  | 'discrete-latent'
  | 'non-conjugate'
  | 'constrained'
  | 'high-dimensional'
  | 'subsampled'
  | 'hierarchical'
  | 'nonparametric'
  | 'identifiability'

/** The difficulties in the order the suite lists them. */
export const viDifficulties: readonly ViDifficulty[] = [
  'conjugate',
  'correlated',
  'funnel',
  'heavy-tails',
  'multimodal',
  'discrete-latent',
  'non-conjugate',
  'constrained',
  'high-dimensional',
  'subsampled',
  'hierarchical',
  'nonparametric',
  'identifiability',
]

/**
 * The kind of a reference: `exact` (a closed form), `quadrature` (the posterior density on a grid), `analytic` (the target is
 * defined by a sampler or a density whose marginals are known) or `stored-run` (a long run of a Markov chain sampler whose
 * moments are kept with their provenance). Never a variational fit.
 */
export type ViReferenceKind = TruthKind

/** What a target is compared with, as the suite reports it. */
export interface ViReference {
  readonly kind: ViReferenceKind
  /** Where it comes from, in a sentence (the formula, the quadrature and its resolution, the run and its diagnostics). */
  readonly source: string
  /** log p(data), where the reference has it. */
  readonly logEvidence?: number
}

/**
 * The numbers a measured fit must show for a cell to be `differs as declared`: at least one of `shows` holds (the deviation the
 * expectation announces), and all of `within` hold (it is no worse than announced).
 */
export interface ViDeviation {
  /** The deviation announced: any one holds. `sdRatioBelow`: some quantity's sd ratio is below it; `sdRatioAbove`: some is above; `meanErrorAbove`: the mean error is above. */
  readonly shows: {
    readonly sdRatioBelow?: number
    readonly sdRatioAbove?: number
    readonly meanErrorAbove?: number
  }
  /** The bounds that keep it the declared deviation and not a failure: the mean error is at most `meanErrorBelow`, no sd ratio is below `sdRatioFloor` or above `sdRatioCeiling`. */
  readonly within?: {
    readonly meanErrorBelow?: number
    readonly sdRatioFloor?: number
    readonly sdRatioCeiling?: number
  }
}

/**
 * A declared difference: the settings it covers, what a fit of them shows against the reference (`deviation`), or that the run
 * ends flagged by the library instead of giving a fit (`ends`), or both, and why. A fit that has numbers is compared with
 * `deviation`; a run flagged `diverged` is declared by `ends: 'diverged'` (the library says why: the point-mass guide and the
 * Laplace approximation have no mode in the neck of a funnel, where the density is unbounded; plain SGD at a rate too large
 * for the curvature).
 */
export interface ViExpectation {
  /** The settings that are declared to differ. */
  readonly settings: ViSettingSelector
  /** What they show, when the run gives a fit. */
  readonly deviation?: ViDeviation
  /** The run is declared to end with this status of its own (the library flags it and says why), so there is no fit to compare. */
  readonly ends?: 'diverged'
  /** Why, in a sentence (the mechanism, with its size where it is known exactly). */
  readonly reason: string
}

/**
 * What a fit by a method that is not a program hands back to the matrix: the method's belief about each quantity it fits as
 * independent normal marginals (a mean and a standard deviation per element of the site; the matrix makes the posterior from
 * them), and what the loop knows about itself.
 */
export interface ViFit {
  /** The name of the method (the posterior's `engine`). */
  readonly engine: string
  /** The marginals by site: `{ f: { mean, sd } }` is the normal over `f[0]`, `f[1]`, ... with these means and sds. */
  readonly marginals: Readonly<Record<string, { readonly mean: Tensor; readonly sd: Tensor }>>
  /** The loop's own status word (`completed`, `converged`, `stopped`, `diverged`). */
  readonly status: string
  readonly steps: number
  /** The bound the fit reports, where it has one (compared with the reference's log evidence). */
  readonly elbo?: number
  /** The last fifth of the bound's trace minus the fifth before it, where the fit has a trace. */
  readonly drift?: number
}

/** What a fitter is asked: the steps of the setting scaled by the target, the seed of the run and the setting's configuration. */
export interface ViFitRequest {
  readonly steps: number
  readonly seed: number
  readonly config: Config
}

/**
 * The fit of a target by a method that is not a program (a variational Gaussian process, Bayes by Backprop): it reads the data of
 * the target's model (`target.model.data`) and gives a posterior over the quantities the target compares, or says why it does not
 * apply. The functions live where those methods do (`gp`, `learn`), which this folder may not import; the caller of the matrix
 * gives them (`ViFitters`).
 */
export type ViFitter = (target: ViTarget, request: ViFitRequest) => ViFit | { readonly refused: string }

/** The fitters of the external methods by kind (`svgp`, `bayes-by-backprop`). */
export type ViFitters = Readonly<Record<string, ViFitter>>

/** One target of the suite. */
export interface ViTarget {
  /** Unique, lower case with dashes (`gaussian-2d-correlated`). */
  readonly name: string
  readonly difficulty: ViDifficulty
  readonly title: string
  /** What the posterior is and what makes it hard, in a sentence or two. */
  readonly summary: string
  /** Declared tags (`correlated`, `heavy-tailed`, `positive-scale`, ...) beside the difficulty. */
  readonly tags: readonly string[]
  /** The model: a spec bound to its data (or a program), its generator and its truth. */
  readonly model: BenchmarkModel
  /** The quantities compared (names of the truth's marginals); default all of them. */
  readonly quantities?: readonly string[]
  /** The unconstrained scalar dimension of the latents, for the reader and the budget. */
  readonly dimension: number
  /** The tolerance every quantity is held to. */
  readonly tolerance: ViTolerance
  /** A tolerance of a particular quantity where it differs from the rest, with its reason. */
  readonly quantityTolerance?: Readonly<Record<string, ViTolerance>>
  /** Which settings are declared to differ from the reference. */
  readonly expect: readonly ViExpectation[]
  /** The budget multiplier of the steps (default 1): a large target may need more, a trivial one fewer. */
  readonly budget?: number
  /** Draws of the fit compared with the reference (default 2000). */
  readonly draws?: number
  /**
   * The batch size of a target whose plate is so large that the fits that can draw minibatches do (the `subsample` knob of the
   * variational methods, which wraps every plate larger than it); the reference is the posterior of all the data, and the settings
   * that cannot draw batches fit the program as written.
   */
  readonly subsample?: number
  /**
   * The kinds of the external methods (`svgp`, `bayes-by-backprop`: `viExternalMethods`) that this target carries the data for. A
   * cell of an external setting exists only for a target that lists its kind, and runs when the caller gives the kind's fitter.
   */
  readonly external?: readonly string[]
  /** What the reference is, without computing it. */
  readonly reference: Omit<ViReference, 'logEvidence'>
  /** The reference, computed on the first call and kept: the model's truth. */
  truth(): BenchmarkTruth
}

/** The parts of a target; {@link defineViTarget} adds the memoised truth. */
export type ViTargetParts = Omit<ViTarget, 'truth' | 'reference'> & {
  /** How the reference is computed (it must not run a variational method). */
  readonly truth?: () => BenchmarkTruth
  /** The kind and source of the reference, when the model's own truth is not described by `BenchmarkTruth.source` as it should be. */
  readonly reference: Omit<ViReference, 'logEvidence'>
}

/**
 * The expectations every target has, declared once: a point mass (`autoDelta`) has no spread by design, so its sd ratio is
 * near zero on every target and what is left to hold is that its location is within a few reference sds of the posterior mean
 * (a mode is not a mean on a skewed posterior).
 */
export const viUniversalExpectations: readonly ViExpectation[] = [
  {
    settings: { families: ['point'] },
    deviation: { shows: { sdRatioBelow: 0.05 }, within: { meanErrorBelow: 3 } },
    reason:
      'a point mass has no spread by design (its sd is zero), and its location is the mode of the posterior, which is not the mean of a skewed one',
  },
]

const NAME = /^[a-z][a-z0-9]*(-[a-z0-9]+)*$/

/** Words that mark a reference as coming from a variational fit, which a reference never may. */
const VARIATIONAL = /\b(svi|advi|elbo|variational|vmp|pathfinder|mean[- ]field|guide)\b/i

/**
 * Declare a target: checks the name, the difficulty, that the reference is not variational and that every expectation says why,
 * and memoises the reference.
 *
 * @param parts - The model, quantities, tolerance, expectations and the kind and source of the reference.
 * @returns The target, frozen.
 * @throws OmaiError with code `value` for a name that is not lower case with dashes, an unknown difficulty, a reference whose
 *   source names a variational method, a stored run without a stated provenance, or an expectation with no reason.
 * @example
 * ```ts
 * import { defineViTarget, viTolerance } from 'omai-engine/probprog/variational'
 * import { normalNormal } from 'omai-engine/probprog/models'
 * const target = defineViTarget({
 *   name: 'normal-normal-mean', difficulty: 'conjugate', title: 'Normal mean', summary: 'a conjugate normal posterior',
 *   tags: ['conjugate'], model: normalNormal, dimension: 1, expect: [],
 *   tolerance: viTolerance('family', 'a Gaussian guide on a Gaussian posterior'),
 *   reference: { kind: 'exact', source: 'the normal posterior' },
 * })
 * [target.name, target.reference.kind] // => ['normal-normal-mean', 'exact']
 * ```
 */
export function defineViTarget(parts: ViTargetParts): ViTarget {
  if (!NAME.test(parts.name))
    throw new OmaiError('value', `a target name is lower case with dashes, got '${parts.name}'`)
  if (!viDifficulties.includes(parts.difficulty))
    throw new OmaiError('value', `target '${parts.name}': unknown difficulty '${parts.difficulty}'`)
  if (VARIATIONAL.test(parts.reference.source))
    throw new OmaiError(
      'value',
      `target '${parts.name}': the reference's source names a variational method; a reference is independent of the method under test`,
    )
  if (parts.reference.kind === 'reference' && !/seed|chain|draws/i.test(parts.reference.source))
    throw new OmaiError(
      'value',
      `target '${parts.name}': a stored run states its provenance (the sampler, seed, chains and draws)`,
    )
  for (const e of parts.expect) {
    if (e.reason.trim().length < 20) throw new OmaiError('value', `target '${parts.name}': an expectation says why`)
    if (e.deviation === undefined && e.ends === undefined)
      throw new OmaiError('value', `target '${parts.name}': an expectation declares a deviation, an ends, or both`)
  }
  const { truth: compute, ...rest } = parts
  let memo: BenchmarkTruth | undefined
  return Object.freeze({
    ...rest,
    truth: (): BenchmarkTruth => {
      memo ??= compute === undefined ? parts.model.truth(undefined, 'full') : compute()
      return memo
    },
  })
}
