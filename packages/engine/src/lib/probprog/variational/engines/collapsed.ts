/**
 * Collapsed variational inference for a Dirichlet-categorical latent: a mixture (or a topic model) whose tokens carry a component
 * label, with a Dirichlet prior on the weights of each group of tokens (a mixture has one group, a topic model one per document) and
 * a conjugate emission per component (a categorical over a vocabulary with a Dirichlet prior, or a Gaussian of known variance
 * with a Gaussian prior on its mean). The weights and the emission parameters are integrated out of the joint in closed form
 * and the variational distribution is over the labels alone, a product of one categorical per token (Teh, Newman and Welling 2006,
 * collapsed variational Bayes; Asuncion et al. 2009, the zeroth-order update CVB0). The bound over the labels is tighter than
 * the mean-field bound over labels and parameters, for every distribution of the labels, because marginalising a variable is the
 * exact choice of its distribution given the labels; `mixtureBounds` gives the three bounds (mean field, weights collapsed, all
 * collapsed) of one set of label probabilities, with the exact expectations (the count of tokens with a label is a sum of
 * independent Bernoulli variables: a Poisson-binomial, by dynamic programming), and `mixtureExactPosterior` the posterior of the labels
 * by enumeration on a small problem. Two algorithms run the updates: `meanFieldMixtureAlgorithm` (coordinate ascent, the
 * uncollapsed reference) and `collapsedMixtureAlgorithm` (CVB0, with the weights collapsed or all of the parameters).
 */

import { OmaiError } from '../../../base/index.ts'
import { digamma, lgamma } from '../../../numerics/special/index.ts'
import { type Key, normal } from '../../../random/index.ts'
import {
  abs,
  add,
  arange,
  asTensor,
  cast,
  concat,
  div,
  einsum,
  equal,
  exp,
  expandDims,
  floorDiv,
  full,
  item,
  log,
  logsumexp,
  matmul,
  max,
  mod,
  mul,
  nonzero,
  oneHot,
  pow,
  primalOf,
  reshape,
  sliceAxis,
  softmax,
  square,
  sub,
  sum,
  swapaxes,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  transpose,
  type Value,
  where,
  zeros,
} from '../../../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  channels,
  type ObservationOf,
  type RealSteps,
  stateFromJson,
  stateToJson,
  stepChannels,
  toleranceStop,
} from '../../../trace/index.ts'

/** A categorical emission: every component is a distribution over `vocabulary` words with a Dirichlet prior `beta` (a number, a vector shared by the components or a components-by-words matrix). */
export interface CategoricalEmission {
  readonly kind: 'categorical'
  readonly vocabulary: number
  readonly beta: TensorLike | number
}

/** A Gaussian emission of known standard deviation `sd` with a normal prior on each component's mean (`mean0`, `sd0`: numbers or one per component; defaults 0 and 10). */
export interface GaussianEmission {
  readonly kind: 'gaussian'
  readonly sd: number
  readonly mean0?: TensorLike | number
  readonly sd0?: TensorLike | number
}

/** The model: `components` labels, a Dirichlet prior `alpha` on the weights of each group (a number, or one per component) and the emission. */
export interface DirichletMixture {
  readonly components: number
  readonly alpha: TensorLike | number
  readonly emission: CategoricalEmission | GaussianEmission
}

/** The tokens: `x` (word indices for a categorical emission, reals for a Gaussian one) and the `group` of each token (default: all in one group). */
export interface MixtureData {
  readonly x: TensorLike
  readonly group?: TensorLike
}

interface Problem {
  readonly M: number
  readonly D: number
  readonly K: number
  readonly kind: 'categorical' | 'gaussian'
  /** The groups' indicator, [D, M]. */
  readonly G: Value
  readonly group: Value
  readonly alpha: Value
  readonly x: Value
  // categorical
  readonly V: number
  readonly X: Value
  readonly beta: Value
  // Gaussian
  readonly sigma: number
  readonly mean0: Value
  readonly sd0: Value
}

const scalarOrVector = (v: TensorLike | number, k: number, name: string): Value => {
  const t = asTensor(v as TensorLike, 'float64')
  if (t.shape.length === 0) return full([k], item(t))
  if (t.shape.length === 1 && t.shape[0] === k) return t
  throw new OmaiError('value', `collapsed mixture: ${name} is a number or a vector of ${k} values`)
}

function problemOf(model: DirichletMixture, data: MixtureData): Problem {
  const K = model.components
  if (!Number.isInteger(K) || K < 1)
    throw new OmaiError('value', 'collapsed mixture: components is a count of at least one')
  const x = asTensor(data.x as TensorLike, model.emission.kind === 'categorical' ? 'int32' : 'float64')
  if (x.shape.length !== 1) throw new OmaiError('value', 'collapsed mixture: x is a vector with one value per token')
  const M = x.shape[0] as number
  const group = data.group === undefined ? zeros([M], { dtype: 'int32' }) : asTensor(data.group as TensorLike, 'int32')
  if (group.shape.length !== 1 || group.shape[0] !== M)
    throw new OmaiError('value', 'collapsed mixture: group has one index per token')
  const D = M === 0 ? 0 : item(max(group) as Value) + 1
  const G = transpose(oneHot(group, D)) as Value
  const alpha = scalarOrVector(model.alpha, K, 'alpha')
  const e = model.emission
  if (e.kind === 'categorical') {
    const b = asTensor(e.beta as TensorLike, 'float64')
    const beta =
      b.shape.length === 0
        ? full([K, e.vocabulary], item(b))
        : b.shape.length === 1
          ? (mul(full([K, 1], 1), expandDims(b, 0)) as Value)
          : b
    if (beta.shape.length !== 2 || beta.shape[0] !== K || beta.shape[1] !== e.vocabulary)
      throw new OmaiError(
        'value',
        `collapsed mixture: beta is a number, a vector of ${e.vocabulary} or a ${K} by ${e.vocabulary} matrix`,
      )
    return {
      M,
      D,
      K,
      kind: 'categorical',
      G,
      group,
      alpha,
      x,
      V: e.vocabulary,
      X: oneHot(x, e.vocabulary),
      beta,
      sigma: 1,
      mean0: zeros([K]),
      sd0: full([K], 1),
    }
  }
  if (!(e.sd > 0)) throw new OmaiError('value', 'collapsed mixture: the emission sd is positive')
  return {
    M,
    D,
    K,
    kind: 'gaussian',
    G,
    group,
    alpha,
    x,
    V: 0,
    X: zeros([M, 0]),
    beta: zeros([K, 0]),
    sigma: e.sd,
    mean0: scalarOrVector(e.mean0 ?? 0, K, 'mean0'),
    sd0: scalarOrVector(e.sd0 ?? 10, K, 'sd0'),
  }
}

/** The statistics the closed forms read, for label probabilities or one-hot labels of any leading batch shape. */
interface Counts {
  readonly ndk: Value
  readonly nk: Value
  readonly nkv: Value
  readonly sk: Value
  readonly qk: Value
}

function countsOf(p: Problem, gamma: Value): Counts {
  const swap = (v: Value): Value => swapaxes(v, -1, -2) as Value
  const ndk = matmul(p.G, gamma) as Value
  const nk = sum(gamma, gamma.shape.length - 2) as Value
  if (p.kind === 'categorical') return { ndk, nk, nkv: matmul(swap(gamma), p.X) as Value, sk: nk, qk: nk }
  const xs = expandDims(p.x, 1) as Value
  return {
    ndk,
    nk,
    nkv: nk,
    sk: sum(mul(gamma, xs), gamma.shape.length - 2) as Value,
    qk: sum(mul(gamma, square(xs)), gamma.shape.length - 2) as Value,
  }
}

const lg = (v: Value | number): Value => lgamma(v as TensorLike) as Value

/** The log of the Dirichlet-multinomial normaliser of the labels of each group at counts `ndk` (a number for any counts: expected ones too), summed over groups. */
function priorAt(p: Problem, ndk: Value): Value {
  const a0 = item(sum(p.alpha) as Value)
  const constant = lg(a0)
  const lgAlpha = sum(lg(p.alpha)) as Value
  const nd = sum(ndk, ndk.shape.length - 1) as Value
  const perGroup = sub(
    add(sub(constant, lgAlpha), sum(lg(add(ndk, expandDims(p.alpha, 0))), ndk.shape.length - 1) as Value),
    lg(add(nd, a0)),
  )
  return sum(perGroup, perGroup.shape.length - 1) as Value
}

/** The log marginal likelihood of the tokens of each component at statistics `c` (real-valued for expected ones), summed over components. */
function emissionAt(p: Problem, c: Counts): Value {
  const last = (v: Value): number => v.shape.length - 1
  if (p.kind === 'categorical') {
    const b0 = sum(p.beta, 1) as Value
    const fixed = sum(sub(lg(b0), sum(lg(p.beta), 1) as Value)) as Value
    const words = sum(lg(add(c.nkv, p.beta)), [last(c.nkv) - 1, last(c.nkv)]) as Value
    const totals = sum(lg(add(c.nk, b0)), last(c.nk)) as Value
    return sub(add(fixed, words), totals)
  }
  const s2 = p.sigma * p.sigma
  const v0 = square(p.sd0) as Value
  const half = (v: Value): Value => mul(v, 0.5) as Value
  const n = c.nk
  const precision = add(div(n, s2), div(1, v0)) as Value
  const linear = add(div(c.sk, s2), div(p.mean0, v0)) as Value
  const perComponent = add(
    sub(
      sub(
        sub(mul(n, -0.5 * Math.log(2 * Math.PI * s2)), half(log(add(1, div(mul(n, v0), s2))) as Value)),
        div(c.qk, 2 * s2),
      ),
      half(div(square(p.mean0), v0) as Value),
    ),
    half(div(square(linear), precision) as Value),
  )
  return sum(perComponent, last(perComponent)) as Value
}

/** The collapsed log joint of the tokens and one-hot labels `z` ([..., M, K]): log p(x, z) with the weights and the emission parameters integrated out. */
function logJointOf(p: Problem, z: Value): Value {
  const c = countsOf(p, z)
  return add(priorAt(p, c.ndk), emissionAt(p, c)) as Value
}

const entropyOf = (gamma: Value): number => -item(sum(mul(gamma, log(where(equal(gamma, 0), 1, gamma)))) as Value)

/** The distribution of a sum of independent Bernoulli variables with probabilities `p`: a Poisson-binomial, by dynamic programming over the tokens. */
function poissonBinomial(probs: Value): Value {
  let pmf: Value = full([1], 1)
  const n = probs.shape[0] as number
  for (let i = 0; i < n; i++) {
    const q = sliceAxis(probs, 0, i, i + 1) as Value
    pmf = add(concat([mul(pmf, sub(1, q)), zeros([1])]), concat([zeros([1]), mul(pmf, q)])) as Value
  }
  return pmf
}

/** The expectation of `lgamma(shift + N)` for N with the distribution `pmf` over 0, 1, ... */
const expectedLgamma = (pmf: Value, shift: number): number =>
  item(sum(mul(pmf, lg(add(arange(pmf.shape[0] as number), shift) as Value))) as Value)

const tokensWhere = (v: Value, value: number): Value => nonzero(equal(v, value))[0] as Value

/** E over independent labels of the collapsed prior of each group, exactly. */
function expectedPrior(p: Problem, gamma: Value): number {
  const a0 = item(sum(p.alpha) as Value)
  const alpha = toFlat(p.alpha)
  let total = 0
  for (let d = 0; d < p.D; d++) {
    const tokens = tokensWhere(p.group, d)
    const nd = tokens.shape[0] as number
    total += lgammaNumber(a0) - alpha.reduce((s, a) => s + lgammaNumber(a), 0) - lgammaNumber(a0 + nd)
    for (let k = 0; k < p.K; k++) {
      const pk = take(sliceAxis(gamma, 1, k, k + 1) as Value, tokens, 0) as Value
      total += expectedLgamma(poissonBinomial(reshape(pk, [nd]) as Value), alpha[k] as number)
    }
  }
  return total
}

const lgammaNumber = (a: number): number => item(lg(a))

/** E over independent labels of the collapsed marginal likelihood of a categorical emission, exactly. */
function expectedEmissionCategorical(p: Problem, gamma: Value): number {
  const beta = toFlat(p.beta)
  let total = 0
  for (let k = 0; k < p.K; k++) {
    const row = beta.slice(k * p.V, (k + 1) * p.V)
    const b0 = row.reduce((s, a) => s + a, 0)
    const gk = reshape(sliceAxis(gamma, 1, k, k + 1), [p.M]) as Value
    total += lgammaNumber(b0) - row.reduce((s, a) => s + lgammaNumber(a), 0)
    total -= expectedLgamma(poissonBinomial(gk), b0)
    for (let v = 0; v < p.V; v++) {
      const tokens = tokensWhere(p.x, v)
      total += expectedLgamma(poissonBinomial(take(gk, tokens, 0) as Value), row[v] as number)
    }
  }
  return total
}

/** The enumeration of every labelling of the tokens as one-hot arrays [K^M, M, K], and its size. */
function allLabellings(p: Problem, limit: number): Value {
  const states = p.K ** p.M
  if (!(states <= limit))
    throw new OmaiError('value', `collapsed mixture: ${p.K}^${p.M} labellings is more than the limit ${limit}`)
  const s = expandDims(arange(states), 1) as Value
  const powers = expandDims(arange(p.M), 0) as Value
  const digits = mod(floorDiv(s, pow(p.K, powers)), p.K) as Value
  return oneHot(cast(digits, 'int32'), p.K) as Value
}

/**
 * The collapsed log joint `log p(x, z)` of the tokens and each of several labellings, with the weights of every group and the emission
 * parameters integrated out in closed form (the Dirichlet-multinomial of the labels of a group, and for each component the
 * marginal likelihood of its tokens).
 *
 * @param model - The model.
 * @param data - The tokens.
 * @param labels - The labellings, an integer array `[S, M]` (or `[M]` for one) of components.
 * @returns The log joint of each labelling, `[S]`.
 * @concept variational-inference
 * @example
 * ```ts
 * import { mixtureLogJoint } from 'omai-engine/probprog'
 * import { toFlat } from 'omai-engine/tensor'
 * // Two tokens of one group, flat priors. Labels (0, 1): the weights give 1/6 and each word 1/2 under its component, 1/6 * 1/4. Labels (0, 0): 1/3, and the words 1/2 then 1/3 under one component, 1/3 * 1/6.
 * const model = { components: 2, alpha: 1, emission: { kind: 'categorical' as const, vocabulary: 2, beta: 1 } }
 * toFlat(mixtureLogJoint(model, { x: [0, 1] }, [[0, 1], [0, 0]])).map((v) => Math.exp(v).toFixed(4)) // => ['0.0417', '0.0556']
 * ```
 */
export function mixtureLogJoint(model: DirichletMixture, data: MixtureData, labels: TensorLike): Tensor {
  const p = problemOf(model, data)
  const z = asTensor(labels, 'int32')
  const batched = z.shape.length === 1 ? (expandDims(z, 0) as Value) : z
  const out = logJointOf(p, oneHot(batched, p.K) as Value)
  return primalOf(out) as Tensor
}

/**
 * The posterior of the labels by enumeration of every labelling (small problems only): the probability that each token has each
 * component, the probability that each pair of tokens shares one, and the log evidence of the tokens. The reference the variational answers are measured against.
 *
 * @param model - The model.
 * @param data - The tokens.
 * @param options - `maxStates`: the most labellings to enumerate (default 2^20).
 * @returns `marginals` `[M, K]`, `coassignment` `[M, M]` (the probability that two tokens share a component, which does not depend on how the components are labelled), `logEvidence`, and the number of labellings.
 * @throws OmaiError with code `value` when `K^M` is above the limit.
 * @concept variational-inference
 * @example
 * ```ts
 * import { mixtureExactPosterior } from 'omai-engine/probprog'
 * import { toFlat } from 'omai-engine/tensor'
 * const model = { components: 2, alpha: 1, emission: { kind: 'categorical' as const, vocabulary: 2, beta: 1 } }
 * const post = mixtureExactPosterior(model, { x: [0, 1] })
 * [post.states, toFlat(post.marginals).map((v) => v.toFixed(2))] // => [4, ['0.50', '0.50', '0.50', '0.50']]
 * ```
 */
export function mixtureExactPosterior(
  model: DirichletMixture,
  data: MixtureData,
  options: { readonly maxStates?: number } = {},
): {
  readonly marginals: Tensor
  readonly coassignment: Tensor
  readonly logEvidence: number
  readonly states: number
} {
  const p = problemOf(model, data)
  const z = allLabellings(p, options.maxStates ?? 2 ** 20)
  const joint = logJointOf(p, z)
  const w = softmax(joint, 0) as Value
  const marginals = sum(mul(expandDims(expandDims(w, 1), 2), z), 0) as Value
  // the probability that two tokens have the same component: invariant to a relabelling of the components, which marginals are not
  const same = einsum('s,smk,snk->mn', w, z, z) as Value
  return {
    marginals: primalOf(marginals) as Tensor,
    coassignment: primalOf(same) as Tensor,
    logEvidence: item(logsumexp(joint) as Value),
    states: p.K ** p.M,
  }
}

/** The three bounds of one set of label probabilities, and its entropy. */
export interface MixtureBounds {
  /** The mean-field bound over the labels, the weights and the emission parameters (each at its optimum for these label probabilities). */
  readonly meanField: number
  /** The bound over the labels and the emission parameters, with the weights integrated out. */
  readonly weightsCollapsed: number
  /** The bound over the labels alone, with the weights and the emission parameters integrated out (`NaN` when it cannot be computed exactly: see `maxStates`). */
  readonly collapsed: number
  /** The entropy of the label probabilities. */
  readonly entropy: number
}

/**
 * The lower bounds on the log evidence of label probabilities `gamma` (one categorical per token) in the three forms: mean field
 * over labels and parameters, the weights integrated out, everything integrated out. For the same `gamma` they are ordered,
 * `meanField <= weightsCollapsed <= collapsed <= log evidence` (Teh et al. 2006): marginalising a variable chooses its distribution given the
 * labels exactly. The expectations over the labels are exact: counts are Poisson-binomial (a categorical emission), or, for a Gaussian
 * emission, the sum over every labelling when there are at most `maxStates` of them.
 *
 * @param model - The model.
 * @param data - The tokens.
 * @param gamma - The probability of each component for each token, `[M, K]` with rows summing to one.
 * @param options - `maxStates`: the largest enumeration for a Gaussian emission's fully collapsed bound (default 2^18).
 * @returns The bounds and the entropy.
 * @concept variational-inference
 * @index function The mean-field, weights-collapsed and fully collapsed lower bounds of label probabilities of a Dirichlet mixture.
 * @example
 * ```ts
 * import { mixtureBounds } from 'omai-engine/probprog'
 * const model = { components: 2, alpha: 1, emission: { kind: 'categorical' as const, vocabulary: 2, beta: 1 } }
 * const b = mixtureBounds(model, { x: [0, 1, 1] }, [[0.9, 0.1], [0.2, 0.8], [0.3, 0.7]])
 * [b.meanField < b.weightsCollapsed, b.weightsCollapsed < b.collapsed] // => [true, true]
 * ```
 */
export function mixtureBounds(
  model: DirichletMixture,
  data: MixtureData,
  gamma: TensorLike,
  options: { readonly maxStates?: number } = {},
): MixtureBounds {
  const p = problemOf(model, data)
  const g = asTensor(gamma, 'float64')
  const c = countsOf(p, g)
  const entropy = entropyOf(g)
  const emission = item(emissionAt(p, c))
  const meanField = item(priorAt(p, c.ndk)) + emission + entropy
  const weightsCollapsed = expectedPrior(p, g) + emission + entropy
  let collapsed = Number.NaN
  if (p.kind === 'categorical') collapsed = expectedPrior(p, g) + expectedEmissionCategorical(p, g) + entropy
  else if (p.K ** p.M <= (options.maxStates ?? 2 ** 18)) {
    const z = allLabellings(p, options.maxStates ?? 2 ** 18)
    // the probability of each labelling under independent labels: the product of the chosen probabilities
    const logQ = sum(mul(z, log(where(equal(g, 0), 1, g))), [1, 2]) as Value
    collapsed = item(sum(mul(exp(logQ), logJointOf(p, z)))) + entropy
  }
  return { meanField, weightsCollapsed, collapsed, entropy }
}

/** The state of the two mixture algorithms: the label probabilities, how far the last step moved them and the bound. */
export interface MixtureState {
  /** The probability of each component for each token, `[M, K]`. */
  readonly gamma: Tensor
  /** The largest change of a probability over the last step (Infinity at the start). */
  readonly change: number
  /** The bound the algorithm optimises (mean-field, weights-collapsed or collapsed), NaN when not computed. */
  readonly bound: number
}

/** The start of the label probabilities and what bound to track. */
export interface MixtureOptions {
  /** `random`: softmax of normal noise of scale `startScale` (breaks the symmetry between components); `uniform`: every component alike. */
  readonly start?: 'random' | 'uniform'
  readonly startScale?: number
  /** Move the label probabilities only this share of the way to their update (0: all the way; default 0 for coordinate ascent, 0.3 for CVB0). */
  readonly damping?: number
  /** Stop `converged` when no probability moves more than this in a step (default 1e-10). */
  readonly tol?: number
  /** Whether to evaluate the bound at every step (default true; the fully collapsed bound of a Gaussian emission needs few enough labellings, else it is NaN). */
  readonly bound?: boolean
}

const startOf = (p: Problem, key: Key, o: MixtureOptions): Value => {
  if ((o.start ?? 'random') === 'uniform') return full([p.M, p.K], 1 / p.K)
  return softmax(mul(normal(key, [p.M, p.K]), o.startScale ?? 1), 1) as Value
}

const logNormalised = (logw: Value): Value => softmax(logw, 1) as Value

/** What {@link meanFieldMixtureAlgorithm} and {@link collapsedMixtureAlgorithm} write. */
export interface MixtureChannels {
  readonly bound: RealSteps
  readonly change: RealSteps
}

/**
 * The channels of {@link meanFieldMixtureAlgorithm} and {@link collapsedMixtureAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { mixtureChannels } from 'omai-engine/probprog/variational/engines'
 * Object.keys(mixtureChannels) // => ['bound', 'change']
 * ```
 */
export const mixtureChannels: ChannelTable<MixtureChannels> = {
  bound: stepChannels.real('the lower bound the algorithm ascends, at the label probabilities', 'higher'),
  change: stepChannels.real('the largest change of a label probability over the last step', 'lower'),
}

function mixtureAlgorithm(
  name: string,
  model: DirichletMixture,
  data: MixtureData,
  options: MixtureOptions,
  update: (p: Problem, gamma: Value) => Value,
  boundOf: (p: Problem, gamma: Value) => number,
  defaultDamping: number,
): Algorithm<MixtureState> {
  const p = problemOf(model, data)
  const damping = options.damping ?? defaultDamping
  const tol = options.tol ?? 1e-10
  const bounded = options.bound ?? true
  return {
    name,
    config: { components: p.K, tokens: p.M, groups: p.D, damping, emission: p.kind } as never,
    schema: channels({
      metrics: {
        bound: {
          description: mixtureChannels.bound.description,
          direction: 'higher',
          quantity: 'objective',
        },
        change: {
          description: mixtureChannels.change.description,
          direction: 'lower',
          quantity: 'change',
        },
      },
    }),
    init: (key) => {
      const gamma = startOf(p, key, options)
      return {
        gamma: primalOf(gamma) as Tensor,
        change: Number.POSITIVE_INFINITY,
        bound: bounded ? boundOf(p, gamma) : Number.NaN,
      }
    },
    step: (s) => {
      const next = update(p, s.gamma)
      const gamma = damping === 0 ? next : (add(mul(s.gamma, damping), mul(next, 1 - damping)) as Value)
      const moved = item(max(abs(sub(gamma, s.gamma))) as Value)
      return { gamma: primalOf(gamma) as Tensor, change: moved, bound: bounded ? boundOf(p, gamma) : Number.NaN }
    },
    done: (s) => {
      if (Number.isNaN(s.change)) return 'diverged'
      return Number.isFinite(s.change) && s.change < tol ? 'converged' : undefined
    },
    reason: (s, _t, status) =>
      status === 'converged'
        ? toleranceStop('the largest change of a label probability fell below the tolerance', s.change, tol)
        : 'a label probability is not a number',
    observe: (s): ObservationOf<MixtureChannels> => ({
      metrics: {
        ...(Number.isFinite(s.bound) ? { bound: s.bound } : {}),
        ...(Number.isFinite(s.change) ? { change: s.change } : {}),
      },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (json) => stateFromJson(json) as unknown as MixtureState,
  }
}

/** The expected log likelihood of each token under each component's emission distribution with the parameters at their mean-field posterior (the term a variational update adds to the log weights). */
function expectedLogEmission(p: Problem, c: Counts): Value {
  if (p.kind === 'categorical') {
    const b0 = sum(p.beta, 1) as Value
    const perWord = sub(digamma(add(c.nkv, p.beta) as Value), expandDims(digamma(add(c.nk, b0) as Value), 1)) as Value
    return matmul(p.X, transpose(perWord)) as Value
  }
  const s2 = p.sigma * p.sigma
  const v0 = square(p.sd0) as Value
  const precision = add(div(c.nk, s2), div(1, v0)) as Value
  const mean = div(add(div(c.sk, s2), div(p.mean0, v0)), precision) as Value
  const xs = expandDims(p.x, 1) as Value
  return sub(-0.5 * Math.log(2 * Math.PI * s2), div(add(square(sub(xs, mean)), div(1, precision)), 2 * s2)) as Value
}

const meanFieldUpdate = (p: Problem, gamma: Value): Value => {
  const c = countsOf(p, gamma)
  const weights = sub(
    digamma(add(c.ndk, expandDims(p.alpha, 0)) as Value),
    digamma(add(sum(c.ndk, 1, true), item(sum(p.alpha) as Value)) as Value),
  ) as Value
  return logNormalised(add(take(weights, p.group, 0), expectedLogEmission(p, c)) as Value)
}

/**
 * Coordinate-ascent variational Bayes for a Dirichlet mixture (or topic model), the uncollapsed reference: the labels, the
 * weights of each group and the emission parameters have independent variational distributions, each updated in turn
 * (the labels all at once: they are independent given the parameters). Its tape has the mean-field bound, which does not
 * decrease, and the largest change of a label probability.
 *
 * @param model - The model.
 * @param data - The tokens.
 * @param options - The start, the damping, the tolerance.
 * @returns The algorithm; the state is the label probabilities.
 * @concept variational-inference
 * @index algorithm Coordinate-ascent mean-field VB for a Dirichlet mixture or topic model, the uncollapsed reference.
 * @example
 * ```ts
 * import { meanFieldMixtureAlgorithm } from 'omai-engine/probprog'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = { components: 2, alpha: 1, emission: { kind: 'categorical' as const, vocabulary: 2, beta: 0.5 } }
 * const r = runAlgorithm(meanFieldMixtureAlgorithm(model, { x: [0, 0, 1, 1] }), { seed: 1, maxSteps: 40 })
 * // the bound is the mean-field one and is finite at every step
 * Number.isFinite(r.state.bound) // => true
 * ```
 */
export function meanFieldMixtureAlgorithm(
  model: DirichletMixture,
  data: MixtureData,
  options: MixtureOptions = {},
): Algorithm<MixtureState, keyof MixtureChannels> {
  return mixtureAlgorithm(
    'mean-field-mixture',
    model,
    data,
    options,
    meanFieldUpdate,
    (p, gamma) => mixtureBoundsOf(p, gamma).meanField,
    0,
  )
}

const mixtureBoundsOf = (p: Problem, gamma: Value): MixtureBounds => {
  const c = countsOf(p, gamma)
  const entropy = entropyOf(gamma)
  const emission = item(emissionAt(p, c))
  return {
    meanField: item(priorAt(p, c.ndk)) + emission + entropy,
    weightsCollapsed: Number.NaN,
    collapsed: Number.NaN,
    entropy,
  }
}

/** The zeroth-order collapsed update of every token at once, from expected counts with the token's own probability taken out. */
function collapsedUpdate(collapse: 'weights' | 'all'): (p: Problem, gamma: Value) => Value {
  return (p, gamma) => {
    const c = countsOf(p, gamma)
    const others = sub(take(c.ndk, p.group, 0), gamma) as Value
    const logWeights = log(add(others, expandDims(p.alpha, 0)) as Value) as Value
    if (collapse === 'weights') return logNormalised(add(logWeights, expectedLogEmission(p, c)) as Value)
    if (p.kind === 'categorical') {
      const b0 = sum(p.beta, 1) as Value
      const nkvTok = sub(matmul(p.X, transpose(c.nkv)), gamma) as Value
      const betaTok = matmul(p.X, transpose(p.beta)) as Value
      const word = sub(log(add(nkvTok, betaTok) as Value), log(add(sub(c.nk, gamma), b0) as Value)) as Value
      return logNormalised(add(logWeights, word) as Value)
    }
    const s2 = p.sigma * p.sigma
    const v0 = square(p.sd0) as Value
    const xs = expandDims(p.x, 1) as Value
    const n = sub(c.nk, gamma) as Value
    const s = sub(c.sk, mul(gamma, xs)) as Value
    const precision = add(div(n, s2), div(1, v0)) as Value
    const mean = div(add(div(s, s2), div(p.mean0, v0)), precision) as Value
    const variance = add(s2, div(1, precision)) as Value
    const predictive = sub(
      mul(log(mul(variance, 2 * Math.PI)), -0.5),
      div(square(sub(xs, mean)), mul(variance, 2)),
    ) as Value
    return logNormalised(add(logWeights, predictive) as Value)
  }
}

/**
 * Collapsed variational inference for a Dirichlet mixture or topic model (Teh, Newman and Welling 2006; the zeroth-order update
 * of Asuncion, Welling, Smyth and Teh 2009, CVB0): the weights of each group, and with `collapse: 'all'` the emission parameters too,
 * are integrated out, and the variational distribution is a categorical per token over the components. The update of a token
 * is its prior count plus the expected count of the other tokens of its group, times the predictive probability of its word
 * (or value) under the component with the other tokens' expected counts. With `collapse: 'weights'` the emission parameters keep
 * a mean-field distribution. The tape has the bound of the collapse (the weights-collapsed or the fully collapsed one,
 * exact: see `mixtureBounds`), which is not guaranteed to increase (CVB0 is not coordinate ascent on it), and the change. The labels
 * update together from the previous step's counts, damped by `damping` (default 0.3).
 *
 * @param model - The model.
 * @param data - The tokens.
 * @param options - `collapse` (default `all`), the start, the damping, the tolerance, whether to evaluate the bound.
 * @returns The algorithm; the state is the label probabilities.
 * @concept variational-inference
 * @index algorithm Collapsed variational inference (CVB0) for a Dirichlet mixture or topic model.
 * @example
 * ```ts
 * import { collapsedMixtureAlgorithm } from 'omai-engine/probprog'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const model = { components: 2, alpha: 1, emission: { kind: 'categorical' as const, vocabulary: 2, beta: 0.5 } }
 * runAlgorithm(collapsedMixtureAlgorithm(model, { x: [0, 0, 1, 1] }), { seed: 1, maxSteps: 300 }).status // => 'converged'
 * ```
 */
export function collapsedMixtureAlgorithm(
  model: DirichletMixture,
  data: MixtureData,
  options: MixtureOptions & { readonly collapse?: 'weights' | 'all' } = {},
): Algorithm<MixtureState, keyof MixtureChannels> {
  const collapse = options.collapse ?? 'all'
  return mixtureAlgorithm(
    `collapsed-mixture-${collapse}`,
    model,
    data,
    options,
    collapsedUpdate(collapse),
    (_p, gamma) => {
      const b = mixtureBounds(model, data, gamma)
      return collapse === 'all' ? b.collapsed : b.weightsCollapsed
    },
    0.3,
  )
}
