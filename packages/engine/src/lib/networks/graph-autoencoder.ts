/**
 * Graph autoencoders (Kipf and Welling 2016): a graph convolutional network gives every node of one graph a short
 * vector, and the logistic function of the dot product of two vectors says how likely the pair is to be joined. It is
 * trained to give the edges of the graph a high probability and the other pairs a low one, with no labels, so it is a
 * link predictor and a node embedding at once. The variational form makes each vector a Gaussian, drawn during training
 * and held near the standard normal.
 *
 * The decoder reads two alike vectors as an edge, so it suits graphs whose edges join similar nodes, such as graphs
 * with communities. To judge one, hold edges out with `splitEdges` before fitting: a pair the fit saw says nothing.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import { type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type LearnData, requireTargets, type Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { fromAdjacency, type LinkExamples, splitEdges } from '../graph/index.ts'
import { rocAucScore } from '../metrics/index.ts'
import { GCNConv, type Params, relu } from '../nn/index.ts'
import { applyUpdates, type GradientTransformation, optimisers } from '../optim/index.ts'
import { foldIn, type Key, normal, permutation } from '../random/index.ts'
import { choice, completeOption, dict, int, real, type Space, type SpaceValue } from '../space/index.ts'
import {
  add,
  all,
  arange,
  asTensor,
  concat,
  div,
  equal,
  exp,
  eye,
  item,
  matmul,
  mul,
  nonzero,
  notEqual,
  ones,
  reshape,
  segmentSum,
  sigmoid,
  sliceAxis,
  softplus,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  transpose,
  triu,
  type Value,
  zeros,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  divergedIfNotFinite,
  onceChannel,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

/** The hyperparameters of {@link graphAutoencoder}. */
export interface GraphAutoencoderHyper {
  /** The width of the first convolution's output (default 16). */
  readonly hidden: number
  /** The length of a node's vector (default 16). */
  readonly latent: number
  /** Gradient steps, each over the whole graph (default 200). */
  readonly steps: number
  /** The `optimisers` option (default Adam). */
  readonly optimiser: SpaceValue
  readonly learningRate: number
  /**
   * The pairs that are not edges which a step sets the edges against: `all` of them (default), or as many as there
   * are edges, drawn anew at each step (`sampled`).
   */
  readonly negatives: 'all' | 'sampled'
  /**
   * The share of the edges kept out of the graph and the loss, on which `gae/validation-auc` is measured as training
   * goes (default 0: none).
   */
  readonly validationFraction: number
}

/** The defaults of {@link graphAutoencoder}. */
export const GRAPH_AUTOENCODER_DEFAULTS: GraphAutoencoderHyper = {
  hidden: 16,
  latent: 16,
  steps: 200,
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
  negatives: 'all',
  validationFraction: 0,
}

/** The hyperparameters of {@link variationalGraphAutoencoder}. */
export interface VariationalGraphAutoencoderHyper extends GraphAutoencoderHyper {
  /** The weight of the KL term; 1 is the evidence lower bound (default 1). */
  readonly beta: number
}

/** The defaults of {@link variationalGraphAutoencoder}. */
export const VARIATIONAL_GRAPH_AUTOENCODER_DEFAULTS: VariationalGraphAutoencoderHyper = {
  ...GRAPH_AUTOENCODER_DEFAULTS,
  beta: 1,
}

/** What a training of a graph autoencoder can report. */
export interface GraphAutoencoderFitChannels {
  /** The loss the step followed: the reconstruction, plus `beta / nodes` times the KL in the variational form. */
  readonly 'gae/loss': RealSteps
  /** The mean of `-log p` over the edges plus the mean of `-log (1 - p)` over the other pairs of that step. */
  readonly 'gae/reconstruction': RealSteps
  /** The area under the ROC curve of the edges trained on against the pairs that are not edges. */
  readonly 'gae/auc': RealSteps
  /** The same over the held-out edges and as many non-edges; only with a `validationFraction`. */
  readonly 'gae/validation-auc': RealSteps
  /** Every node's vector `[nodes, units]` (its mean, in the variational form). */
  readonly 'gae/embedding': TensorSteps<'float64'>
  /** The probability the decoder gives to every pair `[nodes, nodes]`. */
  readonly 'gae/probabilities': TensorSteps<'float64'>
}

/** What a training of a variational graph autoencoder reports besides. */
export interface VariationalGraphAutoencoderFitChannels extends GraphAutoencoderFitChannels {
  /** The KL of a node's Gaussian from the standard normal, in nats, averaged over the nodes. */
  readonly 'gae/kl': RealSteps
  /** The standard deviation of every unit of every node `[nodes, units]`. */
  readonly 'gae/std': TensorSteps<'float64'>
}

/** The fit channels of {@link graphAutoencoder}. */
export const GRAPH_AUTOENCODER_FIT: ChannelTable<GraphAutoencoderFitChannels> = {
  'gae/loss': stepChannels.real('the loss the step followed', 'lower'),
  'gae/reconstruction': stepChannels.real('cross-entropy of the edges and the other pairs', 'lower'),
  'gae/auc': stepChannels.real('area under the ROC curve of the edges trained on', 'higher'),
  'gae/validation-auc': stepChannels.real('area under the ROC curve of the held-out edges', 'higher'),
  'gae/embedding': stepChannels.float64('the vector of every node', 'nodes', 'units'),
  'gae/probabilities': stepChannels.float64('the probability of every pair', 'nodes', 'nodes'),
}

/** The fit channels of {@link variationalGraphAutoencoder}. */
export const VARIATIONAL_GRAPH_AUTOENCODER_FIT: ChannelTable<VariationalGraphAutoencoderFitChannels> = {
  ...GRAPH_AUTOENCODER_FIT,
  'gae/kl': stepChannels.real('KL of the nodes’ Gaussians from the standard normal, in nats', 'lower'),
  'gae/std': stepChannels.float64('standard deviation of every unit of every node', 'nodes', 'units'),
}

/** What lies behind a query of a graph autoencoder. */
export interface GraphAutoencoderPredictChannels {
  /** The dot product of the two vectors of each pair `[pairs]`. */
  readonly 'query/logits': Tensor<'float64'>
  /** The two vectors of each pair `[pairs, 2, units]`; their products are the terms of the dot product. */
  readonly 'query/ends': Tensor<'float64'>
}

/** The predict channels of the graph autoencoders. */
export const GRAPH_AUTOENCODER_PREDICT: ChannelTable<GraphAutoencoderPredictChannels> = {
  'query/logits': onceChannel('the dot product of each pair', valueTypes.float64(['pairs'])),
  'query/ends': onceChannel('the two vectors of each pair', valueTypes.float64(['pairs', 'ends', 'units'])),
}

/** A fitted graph autoencoder as data. */
export type GraphAutoencoderParams = {
  /** Every node's vector `[nodes, units]` as JSON. */
  readonly embedding: Json
  /** The pairs held out of the training and their targets, or nothing. */
  readonly validation: { readonly x: number[][]; readonly y: number[] } | null
}

/** The answers of a query: the probability of each pair and its logit. */
export interface LinkAnswers {
  readonly predicted: Tensor
  readonly decision: Tensor
}

/** What a fitted graph autoencoder does. */
export interface GraphAutoencoderVerbs extends Verbs {
  /** Every node's vector `[nodes, units]`. */
  readonly embedding: Tensor
  /**
   * The pairs `validationFraction` held out of the training, the edges first, with 1 for an edge: what
   * `gae/validation-auc` was measured on. Nothing without a `validationFraction`.
   */
  readonly validation: LinkExamples | undefined
  /** The probability that each pair of node indices `[pairs, 2]` is joined. */
  readonly predict: (pairs: TensorLike) => Tensor
  /** The dot product of each pair's vectors, the logit of that probability. */
  readonly decisionFunction: (pairs: TensorLike) => Tensor
  /** The vectors of some nodes. */
  readonly transform: (nodes: TensorLike) => Tensor
  /** The probability of every pair `[nodes, nodes]`. */
  readonly probabilities: () => Tensor
  /** The area under the ROC curve over pairs (`data.x`) with 1 for an edge and 0 for none (`data.y`). */
  readonly score: (data: LearnData) => number
}

/** The state of a training. */
export interface GraphAutoencoderState {
  readonly params: Params
  readonly memory: unknown
  readonly steps: number
  readonly loss: number
  /** Where the held-out edges sit in the adjacency matrix laid out in one row, both ways round. */
  readonly held: Tensor
  /** Where the pairs kept for validation sit (each once), and 1 for those that are edges. */
  readonly validation: Pairs | null
}

/** {@link graphAutoencoder} with typed observables. */
export type GraphAutoencoder = ObservableEstimator<
  GraphAutoencoderHyper,
  GraphAutoencoderState,
  GraphAutoencoderParams,
  GraphAutoencoderVerbs,
  string,
  LinkAnswers,
  GraphAutoencoderFitChannels,
  GraphAutoencoderPredictChannels
>

/** {@link variationalGraphAutoencoder} with typed observables. */
export type VariationalGraphAutoencoder = ObservableEstimator<
  VariationalGraphAutoencoderHyper,
  GraphAutoencoderState,
  GraphAutoencoderParams,
  GraphAutoencoderVerbs,
  string,
  LinkAnswers,
  VariationalGraphAutoencoderFitChannels,
  GraphAutoencoderPredictChannels
>

/** The adjacency matrix (no self-loops) and the node features of `x`. */
function read(x: TensorLike, who: string): { n: number; adjacency: Tensor; features: Tensor } {
  const t = asTensor(x, 'float64') as Tensor
  const n = t.shape[0] ?? 0
  const width = t.shape[1] ?? 0
  if (t.shape.length !== 2 || n < 2 || width < n)
    throw new OmaiError('shape', `${who}: x is an adjacency matrix [n, n], or [n, n + f] with node features after it`)
  const given = sliceAxis(t, 1, 0, n) as Tensor
  if (!item(all(equal(given, transpose(given))) as Tensor))
    throw new OmaiError('value', `${who}: the graph must be undirected (a symmetric adjacency matrix)`)
  return {
    n,
    adjacency: mul(given, sub(1, eye(n))) as Tensor,
    features: (width > n ? sliceAxis(t, 1, n, width) : eye(n)) as Tensor,
  }
}

/** Where each set of pairs sits in an `[n, n]` matrix laid out in one row, and 1 for those that are edges. */
interface Pairs {
  readonly at: Tensor
  readonly y: Tensor
}

const pairsAt = (positive: Tensor, negative: Tensor): Pairs => ({
  at: concat([positive, negative], 0) as Tensor,
  y: concat([ones([positive.shape[0] ?? 0]), zeros([negative.shape[0] ?? 0])], 0) as Tensor,
})

const aucOf = (logits: Value, pairs: Pairs): number =>
  rocAucScore(pairs.y, take(reshape(logits, [-1]), pairs.at, 0) as Tensor).estimate.value

/** 1 at each of the places `at` of an `[n, n]` matrix, 0 elsewhere. */
const marks = (at: Tensor, n: number): Tensor =>
  reshape(segmentSum(ones([at.shape[0] ?? 0]), at as Tensor<'int32'>, n * n), [n, n]) as Tensor

const places = (pairs: readonly (readonly [number, number])[], n: number): Tensor =>
  asTensor(
    pairs.map(([u, v]) => u * n + v),
    'int32',
  ) as Tensor

/** The edges held out for validation and as many non-edges, and where the held edges sit in the matrix. */
function holdOut(x: TensorLike, fraction: number, key: Key, who: string): { held: Tensor; validation: Pairs | null } {
  if (fraction === 0) return { held: asTensor([], 'int32') as Tensor, validation: null }
  const { n, adjacency } = read(x, who)
  const split = splitEdges(key, fromAdjacency(adjacency, { directed: false }), 0, fraction)
  const { validationPositive: positive, validationNegative: negative } = split
  if (positive.length === 0) throw new OmaiError('value', `${who}: validationFraction holds out no edge of this graph`)
  const back = positive.map(([u, v]): [number, number] => [v, u])
  return {
    held: places([...positive, ...back], n),
    validation: pairsAt(places(positive, n), places(negative, n)),
  }
}

/**
 * What a training works on: the graph without the held-out edges, and the pairs that are and are not its edges, neither
 * holding any pair kept for validation.
 */
function prepare(x: TensorLike, held: Tensor, validation: Pairs | null, who: string) {
  const { n, adjacency, features } = read(x, who)
  const seen = mul(adjacency, sub(1, marks(held, n))) as Tensor
  const joined = mul(notEqual(seen, 0), 1) as Tensor
  // Each unordered pair once: the entries above the diagonal.
  const kept = validation === null ? ones([n, n]) : sub(1, marks(validation.at, n))
  const edge = triu(mul(joined, kept), 1) as Tensor
  const none = triu(mul(sub(1, joined), kept), 1) as Tensor
  const [positive] = nonzero(reshape(edge, [-1])) as [Tensor]
  const [negative] = nonzero(reshape(none, [-1])) as [Tensor]
  if ((positive.shape[0] ?? 0) === 0 || (negative.shape[0] ?? 0) === 0)
    throw new OmaiError('value', `${who}: the graph needs at least one edge and one pair that is not an edge`)
  const [from, to] = nonzero(seen) as [Tensor, Tensor]
  const at = asTensor(add(mul(from, n), to), 'int32') as Tensor
  return {
    n,
    features,
    edgeIndex: asTensor([Array.from(toFlat(from)), Array.from(toFlat(to))], 'int32') as Tensor,
    edgeWeight: take(reshape(seen, [-1]), at, 0) as Tensor,
    edge,
    none,
    positive,
    negative,
  }
}

type Prepared = ReturnType<typeof prepare>

/** The encoder: one shared convolution, then one for the means and, when variational, one for the log deviations. */
function layersOf(inputs: number, h: GraphAutoencoderHyper, variational: boolean, key?: Key): GCNConv[] {
  const widths: [number, number][] = [
    [inputs, h.hidden],
    [h.hidden, h.latent],
    ...(variational ? [[h.hidden, h.latent] as [number, number]] : []),
  ]
  return widths.map(([a, b], i) => new GCNConv(a, b, key ? { key: foldIn(key, i) } : {}))
}

function encode(layers: readonly GCNConv[], params: Params, p: Prepared): { mean: Value; logStd?: Value } {
  const run = (i: number, x: Value): Value =>
    (layers[i] as GCNConv).apply(params[String(i)] as Params, {
      x,
      edgeIndex: p.edgeIndex,
      edgeWeight: p.edgeWeight,
    })
  const h = relu(run(0, p.features)) as Value
  return layers.length > 2 ? { mean: run(1, h), logStd: run(2, h) } : { mean: run(1, h) }
}

const logitsOf = (z: Value): Value => matmul(z, transpose(z))

/** The mean over the pairs picked by `mask` of `-log sigmoid(sign * logit)`. */
const crossEntropyOver = (logits: Value, mask: Tensor, sign: 1 | -1): Value =>
  div(sum(mul(softplus(mul(logits, -sign)), mask)), sum(mask))

/** The non-edges a step uses: all of them, or as many as there are edges, drawn without repeats. */
function negativesOf(p: Prepared, h: GraphAutoencoderHyper, key: Key): Tensor {
  const free = p.negative.shape[0] ?? 0
  const count = Math.min(free, p.positive.shape[0] ?? 0)
  if (h.negatives === 'all') return p.none
  const chosen = take(p.negative, take(permutation(key, free), arange(0, count, 1, { dtype: 'int32' }), 0), 0)
  return marks(asTensor(chosen as Tensor, 'int32') as Tensor, p.n)
}

/** The loss of a step and its parts; the draw of the variational form and the sampled pairs come from `key`. */
function lossOf(
  layers: readonly GCNConv[],
  params: Params,
  p: Prepared,
  h: GraphAutoencoderHyper & { readonly beta?: number },
  key: Key,
): { total: Value; reconstruction: Value; kl: Value | undefined } {
  const q = encode(layers, params, p)
  const std = q.logStd === undefined ? undefined : exp(q.logStd)
  const z = std === undefined ? q.mean : add(q.mean, mul(std, normal(foldIn(key, 0), [p.n, h.latent])))
  const logits = logitsOf(z)
  const reconstruction = add(
    crossEntropyOver(logits, p.edge, 1),
    crossEntropyOver(logits, negativesOf(p, h, foldIn(key, 1)), -1),
  )
  if (std === undefined) return { total: reconstruction, reconstruction, kl: undefined }
  const each = sum(sub(sub(add(mul(q.logStd as Value, 2), 1), mul(q.mean, q.mean)), mul(std, std)), 1)
  const kl = div(sum(each), -2 * p.n)
  return { total: add(reconstruction, mul(kl, (h.beta ?? 1) / p.n)), reconstruction, kl }
}

function autoencoder<H extends GraphAutoencoderHyper, F>(
  who: string,
  variational: boolean,
  defaults: H,
  fitChannels: ChannelTable<F>,
  extra: (h: H) => Readonly<Record<string, Space>>,
  hyper: Partial<H>,
): ObservableEstimator<
  H,
  GraphAutoencoderState,
  GraphAutoencoderParams,
  GraphAutoencoderVerbs,
  string,
  LinkAnswers,
  F,
  GraphAutoencoderPredictChannels
> {
  const complete = (h: Partial<H>): H => {
    const full = { ...defaults, ...h }
    if (!(full.validationFraction >= 0 && full.validationFraction < 1))
      throw new OmaiError('value', `${who}: validationFraction must be in [0, 1)`)
    return { ...full, optimiser: completeOption(optimisers, full.optimiser) }
  }
  return observable<
    H,
    GraphAutoencoderState,
    GraphAutoencoderParams,
    GraphAutoencoderVerbs,
    string,
    LinkAnswers,
    F,
    GraphAutoencoderPredictChannels
  >(
    {
      name: who,
      // The rows of x are the nodes of one graph and a query is a pair of them, so there is no plane of features.
      kind: 'other',
      defaults,
      channels: { fit: fitChannels, predict: GRAPH_AUTOENCODER_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          hidden: int(1, 256, { default: h.hidden, label: 'hidden width' }),
          latent: int(1, 256, { default: h.latent, label: 'length of a node’s vector' }),
          steps: int(1, 10_000, { default: h.steps, label: 'steps' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
          negatives: choice(['all', 'sampled'], { default: h.negatives, label: 'non-edges per step' }),
          validationFraction: real(0, 0.9, { default: h.validationFraction, label: 'share of edges held out' }),
          ...extra(h),
        }),
      algorithm: (data, h, key) => {
        const { held, validation } = holdOut(data.x, h.validationFraction, foldIn(key, 2), who)
        const p = prepare(data.x, held, validation, who)
        const layers = layersOf(p.features.shape[1] ?? 0, h, variational, foldIn(key, 0))
        const tx: GradientTransformation = optimisers.make(h.optimiser)(h.learningRate)
        const training = pairsAt(p.positive, p.negative)
        return {
          name: variational ? 'variational-graph-autoencoder' : 'graph-autoencoder',
          config: { hidden: h.hidden, latent: h.latent, nodes: p.n },
          init: () => {
            const params = Object.fromEntries(layers.map((l, i) => [String(i), l.params])) as Params
            return { params, memory: tx.init(params), steps: 0, loss: 0, held, validation }
          },
          step: (s, ctx) => {
            const at = foldIn(ctx.key, 1)
            let parts: ReturnType<typeof lossOf> | undefined
            const g = valueAndGrad((params: Params): Value => {
              parts = lossOf(layers, params, p, h, at)
              return parts.total
            })(s.params)
            const u = tx.update(g.grad, s.memory, s.params)
            const params = applyUpdates(s.params, u.updates) as Params
            const loss = item(g.value as Tensor)
            // The parts were seen inside the gradient, so they are computed again, outside it, only when asked for.
            let again: ReturnType<typeof lossOf> | undefined
            const before = () => (again ??= lossOf(layers, s.params, p, h, at))
            if (ctx.wants('gae/loss')) ctx.log('gae/loss', loss)
            if (ctx.wants('gae/reconstruction')) ctx.log('gae/reconstruction', item(before().reconstruction as Tensor))
            if (variational && ctx.wants('gae/kl')) ctx.log('gae/kl', item(before().kl as Tensor))
            let made: ReturnType<typeof encode> | undefined
            const after = () => (made ??= encode(layers, params, p))
            const logits = () => logitsOf(after().mean)
            if (ctx.wants('gae/auc')) ctx.log('gae/auc', aucOf(logits(), training))
            if (validation !== null && ctx.wants('gae/validation-auc'))
              ctx.log('gae/validation-auc', aucOf(logits(), validation))
            if (ctx.wants('gae/embedding')) ctx.log('gae/embedding', after().mean as Tensor)
            if (ctx.wants('gae/probabilities')) ctx.log('gae/probabilities', sigmoid(logits()) as Tensor)
            if (variational && ctx.wants('gae/std')) ctx.log('gae/std', exp(after().logStd as Value) as Tensor)
            return { params, memory: u.state, steps: s.steps + 1, loss, held, validation }
          },
          done: (s) => divergedIfNotFinite(s.loss),
          // With these a session keeps checkpoints: it seeks back to any step and resumes or forks from there.
        }
      },
      maxSteps: (h) => h.steps,
      contract: () => ({
        'gae/loss': scalar({ description: 'the loss the step followed', quantity: 'objective', direction: 'lower' }),
      }),
      params: (s, data, h) => {
        const p = prepare(data.x, s.held, s.validation, who)
        const layers = layersOf(p.features.shape[1] ?? 0, h, variational)
        const at = s.validation === null ? [] : Array.from(toFlat(s.validation.at))
        return {
          embedding: stateToJson(encode(layers, s.params, p).mean as Tensor),
          validation:
            s.validation === null
              ? null
              : { x: at.map((i) => [Math.floor(i / p.n), i % p.n]), y: Array.from(toFlat(s.validation.y)) },
        }
      },
      chain: (p) => {
        const z = stateFromJson(p.embedding) as Tensor
        return (x, step) => {
          const ends = step('query/ends', () => {
            const pairs = asTensor(x, 'int32') as Tensor<'int32'>
            if (pairs.shape.length !== 2 || pairs.shape[1] !== 2)
              throw new OmaiError('shape', `${who}: a query is pairs of node indices [pairs, 2]`)
            const n = z.shape[0] ?? 0
            if (!toFlat(pairs).every((v) => v >= 0 && v < n))
              throw new OmaiError('value', `${who}: a node index is outside 0 to ${n - 1}`)
            const units = z.shape[1] ?? 0
            return reshape(take(z, reshape(pairs, [-1]), 0), [pairs.shape[0] ?? 0, 2, units]) as Tensor<'float64'>
          })
          const logits = step(
            'query/logits',
            () => sum(mul(sliceAxis(ends(), 1, 0, 1), sliceAxis(ends(), 1, 1, 2)), [1, 2]) as Tensor<'float64'>,
          )
          return {
            answers: {
              predicted: step('predicted', () => sigmoid(logits()) as Tensor),
              decision: step('decision', () => logits() as Tensor),
            },
            channels: { 'query/logits': logits, 'query/ends': ends },
          }
        }
      },
      verbs: (p, _h, chain) => {
        const embedding = stateFromJson(p.embedding) as Tensor
        const decisionFunction = (pairs: TensorLike): Tensor => chain(pairs).answers.decision()
        return {
          embedding,
          validation:
            p.validation === null
              ? undefined
              : {
                  x: asTensor(p.validation.x, 'int32') as Tensor<'int32'>,
                  y: asTensor(p.validation.y, 'float64') as Tensor<'float64'>,
                },
          nFeaturesIn: embedding.shape[0] ?? 0,
          predict: (pairs: TensorLike): Tensor => chain(pairs).answers.predicted(),
          decisionFunction,
          transform: (nodes: TensorLike): Tensor => take(embedding, asTensor(nodes, 'int32'), 0) as Tensor,
          probabilities: (): Tensor => sigmoid(logitsOf(embedding)) as Tensor,
          score: (data: LearnData): number =>
            rocAucScore(asTensor(requireTargets(data, who)) as Tensor, decisionFunction(data.x)).estimate.value,
        }
      },
      records: () => [],
    },
    complete(hyper),
  )
}

/**
 * A graph autoencoder: `fit` takes one graph as an adjacency matrix in `x` (node features may follow it, `[n, n + f]`;
 * with none, each node is its own feature) and learns a vector for every node. Queries are pairs of node indices:
 * `predict` gives the probability of an edge and `score` the area under the ROC curve over pairs with 0/1 targets.
 *
 * @param hyper - Changes to {@link GRAPH_AUTOENCODER_DEFAULTS}.
 * @returns The estimator.
 * @concept link-prediction
 * @index estimator Graph autoencoder: node vectors whose dot products predict edges.
 * @example
 * ```ts
 * import { graphAutoencoder } from 'omai-engine/networks'
 * // Two triangles joined by one edge.
 * const x = [[0, 1, 1, 0, 0, 0], [1, 0, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0],
 *            [0, 0, 1, 0, 1, 1], [0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 1, 0]]
 * const fitted = graphAutoencoder({ latent: 4, steps: 100 }).fit({ x })
 * fitted.score({ x: [[0, 1], [3, 4], [0, 4], [1, 5]], y: [1, 1, 0, 0] }) // => 1
 * ```
 */
export function graphAutoencoder(hyper: Partial<GraphAutoencoderHyper> = {}): GraphAutoencoder {
  checkOptions('graphAutoencoder', hyper, {
    hidden: 'number',
    latent: 'number',
    steps: 'number',
    optimiser: 'any',
    learningRate: 'number',
    negatives: ['all', 'sampled'],
    validationFraction: 'number',
  })
  return autoencoder<GraphAutoencoderHyper, GraphAutoencoderFitChannels>(
    'graphAutoencoder',
    false,
    GRAPH_AUTOENCODER_DEFAULTS,
    GRAPH_AUTOENCODER_FIT,
    () => ({}),
    hyper,
  )
}

/**
 * The variational graph autoencoder: as {@link graphAutoencoder}, but each node's vector is a Gaussian whose mean and
 * deviation the network gives. Training draws from it and adds `beta / n` times its KL from the standard normal to the
 * loss; queries use the means. The loss is PyTorch Geometric's `recon_loss` plus `kl_loss` over the number of nodes.
 *
 * @param hyper - Changes to {@link VARIATIONAL_GRAPH_AUTOENCODER_DEFAULTS}.
 * @returns The estimator.
 * @concept link-prediction
 * @index estimator Variational graph autoencoder (VGAE) for links and node vectors.
 * @example
 * ```ts
 * import { variationalGraphAutoencoder } from 'omai-engine/networks'
 * const x = [[0, 1, 1, 0, 0, 0], [1, 0, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0],
 *            [0, 0, 1, 0, 1, 1], [0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 1, 0]]
 * const fitted = variationalGraphAutoencoder({ latent: 4, steps: 100 }).fit({ x })
 * fitted.predict([[0, 1], [0, 4]]).shape // => [2]
 * ```
 */
export function variationalGraphAutoencoder(
  hyper: Partial<VariationalGraphAutoencoderHyper> = {},
): VariationalGraphAutoencoder {
  checkOptions('variationalGraphAutoencoder', hyper, {
    beta: 'number',
    hidden: 'number',
    latent: 'number',
    steps: 'number',
    optimiser: 'any',
    learningRate: 'number',
    negatives: ['all', 'sampled'],
    validationFraction: 'number',
  })
  return autoencoder<VariationalGraphAutoencoderHyper, VariationalGraphAutoencoderFitChannels>(
    'variationalGraphAutoencoder',
    true,
    VARIATIONAL_GRAPH_AUTOENCODER_DEFAULTS,
    VARIATIONAL_GRAPH_AUTOENCODER_FIT,
    (h) => ({ beta: real(0, 100, { default: h.beta, label: 'beta' }) }),
    hyper,
  )
}
