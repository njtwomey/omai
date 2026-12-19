/**
 * Classifying and regressing whole graphs. Every graph of a batch goes through the same message-passing layers (the
 * batch is their disjoint union), a pooling turns each graph's node vectors into one vector, and a small network reads
 * the answer from it. A row of `x` is a graph (`stackGraphs`), so splitting and cross validation work as on a table.
 *
 * Every graph is read with all its nodes on every pass, so this is for small graphs and few of them.
 *
 * What a network of this kind can tell apart is bounded: with the same input on every node, message passing cannot
 * distinguish graphs that the Weisfeiler-Leman colouring cannot, such as one cycle of six nodes and two triangles.
 * Inputs that see further (`random-walk`) lift the bound; `graph/embedding` shows the graphs' vectors separating, or
 * not.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError, range } from '../base/index.ts'
import { batchGraphs, type GraphBatch } from '../data/index.ts'
import { type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type LearnData, requireTargets, type Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { randomWalkPositionalEncoding } from '../graph/index.ts'
import { crossEntropy } from '../losses/index.ts'
import { r2Score } from '../metrics/index.ts'
import {
  attentionPool,
  diffPool,
  GATv2Conv,
  GCNConv,
  GINConv,
  type GraphInput,
  globalPool,
  Linear,
  type Module,
  mlp,
  type Params,
  relu,
  SAGEConv,
  toDenseBatch,
  topKPool,
} from '../nn/index.ts'
import { applyUpdates, type GradientTransformation, optimisers } from '../optim/index.ts'
import { foldIn, type Key, normal, permutation } from '../random/index.ts'
import {
  choice,
  completeOption,
  dict,
  int,
  knobOption,
  type OptionTable,
  optionTable,
  real,
  type SpaceValue,
} from '../space/index.ts'
import {
  add,
  argmax,
  asTensor,
  bincount,
  cast,
  div,
  equal,
  expandDims,
  eye,
  full,
  greater,
  item,
  matmul,
  maximum,
  mean,
  minimum,
  mul,
  oneHot,
  ones,
  reshape,
  searchsorted,
  segmentSum,
  sliceAxis,
  softmax,
  sqrt,
  square,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  toFlat,
  unique,
  type Value,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  divergedIfNotFinite,
  onceChannel,
  type RealSteps,
  type Step,
  type Steps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

/** What a graph network reads at each node. `auto` is `features` when the graphs have any, else `degree`. */
export type GraphInputs = 'auto' | 'features' | 'constant' | 'degree' | 'random-walk'

/** The degrees told apart by `degree` inputs: 0 to 7, and 8 or more. */
const DEGREE_BINS = 9
/** The walk lengths of `random-walk` inputs: the chance of being back after 1 to 8 steps. */
const WALK_LENGTH = 8

/** A message-passing layer of some widths. */
export type GraphLayerMaker = (inWidth: number, outWidth: number, key?: Key) => Module<GraphInput, Value>

const keyed = (key: Key | undefined): { readonly key?: Key } => (key === undefined ? {} : { key })

/**
 * The message-passing layers as one slot: the graph isomorphism layer (default), the graph convolution, GraphSAGE and
 * the graph attention layer GATv2.
 *
 * @index table Message-passing layers of a graph network as one slot.
 * @example
 * ```ts
 * import { graphLayers } from 'omai-engine/networks'
 * graphLayers.names // => ['gin', 'gcn', 'sage', 'gat']
 * graphLayers.make({ kind: 'gcn' })(3, 8).outputShape([5, 3]) // => [5, 8]
 * ```
 */
export const graphLayers: OptionTable<GraphLayerMaker, null> = optionTable({
  gin: knobOption<GraphLayerMaker, null>(
    'graph isomorphism: a small network of each node plus the sum of its neighbours',
    null,
    dict({}),
    () => (i: number, o: number, key?: Key) => new GINConv(mlp([i, o, o], keyed(key))),
  ),
  gcn: knobOption<GraphLayerMaker, null>(
    'graph convolution: a linear map of the degree-weighted average over the neighbourhood',
    null,
    dict({}),
    () => (i: number, o: number, key?: Key) => new GCNConv(i, o, keyed(key)),
  ),
  sage: knobOption<GraphLayerMaker, null>(
    'GraphSAGE: the mean of the neighbours and the node itself, each with its own weights',
    null,
    dict({}),
    () => (i: number, o: number, key?: Key) => new SAGEConv(i, o, keyed(key)),
  ),
  gat: knobOption<GraphLayerMaker, null>(
    'graph attention (GATv2): the neighbours weighted by a learnt attention, averaged over the heads',
    null,
    dict({ heads: int(1, 16, { default: 2, label: 'attention heads' }) }),
    (k) => (i: number, o: number, key?: Key) =>
      new GATv2Conv(i, o, { heads: k('heads'), concat: false, ...keyed(key) }),
  ),
})

/** What a pooling makes of a batch of node vectors `[N, d]`. */
export interface Pooled {
  /** One vector a graph `[g, width]`. */
  readonly vector: Value
  /** The share of each node in its graph's vector `[N]`. */
  readonly weights: Value
  /** The clusters a learnt pooling put the nodes in `[g, places, k]`, for one that does. */
  readonly assignment?: Value
  /** The adjacency of the clusters `[g, k, k]`, with the assignment. */
  readonly coarse?: Value
  /** Added to the loss: what keeps a learnt clustering sensible. */
  readonly penalty?: Value
}

/** A pooling of node vectors into one vector a graph, with parameters of its own when it learns. */
export interface GraphPooling {
  /** The parameters for node vectors of a width. */
  init(width: number, key: Key): Params
  /** The graphs' vectors and each node's share in them. */
  apply(params: Params, h: Value, batch: GraphBatch): Pooled
}

/** A pooling with nothing to learn: the sum, mean or maximum over each graph's nodes. */
function fixedPooling(reduce: 'sum' | 'mean' | 'max'): GraphPooling {
  return {
    init: () => ({}),
    apply: (_params, h, b) => {
      const vector = globalPool(h, b.batch, reduce, b.numGraphs)
      const nodes = h.shape[0] ?? 0
      if (reduce === 'sum') return { vector, weights: ones([nodes]) }
      if (reduce === 'mean') return { vector, weights: div(1, take(b.counts, b.batch, 0)) as Value }
      // The share of the units at which a node holds its graph's maximum, ties split.
      const hit = cast(equal(h, take(vector, b.batch, 0)), 'float64')
      const ties = take(globalPool(hit, b.batch, 'sum', b.numGraphs), b.batch, 0)
      return { vector, weights: mean(div(hit, maximum(ties, 1)), 1) }
    },
  }
}

/** A sum over the nodes weighted by a learnt attention. */
const attentionPooling: GraphPooling = {
  init: (width, key) => ({ gate: new Linear(width, 1, { key }).params }),
  apply: (params, h, b) => {
    const gate = new Linear(h.shape[1] ?? 0, 1).apply(params['gate'] as Params, h) as Value
    const { x, weights } = attentionPool(h, reshape(gate, [-1]), b.batch, b.numGraphs)
    return { vector: x, weights }
  },
}

/** The mean of the best-scoring nodes of each graph, the scores learnt. */
function topKPooling(ratio: number): GraphPooling {
  return {
    init: (width, key) => ({ score: normal(key, [width]) }),
    apply: (params, h, b) => {
      const kept = topKPool(h, b.edgeIndex, params['score'] as Value, { ratio, batch: toFlat(b.batch) })
      const batch = asTensor([...kept.batch], 'int32') as Tensor<'int32'>
      const perm = asTensor([...kept.perm], 'int32') as Tensor<'int32'>
      const count = bincount(batch, b.numGraphs) as Tensor
      // Every kept node has the same share, one over the number kept in its graph; a dropped node has none.
      const share = div(1, take(count, batch, 0))
      return {
        vector: globalPool(kept.x, batch, 'mean', b.numGraphs),
        weights: segmentSum(share, perm, h.shape[0] ?? 0),
      }
    },
  }
}

/**
 * DiffPool: a second graph convolution assigns every node softly to a few clusters, the clusters and the edges between
 * them make a smaller graph, one more convolution runs on that graph and its clusters are summed.
 */
function diffPooling(clusters: number, linkWeight: number, entropyWeight: number): GraphPooling {
  return {
    init: (width, key) => ({
      assign: new GCNConv(width, clusters, { key: foldIn(key, 0) }).params,
      coarse: new Linear(width, width, { key: foldIn(key, 1) }).params,
    }),
    apply: (params, h, b) => {
      const width = h.shape[1] ?? 0
      const scores = new GCNConv(width, clusters).apply(params['assign'] as Params, {
        x: h,
        edgeIndex: b.edgeIndex,
        edgeWeight: b.edgeWeight,
      })
      const dense = (v: Value): Value => toDenseBatch(v, b.index, b.numGraphs, b.places)
      const pooled = diffPool(dense(h), b.adjacency, dense(scores), b.present)
      // The graph convolution of the coarse graph, dense: D^-1/2 (A + I) D^-1/2 X.
      const looped = add(pooled.adjacency, eye(clusters))
      const scale = div(1, sqrt(maximum(sum(looped, 2), 1e-12)))
      const normalised = mul(mul(expandDims(scale, 2), looped), expandDims(scale, 1))
      const linear = new Linear(width, width)
      const messages = reshape(matmul(normalised, pooled.x), [b.numGraphs * clusters, width])
      const next = relu(linear.apply(params['coarse'] as Params, messages) as Value) as Value
      return {
        vector: sum(reshape(next, [b.numGraphs, clusters, width]), 1),
        weights: ones([h.shape[0] ?? 0]),
        assignment: pooled.assignment,
        coarse: pooled.adjacency,
        penalty: add(mul(pooled.linkLoss, linkWeight), mul(pooled.entropyLoss, entropyWeight)),
      }
    },
  }
}

/**
 * The poolings of a graph network as one slot. The sum (default), mean and maximum have nothing to learn: a sum can
 * count, a mean says what a graph is made of and not how much of it there is, and a maximum says whether something is
 * there. `attention` learns which nodes matter, `topk` which to keep, and `diffpool` groups the nodes into clusters
 * and works on the smaller graph of the clusters.
 *
 * @index table Graph poolings: sum, mean, max, attention, top-k and DiffPool.
 * @example
 * ```ts
 * import { graphPoolings } from 'omai-engine/networks'
 * graphPoolings.names // => ['sum', 'mean', 'max', 'attention', 'topk', 'diffpool']
 * ```
 */
export const graphPoolings: OptionTable<GraphPooling, null> = optionTable({
  sum: knobOption('the sum of the node vectors: counts', null, dict({}), () => fixedPooling('sum')),
  mean: knobOption('the mean of the node vectors: proportions, whatever the size', null, dict({}), () =>
    fixedPooling('mean'),
  ),
  max: knobOption('the largest value of each unit over the nodes: whether something is there', null, dict({}), () =>
    fixedPooling('max'),
  ),
  attention: knobOption('a sum weighted by a learnt attention over the nodes', null, dict({}), () => attentionPooling),
  topk: knobOption(
    'the mean of the share of the nodes that score highest, the scores learnt',
    null,
    dict({ ratio: real(0.05, 1, { default: 0.5, label: 'share of nodes kept' }) }),
    (k) => topKPooling(k('ratio')),
  ),
  diffpool: knobOption(
    'a learnt soft clustering into a smaller graph, then a convolution on it (DiffPool)',
    null,
    dict({
      clusters: int(2, 64, { default: 3, label: 'clusters' }),
      linkWeight: real(0, 100, { default: 10, label: 'weight of the link loss' }),
      entropyWeight: real(0, 100, { default: 0.1, label: 'weight of the entropy loss' }),
    }),
    (k) => diffPooling(k('clusters'), k('linkWeight'), k('entropyWeight')),
  ),
})

/** The hyperparameters of {@link graphClassifier} and {@link graphRegressor}. */
export interface GraphLevelHyper {
  /** The `graphLayers` option (default GIN). */
  readonly layer: SpaceValue
  /** The number of message-passing layers (default 3). */
  readonly layers: number
  /** The width of the node vectors (default 16). */
  readonly hidden: number
  /** What each node starts with (default `auto`). */
  readonly inputs: GraphInputs
  /** The `graphPoolings` option (default sum). */
  readonly pooling: SpaceValue
  /** Passes over the training graphs (default 40). */
  readonly epochs: number
  /** Graphs a step (default 32). */
  readonly batchSize: number
  /** The `optimisers` option (default Adam). */
  readonly optimiser: SpaceValue
  readonly learningRate: number
}

/** The defaults of {@link graphClassifier} and {@link graphRegressor}. */
export const GRAPH_LEVEL_DEFAULTS: GraphLevelHyper = {
  layer: { kind: 'gin' },
  layers: 3,
  hidden: 16,
  inputs: 'auto',
  pooling: { kind: 'sum' },
  epochs: 40,
  batchSize: 32,
  optimiser: { kind: 'adam' },
  learningRate: 0.01,
}

/** What a training of either graph estimator reports. */
interface GraphNetworkChannels {
  /** The loss of the step's batch, before its update. */
  readonly 'graph/loss': RealSteps
  /** One vector for every training graph `[graphs, units]`. */
  readonly 'graph/embedding': TensorSteps<'float64'>
  /** The share of every node in its graph's vector `[graphs, places]`. */
  readonly 'graph/weights': TensorSteps<'float64'>
  /** How every node is assigned to clusters `[graphs, places, clusters]`; one cluster unless the pooling is DiffPool. */
  readonly 'graph/assignment': TensorSteps<'float64'>
  /** The adjacency of the clusters `[graphs, clusters, clusters]`. */
  readonly 'graph/coarse': TensorSteps<'float64'>
  /** The pooling's own penalty in the loss (DiffPool's link and entropy losses), 0 for the others. */
  readonly 'graph/penalty': RealSteps
}

/** What a training of {@link graphClassifier} can report. */
export interface GraphClassifierChannels extends GraphNetworkChannels {
  /** The share of the training graphs classified right. */
  readonly 'graph/accuracy': RealSteps
  /** The class probabilities of every training graph `[graphs, classes]`. */
  readonly 'graph/probabilities': TensorSteps<'float64'>
}

/** What a training of {@link graphRegressor} can report. */
export interface GraphRegressorChannels extends GraphNetworkChannels {
  /** The root mean squared error on the training graphs, in the target's units. */
  readonly 'graph/error': RealSteps
  /** The prediction for every training graph `[graphs]`. */
  readonly 'graph/predictions': TensorSteps<'float64'>
}

/** What lies behind a query of a graph estimator. */
export interface GraphLevelPredictChannels {
  /** The vector of every node after the last layer `[graphs, places, units]`. */
  readonly 'query/nodes': Tensor<'float64'>
  /** The vector of each graph `[graphs, units]`. */
  readonly 'query/embedding': Tensor<'float64'>
  /** The share of every node in its graph's vector `[graphs, places]`. */
  readonly 'query/weights': Tensor<'float64'>
  /** How every node is assigned to clusters `[graphs, places, clusters]`. */
  readonly 'query/assignment': Tensor<'float64'>
  /** The adjacency of the clusters `[graphs, clusters, clusters]`. */
  readonly 'query/coarse': Tensor<'float64'>
  /** The output of the last layer `[graphs, outputs]`; a regressor's is in standard units. */
  readonly 'query/logits': Tensor<'float64'>
}

const SHARED_FIT = {
  'graph/loss': stepChannels.real('loss of the batch, before its update', 'lower'),
  'graph/embedding': stepChannels.float64('the vector of every training graph', 'graphs', 'units'),
  'graph/weights': stepChannels.float64('share of every node in its graph’s vector', 'graphs', 'places'),
  'graph/assignment': stepChannels.float64('assignment of every node to clusters', 'graphs', 'places', 'clusters'),
  'graph/coarse': stepChannels.float64('adjacency of the clusters', 'graphs', 'clusters', 'clusters'),
  'graph/penalty': stepChannels.real('the pooling’s own penalty in the loss', 'lower'),
}

/** The fit channels of {@link graphClassifier}. */
export const GRAPH_CLASSIFIER_FIT: ChannelTable<GraphClassifierChannels> = {
  ...SHARED_FIT,
  'graph/accuracy': stepChannels.real('share of the training graphs classified right', 'higher'),
  'graph/probabilities': stepChannels.float64('class probabilities of every training graph', 'graphs', 'classes'),
}

/** The fit channels of {@link graphRegressor}. */
export const GRAPH_REGRESSOR_FIT: ChannelTable<GraphRegressorChannels> = {
  ...SHARED_FIT,
  'graph/error': stepChannels.real('root mean squared error on the training graphs', 'lower'),
  'graph/predictions': stepChannels.float64('the prediction for every training graph', 'graphs'),
}

/** The predict channels of the graph estimators. */
export const GRAPH_LEVEL_PREDICT: ChannelTable<GraphLevelPredictChannels> = {
  'query/nodes': onceChannel('vector of every node', valueTypes.float64(['graphs', 'places', 'units'])),
  'query/embedding': onceChannel('vector of each graph', valueTypes.float64(['graphs', 'units'])),
  'query/weights': onceChannel('share of every node in its graph’s vector', valueTypes.float64(['graphs', 'places'])),
  'query/assignment': onceChannel(
    'assignment of every node to clusters',
    valueTypes.float64(['graphs', 'places', 'clusters']),
  ),
  'query/coarse': onceChannel('adjacency of the clusters', valueTypes.float64(['graphs', 'clusters', 'clusters'])),
  'query/logits': onceChannel('output of the last layer', valueTypes.float64(['graphs', 'outputs'])),
}

/** A fitted graph network as data. */
export type GraphLevelParams = {
  readonly weights: Json
  /** What the nodes start with, `auto` resolved. */
  readonly inputs: Exclude<GraphInputs, 'auto'>
  /** The width of a node's input. */
  readonly inWidth: number
  readonly layer: SpaceValue
  readonly layers: number
  readonly hidden: number
  readonly pooling: SpaceValue
  /** The class labels, sorted (a classifier). */
  readonly classes?: number[]
  /** The mean and scale of the training targets (a regressor). */
  readonly centre?: number
  readonly scale?: number
}

/** What a fitted graph classifier does. */
export interface GraphClassifierVerbs extends Verbs {
  readonly classes: readonly number[]
  /** The class of each graph of a stack. */
  readonly predict: (graphs: TensorLike) => Tensor
  /** The class probabilities of each graph `[graphs, classes]`. */
  readonly predictProba: (graphs: TensorLike) => Tensor
  /** Accuracy on graphs with their labels. */
  readonly score: (data: LearnData) => number
}

/** What a fitted graph regressor does. */
export interface GraphRegressorVerbs extends Verbs {
  /** The value for each graph of a stack. */
  readonly predict: (graphs: TensorLike) => Tensor
  /** R^2 on graphs with their targets. */
  readonly score: (data: LearnData) => number
}

/** The state of a training: the weights, the optimiser's memory and the steps taken. */
export interface GraphLevelState {
  readonly params: Params
  readonly memory: unknown
  readonly steps: number
  /** The loss of the last batch. */
  readonly loss: number
  /** The key of the epoch's shuffle, drawn from the step key at the epoch's first step. */
  readonly shuffle: Key
}

/** The answers of a graph classifier's query. */
export interface GraphClassifierAnswers {
  readonly predicted: Tensor
  readonly proba: Tensor
}

/** The answers of a graph regressor's query. */
export interface GraphRegressorAnswers {
  readonly predicted: Tensor
}

/** {@link graphClassifier} with typed observables. */
export type GraphClassifier = ObservableEstimator<
  GraphLevelHyper,
  GraphLevelState,
  GraphLevelParams,
  GraphClassifierVerbs,
  string,
  GraphClassifierAnswers,
  GraphClassifierChannels,
  GraphLevelPredictChannels
>

/** {@link graphRegressor} with typed observables. */
export type GraphRegressor = ObservableEstimator<
  GraphLevelHyper,
  GraphLevelState,
  GraphLevelParams,
  GraphRegressorVerbs,
  string,
  GraphRegressorAnswers,
  GraphRegressorChannels,
  GraphLevelPredictChannels
>

const spaceOf = (h: GraphLevelHyper) =>
  dict({
    layer: graphLayers.space,
    layers: int(1, 16, { default: h.layers, label: 'layers' }),
    hidden: int(1, 256, { default: h.hidden, label: 'hidden width' }),
    inputs: choice(['auto', 'features', 'constant', 'degree', 'random-walk'], {
      default: h.inputs,
      label: 'node inputs',
    }),
    pooling: graphPoolings.space,
    epochs: int(1, 10_000, { default: h.epochs, label: 'epochs' }),
    batchSize: int(1, 1024, { default: h.batchSize, label: 'graphs a step' }),
    optimiser: optimisers.space,
    learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
  })

const complete = (h: Partial<GraphLevelHyper>): GraphLevelHyper => ({
  ...GRAPH_LEVEL_DEFAULTS,
  ...h,
  layer: completeOption(graphLayers, h.layer ?? GRAPH_LEVEL_DEFAULTS.layer),
  pooling: completeOption(graphPoolings, h.pooling ?? GRAPH_LEVEL_DEFAULTS.pooling),
  optimiser: completeOption(optimisers, h.optimiser ?? GRAPH_LEVEL_DEFAULTS.optimiser),
})

const widthOfFeatures = (x: TensorLike): number => {
  const [, n = 0, width = 0] = (asTensor(x, 'float64') as Tensor).shape
  return width > n ? width - n - 1 : 0
}

/** The inputs a choice comes to for some graphs. */
function resolveInputs(choiceOf: GraphInputs, features: number, who: string): Exclude<GraphInputs, 'auto'> {
  if (choiceOf === 'auto') return features > 0 ? 'features' : 'degree'
  if (choiceOf === 'features' && features === 0)
    throw new OmaiError('value', `${who}: inputs 'features' needs graphs with node features`)
  return choiceOf
}

const inWidthOf = (inputs: Exclude<GraphInputs, 'auto'>, features: number): number =>
  ({ features, constant: 1, degree: DEGREE_BINS, 'random-walk': WALK_LENGTH })[inputs]

/** What every node of a batch starts with `[N, width]`. */
function nodeInputs(b: GraphBatch, inputs: Exclude<GraphInputs, 'auto'>, width: number, who: string): Value {
  const nodes = b.batch.shape[0] ?? 0
  if (inputs === 'constant') return ones([nodes, 1])
  if (inputs === 'features') {
    const got = b.features?.shape[1] ?? 0
    if (got !== width) throw new OmaiError('shape', `${who}: expected ${width} node features, got ${got}`)
    return b.features as Tensor
  }
  const places = b.numGraphs * b.places
  if (inputs === 'degree') {
    const degrees = reshape(sum(cast(greater(b.adjacency, 0), 'float64'), 2), [places])
    const bins = minimum(take(degrees, b.index, 0), DEGREE_BINS - 1)
    return oneHot(cast(bins, 'int32'), DEGREE_BINS)
  }
  const back = randomWalkPositionalEncoding(b.adjacency, WALK_LENGTH, { weighted: false })
  return take(reshape(back, [places, WALK_LENGTH]), b.index, 0)
}

/** The modules of a network. */
interface Network {
  readonly convs: readonly Module<GraphInput, Value>[]
  readonly pooling: GraphPooling
  readonly head: Module
}

interface GraphNetworkShape {
  readonly inWidth: number
  readonly layer: SpaceValue
  readonly layers: number
  readonly hidden: number
  readonly pooling: SpaceValue
}

function networkOf(shape: GraphNetworkShape, outputs: number, key?: Key): Network {
  const make = graphLayers.make(shape.layer)
  return {
    convs: range(shape.layers).map((i) =>
      make(i === 0 ? shape.inWidth : shape.hidden, shape.hidden, key ? foldIn(key, i) : undefined),
    ),
    pooling: graphPoolings.make(shape.pooling),
    head: mlp([shape.hidden, shape.hidden, outputs], keyed(key ? foldIn(key, shape.layers) : undefined)),
  }
}

const weightsOf = (net: Network, width: number, key: Key): Params =>
  ({
    conv: Object.fromEntries(net.convs.map((c, i) => [String(i), c.params])),
    pool: net.pooling.init(width, key),
    head: net.head.params,
  }) as Params

/** One pass: the node vectors, the graphs' vectors and the output of the head. */
function forward(net: Network, params: Params, b: GraphBatch, start: Value) {
  const conv = params['conv'] as Params
  let h = start
  for (const [i, layer] of net.convs.entries()) {
    const z = layer.apply(conv[String(i)] as Params, { x: h, edgeIndex: b.edgeIndex, edgeWeight: b.edgeWeight })
    h = relu(z) as Value
  }
  const made = net.pooling.apply(params['pool'] as Params, h, b)
  const out = net.head.apply(params['head'] as Params, made.vector) as Value
  return { nodes: h, pooled: clustered(made, b), out }
}

/** A pooling that keeps each graph together is one cluster holding every node, and costs nothing. */
function clustered(p: Pooled, b: GraphBatch): Required<Pooled> {
  const one = (): Value => expandDims(b.present, 2)
  return {
    vector: p.vector,
    weights: p.weights,
    assignment: p.assignment ?? one(),
    coarse: p.coarse ?? sum(sum(b.adjacency, 2, true), 1, true),
    penalty: p.penalty ?? asTensor(0),
  }
}

/** The training graphs read once: their stack, the width of their features and the inputs their nodes start with. */
function prepare(data: LearnData, h: GraphLevelHyper, who: string) {
  const x = asTensor(data.x, 'float64') as Tensor
  const all = batchGraphs(x)
  const features = widthOfFeatures(x)
  const inputs = resolveInputs(h.inputs, features, who)
  const inWidth = inWidthOf(inputs, features)
  const starts = asTensor(nodeInputs(all, inputs, inWidth, who), 'float64') as Tensor
  // Padded as the graphs are, so that the rows of a batch of graphs can be taken from it.
  const dense = toDenseBatch(starts, all.index, all.numGraphs, all.places) as Tensor
  return { x, all, inputs, inWidth, starts, dense }
}

/** The graphs at some rows of the training stack, with what their nodes start with. */
function batchOf(p: ReturnType<typeof prepare>, rows: Tensor) {
  const b = batchGraphs(take(p.x, rows, 0))
  const g = b.numGraphs * b.places
  return { b, start: take(reshape(take(p.dense, rows, 0), [g, p.inWidth]), b.index, 0) as Value }
}

interface Task {
  readonly name: 'graphClassifier' | 'graphRegressor'
  /** The targets as the network learns them, and how many outputs it has. */
  targets(data: LearnData): {
    readonly t: Tensor
    readonly outputs: number
    readonly classes?: number[]
    readonly centre?: number
    readonly scale?: number
  }
  /** The loss of each graph `[g]`. */
  losses(out: Value, t: Tensor): Value
}

const rowsOf = (data: LearnData, who: string): Tensor => {
  const y = asTensor(requireTargets(data, who), 'float64') as Tensor
  const g = (asTensor(data.x, 'float64') as Tensor).shape[0] ?? 0
  if (y.shape.length !== 1 || y.shape[0] !== g)
    throw new OmaiError('shape', `${who}: one target a graph, got ${y.shape.join(' x ')} for ${g} graphs`)
  return y
}

const classification: Task = {
  name: 'graphClassifier',
  targets: (data) => {
    const y = rowsOf(data, 'graphClassifier')
    const classes = unique(y).values as Tensor
    const k = classes.shape[0] ?? 0
    if (k < 2) throw new OmaiError('value', 'graphClassifier: needs graphs of at least two classes')
    return { t: searchsorted(classes, y), outputs: k, classes: toFlat(classes) as number[] }
  },
  losses: (out, t) => crossEntropy(out, t, { reduction: 'none' }),
}

const regression: Task = {
  name: 'graphRegressor',
  targets: (data) => {
    const y = rowsOf(data, 'graphRegressor')
    const centre = item(mean(y))
    const scale = item(sqrt(mean(square(sub(y, centre))))) || 1
    return { t: asTensor(div(sub(y, centre), scale), 'float64') as Tensor, outputs: 1, centre, scale }
  },
  losses: (out, t) => square(sub(reshape(out, [-1]), t)),
}

function estimator<V extends Verbs, A, F>(
  task: Task,
  fitChannels: ChannelTable<F>,
  answers: (p: GraphLevelParams, out: () => Value, step: Steps) => { readonly [N in keyof A]: Step<A[N]> },
  verbs: (p: GraphLevelParams, chain: (x: TensorLike) => { readonly answers: object }) => V,
  logTask: (
    ctx: { wants(path: string): boolean; log(path: string, value: unknown): void },
    out: () => Value,
    p: ReturnType<Task['targets']>,
    data: LearnData,
  ) => void,
  hyper: Partial<GraphLevelHyper>,
) {
  return observable<GraphLevelHyper, GraphLevelState, GraphLevelParams, V, string, A, F, GraphLevelPredictChannels>(
    {
      name: task.name,
      // Not 'classifier' or 'regressor': the standard decision surface of those kinds is drawn over two columns of a
      // feature table, and a row here is a graph.
      kind: 'other',
      defaults: GRAPH_LEVEL_DEFAULTS,
      channels: { fit: fitChannels, predict: GRAPH_LEVEL_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: spaceOf,
      algorithm: (data, h, key) => {
        const who = task.name
        const p = prepare(data, h, who)
        const goal = task.targets(data)
        const rowWeights =
          data.weights === undefined
            ? (full([p.all.numGraphs], 1) as Tensor)
            : (asTensor(data.weights, 'float64') as Tensor)
        const net = networkOf({ ...h, inWidth: p.inWidth }, goal.outputs, foldIn(key, 0))
        const tx: GradientTransformation = optimisers.make(h.optimiser)(h.learningRate)
        const graphs = p.all.numGraphs
        const perEpoch = Math.ceil(graphs / h.batchSize)
        const batchRows = (t: number, shuffle: Key): Tensor => {
          const order = permutation(shuffle, graphs)
          const at = (t % perEpoch) * h.batchSize
          return sliceAxis(order, 0, at, Math.min(at + h.batchSize, graphs)) as Tensor
        }
        return {
          name: 'graph-level-network',
          config: { layers: h.layers, hidden: h.hidden, graphs, batchSize: h.batchSize, inputs: p.inputs },
          init: (first) => {
            const params = weightsOf(net, h.hidden, foldIn(key, 0))
            return { params, memory: tx.init(params), steps: 0, loss: 0, shuffle: first }
          },
          step: (s, ctx) => {
            // Each epoch's order is drawn from the step key of its first step, so a fork on another seed reshuffles.
            const shuffle = s.steps % perEpoch === 0 ? foldIn(ctx.key, 1) : s.shuffle
            const rows = batchRows(s.steps, shuffle)
            const { b, start } = batchOf(p, rows)
            const t = take(goal.t, rows, 0) as Tensor
            const w = take(rowWeights, rows, 0) as Tensor
            const lossOf = (params: Params): Value => {
              const pass = forward(net, params, b, start)
              return add(div(sum(mul(task.losses(pass.out, t), w)), sum(w)), pass.pooled.penalty)
            }
            const { value, grad } = valueAndGrad(lossOf)(s.params)
            const u = tx.update(grad, s.memory, s.params)
            const params = applyUpdates(s.params, u.updates) as Params
            const loss = item(value as Tensor)
            if (ctx.wants('graph/loss')) ctx.log('graph/loss', loss)
            let pass: ReturnType<typeof forward> | undefined
            const every = () => {
              pass ??= forward(net, params, p.all, p.starts)
              return pass
            }
            if (ctx.wants('graph/embedding')) ctx.log('graph/embedding', every().pooled.vector as Tensor)
            if (ctx.wants('graph/weights'))
              ctx.log(
                'graph/weights',
                toDenseBatch(every().pooled.weights, p.all.index, graphs, p.all.places) as Tensor,
              )
            if (ctx.wants('graph/assignment')) ctx.log('graph/assignment', every().pooled.assignment as Tensor)
            if (ctx.wants('graph/coarse')) ctx.log('graph/coarse', every().pooled.coarse as Tensor)
            if (ctx.wants('graph/penalty')) ctx.log('graph/penalty', item(every().pooled.penalty as Tensor))
            logTask(ctx as never, () => every().out, goal, data)
            return { params, memory: u.state, steps: s.steps + 1, loss, shuffle }
          },
          done: (s) => divergedIfNotFinite(s.loss),
          // With these a session keeps checkpoints: it seeks back to any step and resumes or forks from there.
        }
      },
      maxSteps: (h, data) =>
        h.epochs * Math.ceil(((asTensor(data.x, 'float64') as Tensor).shape[0] ?? 0) / h.batchSize),
      contract: () => ({
        'graph/loss': scalar({
          description: 'loss of the batch, before its update',
          quantity: 'objective',
          direction: 'lower',
        }),
      }),
      params: (s, data, h) => {
        const x = asTensor(data.x, 'float64') as Tensor
        const features = widthOfFeatures(x)
        const inputs = resolveInputs(h.inputs, features, task.name)
        const { classes, centre, scale } = task.targets(data)
        return {
          weights: stateToJson(s.params),
          inputs,
          inWidth: inWidthOf(inputs, features),
          layer: h.layer,
          layers: h.layers,
          hidden: h.hidden,
          pooling: h.pooling,
          ...(classes === undefined ? {} : { classes }),
          ...(centre === undefined ? {} : { centre }),
          ...(scale === undefined ? {} : { scale }),
        }
      },
      chain: (p) => {
        const net = networkOf(p, p.classes?.length ?? 1)
        const weights = stateFromJson(p.weights) as Params
        return (x, step) => {
          const run = step('network', () => {
            const b = batchGraphs(x)
            return { b, ...forward(net, weights, b, nodeInputs(b, p.inputs, p.inWidth, task.name)) }
          })
          const logits = step('query/logits', () => run().out as Tensor<'float64'>)
          return {
            answers: answers(p, logits, step),
            channels: {
              'query/nodes': step('query/nodes', () => {
                const { b, nodes } = run()
                return toDenseBatch(nodes, b.index, b.numGraphs, b.places) as Tensor<'float64'>
              }),
              'query/embedding': step('query/embedding', () => run().pooled.vector as Tensor<'float64'>),
              'query/weights': step('query/weights', () => {
                const { b, pooled } = run()
                return toDenseBatch(pooled.weights, b.index, b.numGraphs, b.places) as Tensor<'float64'>
              }),
              'query/assignment': step('query/assignment', () => run().pooled.assignment as Tensor<'float64'>),
              'query/coarse': step('query/coarse', () => run().pooled.coarse as Tensor<'float64'>),
              'query/logits': logits,
            },
          }
        }
      },
      verbs: (p, _h, chain) => verbs(p, chain),
      records: () => [],
    },
    complete(hyper),
  )
}

/** The values a regressor's output stands for. */
const inUnits = (out: Value, p: { readonly centre?: number; readonly scale?: number }): Tensor =>
  add(mul(reshape(out, [-1]), p.scale ?? 1), p.centre ?? 0) as Tensor

/**
 * A graph network that classifies whole graphs. Its `kind` is `other`, so pass `cv: stratifiedKFold(k)` to cross
 * validation to keep the classes' shares in every fold. `fit` takes the graphs as one tensor in `x`, a row a graph
 * (`stackGraphs`, or plain adjacency matrices `[g, n, n]`), and a class label per graph in `y`. Message-passing layers
 * run on all the graphs of a batch at once, a pooling makes one vector of each graph, and a two-layer network reads the
 * class from it. Sample `weights` weigh the graphs in the loss.
 *
 * @param hyper - Changes to {@link GRAPH_LEVEL_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Graph classifier: message passing, pooling over each graph, batched.
 * @example
 * ```ts
 * import { graphRecord, stackGraphs } from 'omai-engine/data'
 * import { graphClassifier } from 'omai-engine/networks'
 * import { toFlat } from 'omai-engine/tensor'
 * // Triangles against paths of three nodes.
 * const triangle = graphRecord([[0, 1], [1, 2], [2, 0]])
 * const path = graphRecord([[0, 1], [1, 2]])
 * const x = stackGraphs([triangle, path, triangle, path])
 * const fitted = graphClassifier({ hidden: 8, epochs: 30 }).fit({ x, y: [0, 1, 0, 1] })
 * toFlat(fitted.predict(x)) // => [0, 1, 0, 1]
 * ```
 */
export function graphClassifier(hyper: Partial<GraphLevelHyper> = {}): GraphClassifier {
  checkOptions('graphClassifier', hyper, {
    layer: 'any',
    layers: 'number',
    hidden: 'number',
    inputs: ['auto', 'constant', 'degree', 'features', 'random-walk'],
    pooling: 'any',
    epochs: 'number',
    batchSize: 'number',
    optimiser: 'any',
    learningRate: 'number',
  })
  return estimator<GraphClassifierVerbs, GraphClassifierAnswers, GraphClassifierChannels>(
    classification,
    GRAPH_CLASSIFIER_FIT,
    (p, out, step) => {
      const classes = asTensor(p.classes as number[], 'float64')
      return {
        predicted: step('predicted', () => take(classes, argmax(out(), 1), 0) as Tensor),
        proba: step('proba', () => softmax(out(), 1) as Tensor),
      }
    },
    (p, chain) => {
      const predict = (x: TensorLike): Tensor => (chain(x).answers as { readonly predicted: () => Tensor }).predicted()
      return {
        classes: p.classes as number[],
        predict,
        predictProba: (x) => (chain(x).answers as { readonly proba: () => Tensor }).proba(),
        score: (data) =>
          item(
            mean(cast(equal(predict(data.x), asTensor(requireTargets(data, 'graphClassifier'), 'float64')), 'float64')),
          ),
      }
    },
    (ctx, out, goal) => {
      if (ctx.wants('graph/accuracy'))
        ctx.log('graph/accuracy', item(mean(cast(equal(argmax(out(), 1), goal.t), 'float64'))))
      if (ctx.wants('graph/probabilities')) ctx.log('graph/probabilities', softmax(out(), 1) as Tensor)
    },
    hyper,
  )
}

/**
 * A graph network that predicts a number for a whole graph: as {@link graphClassifier}, with the squared error of the
 * standardised target. Which pooling suits depends on the target: a count (edges, triangles) grows with the graph, which
 * a sum can follow and a mean cannot.
 *
 * @param hyper - Changes to {@link GRAPH_LEVEL_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Graph regressor: message passing, pooling over each graph, batched.
 * @example
 * ```ts
 * import { graphRecord, stackGraphs } from 'omai-engine/data'
 * import { graphRegressor } from 'omai-engine/networks'
 * import { arange, stack } from 'omai-engine/tensor'
 * // The number of edges of paths of two to five nodes.
 * const paths = [2, 3, 4, 5].map((n) => graphRecord(stack([arange(n - 1), arange(1, n)], 1)))
 * const x = stackGraphs(paths)
 * const fitted = graphRegressor({ hidden: 8, epochs: 150 }).fit({ x, y: [1, 2, 3, 4] })
 * fitted.score({ x, y: [1, 2, 3, 4] }) > 0.99 // => true
 * ```
 */
export function graphRegressor(hyper: Partial<GraphLevelHyper> = {}): GraphRegressor {
  checkOptions('graphRegressor', hyper, {
    layer: 'any',
    layers: 'number',
    hidden: 'number',
    inputs: ['auto', 'constant', 'degree', 'features', 'random-walk'],
    pooling: 'any',
    epochs: 'number',
    batchSize: 'number',
    optimiser: 'any',
    learningRate: 'number',
  })
  return estimator<GraphRegressorVerbs, GraphRegressorAnswers, GraphRegressorChannels>(
    regression,
    GRAPH_REGRESSOR_FIT,
    (p, out, step) => ({ predicted: step('predicted', () => inUnits(out(), p)) }),
    (_p, chain) => {
      const predict = (x: TensorLike): Tensor => (chain(x).answers as { readonly predicted: () => Tensor }).predicted()
      return {
        predict,
        score: (data) => r2Score(requireTargets(data, 'graphRegressor'), predict(data.x)).estimate.value,
      }
    },
    (ctx, out, goal) => {
      if (ctx.wants('graph/error'))
        ctx.log('graph/error', item(sqrt(mean(square(sub(reshape(out(), [-1]), goal.t))))) * (goal.scale ?? 1))
      if (ctx.wants('graph/predictions')) ctx.log('graph/predictions', inUnits(out(), goal))
    },
    hyper,
  )
}
