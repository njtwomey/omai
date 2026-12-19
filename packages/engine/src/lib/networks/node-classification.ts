/**
 * Node classification by a graph convolutional network (Kipf and Welling 2017) on one graph with a few nodes labelled.
 * Each layer averages every node's vector with its neighbours' before a linear map, so what is learnt at the labelled
 * nodes spreads along the edges. Stacking many layers averages so much that the nodes come out alike
 * (over-smoothing): `gnn/distance` shows the nodes drawing together layer by layer.
 */

import { valueAndGrad } from '../autodiff/index.ts'
import { type Json, OmaiError } from '../base/index.ts'
import { type ClassifierAnswers, type ObservableEstimator, observable } from '../estimator/bases/observable.ts'
import { type LearnData, requireTargets, type Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { UNLABELLED, unlabelledMask } from '../learn/semi-supervised.ts'
import { crossEntropy } from '../losses/index.ts'
import { GCNConv, type Params, relu } from '../nn/index.ts'
import { applyUpdates, type GradientTransformation, optimisers } from '../optim/index.ts'
import { foldIn, type Key } from '../random/index.ts'
import { choice, completeOption, dict, int, real, type SpaceValue } from '../space/index.ts'
import {
  add,
  argmax,
  asTensor,
  div,
  eye,
  full,
  item,
  logicalNot,
  maximum,
  mul,
  nonzero,
  reshape,
  searchsorted,
  sliceAxis,
  softmax,
  sqrt,
  sub,
  sum,
  type Tensor,
  type TensorLike,
  take,
  tanh,
  toFlat,
  unique,
  type Value,
  where,
} from '../tensor/index.ts'
import {
  type ChannelTable,
  onceChannel,
  type RealSteps,
  scalar,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
  valueTypes,
} from '../trace/index.ts'

/** The hyperparameters of {@link gcnClassifier}. */
export interface GcnHyper {
  /** The target value that marks an unlabelled node (default -1); NaN always marks one. Give NaN when -1 is a class. */
  readonly unlabelled?: number
  /** The number of graph convolutions; a node hears from nodes this many edges away (default 2). */
  readonly layers: number
  /** The width of the hidden layers (default 8). */
  readonly hidden: number
  /** The activation between layers (default `relu`). */
  readonly activation: 'relu' | 'tanh'
  /** Gradient steps, each over the whole graph (default 100). */
  readonly steps: number
  /** The `optimisers` option (default Adam). */
  readonly optimiser: SpaceValue
  readonly learningRate: number
}

/** The defaults of {@link gcnClassifier}. */
export const GCN_DEFAULTS: GcnHyper = {
  layers: 2,
  hidden: 8,
  activation: 'relu',
  steps: 100,
  optimiser: { kind: 'adam' },
  learningRate: 0.02,
}

/** What a training of a graph network can report. */
export interface GcnFitChannels {
  /** The cross-entropy at the labelled nodes. */
  readonly 'gnn/loss': RealSteps
  /** The class probabilities of every node `[nodes, classes]`. */
  readonly 'gnn/probabilities': TensorSteps<'float64'>
  /** What goes into the last layer: each node's hidden vector `[nodes, units]`. */
  readonly 'gnn/embedding': TensorSteps<'float64'>
  /** The mean cosine distance between two nodes' vectors after each layer `[layers]`: small when all look alike. */
  readonly 'gnn/distance': TensorSteps<'float64'>
}

/** The fit channels of {@link gcnClassifier}. */
export const GCN_FIT: ChannelTable<GcnFitChannels> = {
  'gnn/loss': stepChannels.real('cross-entropy at the labelled nodes', 'lower'),
  'gnn/probabilities': stepChannels.float64('the class probabilities of every node', 'nodes', 'classes'),
  'gnn/embedding': stepChannels.float64('what goes into the last layer', 'nodes', 'units'),
  'gnn/distance': stepChannels.float64('mean cosine distance between nodes after each layer', 'layers'),
}

/** What lies behind a query of a graph network. */
export interface GcnPredictChannels {
  /** The output of the last layer `[nodes, classes]`. */
  readonly 'query/logits': Tensor<'float64'>
}

/** The predict channels of {@link gcnClassifier}. */
export const GCN_PREDICT: ChannelTable<GcnPredictChannels> = {
  'query/logits': onceChannel('the output of the last layer', valueTypes.float64(['nodes', 'classes'])),
}

/** A fitted graph network as data. */
export type GcnParams = {
  readonly weights: Json
  /** The width going into each layer and coming out of the last. */
  readonly widths: number[]
  /** The nodes of the fitted graph. */
  readonly nodes: number
  /** The number of node features, 0 for none (each node is then its own feature). */
  readonly features: number
  readonly activation: 'relu' | 'tanh'
  readonly classes: number[]
  /** The class of every node of the fitted graph, the labelled ones as given. */
  readonly transduction: number[]
}

/** What a fitted graph network does. */
export interface GcnVerbs extends Verbs {
  readonly classes: readonly number[]
  /** The class of every node of the fitted graph, the labelled ones as given. */
  readonly transduction: readonly number[]
  /** The class of every node of a graph on the same nodes, `x` as `fit` takes it. */
  readonly predict: (graph: TensorLike) => Tensor
  /** The class probabilities of every node `[n, classes]`. */
  readonly predictProba: (graph: TensorLike) => Tensor
  /** The share of the labelled nodes (targets not -1) that are predicted as given. */
  readonly score: (data: LearnData) => number
}

/** The state of a training: the weights and the optimiser's memory. */
export interface GcnState {
  readonly params: Params
  readonly memory: unknown
}

/** {@link gcnClassifier} with typed observables. */
export type GcnClassifier = ObservableEstimator<
  GcnHyper,
  GcnState,
  GcnParams,
  GcnVerbs,
  string,
  ClassifierAnswers,
  GcnFitChannels,
  GcnPredictChannels
>

const activations = { relu, tanh }

/**
 * The edges of the adjacency matrix at the left of `x` and their weights, and the node features after it (the identity,
 * every node its own feature, when there are none).
 */
function edgesOf(x: TensorLike, shape?: { readonly nodes: number; readonly features: number }) {
  const t = asTensor(x, 'float64') as Tensor
  const size = t.shape[0] ?? 0
  const width = t.shape[1] ?? 0
  const wrong = t.shape.length !== 2 || width < size
  if (wrong || (shape !== undefined && (size !== shape.nodes || width !== shape.nodes + shape.features))) {
    const [n, f] = [shape?.nodes ?? 'n', shape?.features ?? 'f']
    throw new OmaiError('shape', `gcnClassifier: x must be an adjacency matrix [${n}, ${n}] and ${f} feature columns`)
  }
  const a = sliceAxis(t, 1, 0, size) as Tensor
  const [from, to] = nonzero(a) as [Tensor, Tensor]
  const at = asTensor(add(mul(from, size), to), 'int32') as Tensor
  return {
    n: size,
    features: width - size,
    x: (width > size ? sliceAxis(t, 1, size, width) : eye(size)) as Tensor,
    edgeIndex: asTensor([Array.from(toFlat(from)), Array.from(toFlat(to))], 'int32') as Tensor,
    edgeWeight: take(reshape(a, [-1]), at, 0) as Tensor,
  }
}

/** The layers of a network of some widths. */
const layersOf = (widths: readonly number[], key?: Key): GCNConv[] =>
  widths.slice(1).map((out, i) => new GCNConv(widths[i] as number, out, key ? { key: foldIn(key, i) } : {}))

const weightsOf = (layers: readonly GCNConv[]): Params =>
  Object.fromEntries(layers.map((l, i) => [String(i), l.params])) as Params

/** What comes out of each layer in turn. */
function through(
  layers: readonly GCNConv[],
  params: Params,
  edges: ReturnType<typeof edgesOf>,
  activation: 'relu' | 'tanh',
): Value[] {
  const act = activations[activation]
  const out: Value[] = []
  let h: Value = edges.x
  for (const [i, layer] of layers.entries()) {
    const z = layer.apply(params[String(i)] as Params, {
      x: h,
      edgeIndex: edges.edgeIndex,
      edgeWeight: edges.edgeWeight,
    })
    h = i === layers.length - 1 ? z : (act(z) as Value)
    out.push(h)
  }
  return out
}

/**
 * The mean cosine distance over pairs of different rows, a row of zeros (a layer whose units are all off) counting as
 * alike to another: half the mean squared distance between the rows scaled to unit length.
 */
function spreadOf(h: Value): number {
  const n = h.shape[0] ?? 0
  const unit = div(h, maximum(sqrt(sum(mul(h, h), 1, true)), 1e-12))
  const total = sum(unit, 0)
  const all = item(sub(mul(sum(mul(unit, unit)), n), sum(mul(total, total))) as Tensor)
  return all / Math.max(1, n * (n - 1))
}

/** The labelled nodes of targets and the classes among them. */
function read(data: LearnData, marker: number) {
  const who = 'gcnClassifier'
  const graph = asTensor(data.x, 'float64') as Tensor
  const y = asTensor(requireTargets(data, who)) as Tensor
  const [known] = nonzero(logicalNot(unlabelledMask(y, marker))) as [Tensor]
  const given = take(y, known, 0) as Tensor
  // With the default marker a class is 0 or more: another negative value is more likely a slip than a class.
  const slip = (v: number): boolean => !Number.isFinite(v) || (marker === UNLABELLED && v < 0)
  if (toFlat(given).some(slip))
    throw new OmaiError(
      'value',
      `${who}: a target is a class (0 or more unless unlabelled is given) or ${marker} for a node without one`,
    )
  const classes = unique(given).values as Tensor
  if ((classes.shape[0] ?? 0) < 2) throw new OmaiError('value', `${who}: needs labelled nodes of at least two classes`)
  if ((y.shape[0] ?? 0) !== (graph.shape[0] ?? 0))
    throw new OmaiError('shape', `${who}: one target a node, ${marker} for the unlabelled`)
  return { graph, y, known, classes, targets: searchsorted(classes, given) }
}

const widthsOf = (n: number, k: number, h: GcnHyper): number[] => [
  n,
  ...toFlat(full([Math.max(h.layers - 1, 0)], h.hidden)),
  k,
]

/**
 * A graph convolutional network that classifies the nodes of a graph from a few labelled ones. `fit` takes the graph as
 * an adjacency matrix in `x`, with the nodes' features after it if they have any (`[n, n + f]`; without them each node
 * is its own feature), and a target per node in `y`, `-1` where unknown. It returns the class of every node
 * (`transduction`), and `predict` of a graph on the same nodes. Compare `labelPropagation` with a precomputed graph on
 * the same adjacency, which needs no training and reads no features.
 *
 * @param hyper - Changes to {@link GCN_DEFAULTS}.
 * @returns The estimator.
 * @index estimator Graph convolutional network node classifier (semi-supervised GCN).
 * @example
 * ```ts
 * import { gcnClassifier } from 'omai-engine/networks'
 * // Two triangles joined by one edge, one node of each labelled.
 * const x = [[0, 1, 1, 0, 0, 0], [1, 0, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0],
 *            [0, 0, 1, 0, 1, 1], [0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 1, 0]]
 * const fitted = gcnClassifier({ steps: 30 }).fit({ x, y: [0, -1, -1, -1, -1, 1] })
 * fitted.transduction // => [0, 0, 0, 1, 1, 1]
 * ```
 */
export function gcnClassifier(hyper: Partial<GcnHyper> = {}): GcnClassifier {
  checkOptions('gcnClassifier', hyper, {
    unlabelled: 'number',
    layers: 'number',
    hidden: 'number',
    activation: ['relu', 'tanh'],
    steps: 'number',
    optimiser: 'any',
    learningRate: 'number',
  })
  const complete = (h: Partial<GcnHyper>): GcnHyper => ({
    ...GCN_DEFAULTS,
    ...h,
    optimiser: completeOption(optimisers, h.optimiser ?? GCN_DEFAULTS.optimiser),
  })
  return observable<
    GcnHyper,
    GcnState,
    GcnParams,
    GcnVerbs,
    string,
    ClassifierAnswers,
    GcnFitChannels,
    GcnPredictChannels
  >(
    {
      name: 'gcnClassifier',
      // Not 'classifier': its rows are the nodes of one graph, so there is no plane of features to draw a surface on.
      kind: 'other',
      defaults: GCN_DEFAULTS,
      channels: { fit: GCN_FIT, predict: GCN_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) =>
        dict({
          layers: int(1, 64, { default: h.layers, label: 'layers' }),
          hidden: int(1, 256, { default: h.hidden, label: 'hidden width' }),
          activation: choice(['relu', 'tanh'], { default: h.activation, label: 'activation' }),
          steps: int(1, 10_000, { default: h.steps, label: 'steps' }),
          optimiser: optimisers.space,
          learningRate: real(1e-5, 1, { log: true, default: h.learningRate, label: 'learning rate' }),
        }),
      algorithm: (data, h, key) => {
        const { graph, known, classes, targets } = read(data, h.unlabelled ?? UNLABELLED)
        const edges = edgesOf(graph)
        const layers = layersOf(widthsOf(edges.x.shape[1] ?? 0, classes.shape[0] ?? 0, h), key)
        const tx: GradientTransformation = optimisers.make(h.optimiser)(h.learningRate)
        const lossOf = (params: Params): Value => {
          const logits = through(layers, params, edges, h.activation).at(-1) as Value
          return crossEntropy(take(logits, known, 0), targets)
        }
        return {
          name: 'graph-convolutional-network',
          config: { layers: h.layers, hidden: h.hidden, nodes: edges.n },
          init: () => {
            const params = weightsOf(layers)
            return { params, memory: tx.init(params) }
          },
          step: (s, ctx) => {
            const g = valueAndGrad(lossOf)(s.params).grad
            const u = tx.update(g, s.memory, s.params)
            const params = applyUpdates(s.params, u.updates) as Params
            const wanted = ['gnn/loss', 'gnn/probabilities', 'gnn/embedding', 'gnn/distance'].some((p) => ctx.wants(p))
            if (wanted) {
              const each = through(layers, params, edges, h.activation)
              const logits = each.at(-1) as Value
              if (ctx.wants('gnn/loss'))
                ctx.log('gnn/loss', item(crossEntropy(take(logits, known, 0), targets) as Tensor))
              if (ctx.wants('gnn/probabilities')) ctx.log('gnn/probabilities', softmax(logits, 1) as Tensor)
              if (ctx.wants('gnn/embedding')) ctx.log('gnn/embedding', (each.at(-2) ?? edges.x) as Tensor)
              if (ctx.wants('gnn/distance')) ctx.log('gnn/distance', asTensor(each.map(spreadOf), 'float64') as Tensor)
            }
            return { params, memory: u.state }
          },
          // With these a session keeps checkpoints: it seeks back to any step and resumes or forks from there.
        }
      },
      maxSteps: (h) => h.steps,
      contract: () => ({
        'gnn/loss': scalar({
          description: 'cross-entropy at the labelled nodes',
          quantity: 'objective',
          direction: 'lower',
        }),
      }),
      params: (s, data, h) => {
        const { graph, y, classes } = read(data, h.unlabelled ?? UNLABELLED)
        const edges = edgesOf(graph)
        const widths = widthsOf(edges.x.shape[1] ?? 0, classes.shape[0] ?? 0, h)
        const logits = through(layersOf(widths), s.params, edges, h.activation).at(-1) as Value
        const found = take(classes, argmax(logits, 1), 0)
        return {
          weights: stateToJson(s.params),
          widths,
          nodes: edges.n,
          features: edges.features,
          activation: h.activation,
          classes: Array.from(toFlat(classes)),
          transduction: Array.from(toFlat(where(unlabelledMask(y, h.unlabelled ?? UNLABELLED), found, y) as Tensor)),
        }
      },
      chain: (p) => {
        const layers = layersOf(p.widths)
        const weights = stateFromJson(p.weights) as Params
        const classes = asTensor(p.classes, 'float64')
        return (x, step) => {
          const logits = step(
            'query/logits',
            () => through(layers, weights, edgesOf(x, p), p.activation).at(-1) as Tensor<'float64'>,
          )
          return {
            answers: {
              predicted: step('predicted', () => take(classes, argmax(logits(), 1), 0) as Tensor),
              proba: step('proba', () => softmax(logits(), 1) as Tensor),
            },
            channels: { 'query/logits': logits },
          }
        }
      },
      verbs: (p, _h, chain) => {
        const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
        return {
          classes: p.classes,
          transduction: p.transduction,
          nFeaturesIn: p.nodes + p.features,
          predict,
          predictProba: (x: TensorLike): Tensor => chain(x).answers.proba(),
          score: (data: LearnData): number => {
            const y = Array.from(toFlat(asTensor(requireTargets(data, 'gcnClassifier'))))
            const found = Array.from(toFlat(predict(data.x)))
            const known = y.filter((v) => v >= 0).length
            return y.filter((v, i) => v >= 0 && v === found[i]).length / Math.max(1, known)
          },
        }
      },
      records: () => [],
    },
    complete(hyper),
  )
}
