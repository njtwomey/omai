/**
 * The graph CRF as an estimator, a thin wrapper like `crf` in `crf-estimator.ts` but over graphs: the inputs are
 * `GraphInput`s (trees, grids, skip chains or any graph, built with `treeInput`, `gridInput`, `skipChainInput`), the
 * model is made from the labels and node attributes seen in the training graphs by a structure builder of
 * `graph-structures.ts` (`treeCrf`, `gridCrf`, `skipChainCrf`, `graphCrf`), the fit is `trainStructured` over the graph
 * oracle with any solver of the structured slot, and the fitted value predicts labellings and node marginals (exact on
 * forests and low-treewidth graphs, loopy belief propagation otherwise, as the oracle's options say), scores flat node
 * accuracy and names its weights. Like `crf` it has the shape of the estimator protocol over its own data type
 * (`graphCrfData`), because graphs are not tensors, with the typed channels of its queries: nothing is recorded unless
 * switched on.
 */

import { type Json, OmaiError } from '../../base/index.ts'
import { resolveKey } from '../../context/index.ts'
import {
  type Chain,
  type ChannelListing,
  type DirectValue,
  extendSession,
  type FitOptions,
  type IterativeSessionOptions,
  type LearnData,
  NO_CHANNELS,
  type NoChannels,
  type ObservableDirectEstimator,
  type OneCallSession,
  type OneCallState,
  observableEstimator,
  type Query,
  type SerialisedFitted,
  type Verbs,
  type WrittenChoices,
} from '../../estimator/index.ts'
import { checkOptions } from '../../estimator/options.ts'
import type { SpaceValue } from '../../space/index.ts'
import { asTensor, fromStorage, type Tensor, type TensorLike } from '../../tensor/index.ts'
import {
  type ChannelChoices,
  type Chosen,
  type Config,
  type Method,
  type Run,
  type StandardChannels,
  steps,
  traceTarget,
} from '../../trace/index.ts'
import { type CrfAnswers, GRAPH_CRF_PREDICT, type GraphCrfPredictChannels } from './channels.ts'
import { type GraphCrf, type GraphInput, graphCrf, graphParameterNames } from './graph-crf.ts'
import { type GraphOracleOptions, graphOracle } from './graph-oracle.ts'
import { trainStructured } from './solvers.ts'

/** What the graph CRF estimator fits: graphs and the labels of their nodes, with `x` the graph numbers as in `crfData`. */
export interface GraphCrfData extends LearnData {
  readonly graphs: readonly GraphInput[]
  /** The label of each node of each graph (omitted for data to predict on). */
  readonly labels?: readonly (readonly string[])[]
}

/**
 * Data for the graph CRF estimator.
 *
 * @param graphs - The input graphs.
 * @param labels - The node labels of each graph, one per node.
 * @returns The data.
 * @throws OmaiError with code `shape` for a different number of graphs and label lists.
 * @concept conditional-random-fields
 * @example
 * ```ts
 * import { graphCrfData, treeInput } from 'omai-engine/pgm'
 * graphCrfData([treeInput([{ f: 1 }, { f: 1 }], { parents: [-1, 0] })], [['a', 'b']]).labels // => [['a', 'b']]
 * ```
 */
export function graphCrfData(graphs: readonly GraphInput[], labels?: readonly (readonly string[])[]): GraphCrfData {
  if (labels !== undefined && labels.length !== graphs.length)
    throw new OmaiError('shape', `graphCrfData: ${graphs.length} graphs and ${labels.length} label lists`)
  return { x: asTensor(graphs.map((_, i) => i)), graphs, ...(labels === undefined ? {} : { labels }) }
}

/** The hyperparameters of {@link graphCrfEstimator}. */
export interface GraphCrfHyper {
  /**
   * The model's structure from the labels and node attributes of the training graphs: `(l, a) => gridCrf(l, a)`,
   * `treeCrf`, `skipChainCrf`, `graphCrf` with its options (default: `graphCrf` with the edge types and edge attributes
   * the graphs use).
   */
  readonly structure?: (labels: readonly string[], attributes: readonly string[]) => GraphCrf
  /** The inference and MAP options of the oracle. */
  readonly oracle?: GraphOracleOptions
  /** A value of `structuredSolvers.space` (default L-BFGS, or OWL-QN when `c1` > 0). */
  readonly solver?: SpaceValue
  readonly c1: number
  readonly c2: number
  /** Stop when the largest gradient entry falls below this (default 1e-6). */
  readonly tol: number
  /** The step budget (default 200). */
  readonly maxIterations: number
  /** Fix the labels and their order (default: those of the training data in order of first appearance). */
  readonly labels?: readonly string[]
}

const defaults: GraphCrfHyper = { c1: 0, c2: 1, tol: 1e-6, maxIterations: 200 }

/** The fitted parameters of the graph CRF estimator, as plain JSON: the model's structure, its weights and the training summary. */
export type GraphCrfParams = {
  readonly labels: string[]
  readonly nodeAttributes: string[]
  readonly bias: boolean
  readonly edgeTypes: string[]
  readonly symmetric: string[]
  readonly edgeAttributes: string[]
  readonly symmetricAttributes: boolean
  readonly cliqueTypes: Record<string, number>
  readonly weights: number[]
  readonly objective: number
  readonly error: number
  readonly converged: boolean
}

/** The verbs and facts of a fitted graph CRF estimator: `FC` and `C` are the fit and predict channels switched on. */
export interface GraphCrfFitted<FC = NoChannels, C = NoChannels> {
  /** The fit channels switched on. The solver records nothing of its own here, so there is only `timing`. */
  readonly observed: Chosen<NoChannels & StandardChannels, FC>
  /** Every answer about the graphs in one object, with what was observed on the way. */
  query(graphs: readonly GraphInput[]): Query<CrfAnswers, GraphCrfPredictChannels & StandardChannels, C>
  /** The same fitted model with other predict channels. */
  withObservables<const U extends ChannelChoices<GraphCrfPredictChannels & StandardChannels> = NoChannels>(choices: {
    readonly predict?: WrittenChoices<U, GraphCrfPredictChannels & StandardChannels>
  }): GraphCrfFitted<FC, U>
  readonly estimator: string
  readonly kind: 'other'
  readonly params: GraphCrfParams
  /** The tape of the fit. */
  readonly run: Run
  /** The class labels, in the order of the weights. */
  readonly classes: readonly string[]
  /** The fitted model, for `graphOracle`, `graphDecode` and the rest of `graph-oracle.ts`. */
  readonly model: GraphCrf
  /** The most probable labelling of each graph. */
  predict(graphs: readonly GraphInput[]): string[][]
  predictSingle(graph: GraphInput): string[]
  /** For each node of each graph, the probability of each label. */
  predictMarginals(graphs: readonly GraphInput[]): Record<string, number>[][]
  predictMarginalsSingle(graph: GraphInput): Record<string, number>[]
  /** The flat accuracy over all nodes of all graphs. */
  score(graphs: readonly GraphInput[], labels: readonly (readonly string[])[]): number
  /** The weights by name (`node:<attribute>|<label>`, `pair:<type>|<from>|<to>`, ...), the ones that are not exactly zero. */
  weights(): Record<string, number>
  serialise(): SerialisedFitted
}

/** The graph CRF estimator: the estimator protocol's shape over {@link GraphCrfData}. */
export interface GraphCrfEstimator<FC = NoChannels, C = NoChannels> {
  readonly name: string
  readonly kind: 'other'
  readonly hyper: GraphCrfHyper
  /** What this model can report, by phase and name. */
  readonly channels: ChannelListing<NoChannels & StandardChannels, GraphCrfPredictChannels & StandardChannels>
  /** The same estimator with these channels switched on and every other off: a new model. */
  withObservables<
    const U extends ChannelChoices<NoChannels & StandardChannels> = NoChannels,
    const W extends ChannelChoices<GraphCrfPredictChannels & StandardChannels> = NoChannels,
  >(choices: {
    readonly fit?: WrittenChoices<U, NoChannels & StandardChannels>
    readonly predict?: WrittenChoices<W, GraphCrfPredictChannels & StandardChannels>
  }): GraphCrfEstimator<U, W>
  fit(data: GraphCrfData, options?: FitOptions): GraphCrfFitted<FC, C>
  fitGraphs(
    graphs: readonly GraphInput[],
    labels: readonly (readonly string[])[],
    options?: FitOptions,
  ): GraphCrfFitted<FC, C>
  revive(params: Json): GraphCrfFitted<FC, C>
  with(changes: Partial<GraphCrfHyper>): GraphCrfEstimator<FC, C>
  /** The fit as a method of one step on the graphs. */
  method(data: GraphCrfData): Method<OneCallState, Config, string>
  /** A session of the fit: one step, after which `fittedAt(1)` is the fitted model (the solver's run is under it). */
  session(data: GraphCrfData, options?: IterativeSessionOptions): OneCallSession<GraphCrfFitted<FC, C>>
}

const cliqueTypesOf = (model: GraphCrf): Record<string, number> =>
  Object.fromEntries(model.cliqueTypes.map((c) => [c.name, c.arity]))

const modelOf = (p: GraphCrfParams): GraphCrf =>
  graphCrf(p.labels, p.nodeAttributes, {
    edgeTypes: p.edgeTypes,
    symmetric: p.symmetric,
    edgeAttributes: p.edgeAttributes,
    symmetricAttributes: p.symmetricAttributes,
    cliqueTypes: p.cliqueTypes,
    bias: p.bias,
    weights: p.weights,
  })

/**
 * The query chain over graphs. Graphs are not tensors: the observable base passes what a query is given through to the
 * chain as it is, so `x` is the graphs.
 */
function graphQueryChain(
  params: GraphCrfParams,
  oracleOptions: GraphOracleOptions | undefined,
): Chain<CrfAnswers, GraphCrfPredictChannels> {
  const model = modelOf(params)
  const oracle = graphOracle(model, oracleOptions)
  const decode = (g: GraphInput): string[] =>
    g.nodes.length === 0
      ? []
      : oracle.decode(model.weights, g).y.map((k) => (typeof k === 'number' ? (model.labels[k] ?? '') : k))
  return (x, step) => {
    const graphs = x as unknown as readonly GraphInput[]
    const inferred = step('inference', () =>
      graphs.map((g) => (g.nodes.length === 0 ? undefined : oracle.marginals(model.weights, g))),
    )
    return {
      answers: {
        predicted: step('predicted', () => graphs.map(decode)),
        marginals: step('marginals', () =>
          inferred().map((m) =>
            m === undefined
              ? []
              : m.nodes.map((row) => Object.fromEntries(model.labels.map((l, k) => [l, row[k] ?? 0]))),
          ),
        ),
      },
      channels: {
        'query/offsets': step('query/offsets', () => {
          const starts = new Int32Array(graphs.length + 1)
          for (const [i, g] of graphs.entries()) starts[i + 1] = (starts[i] ?? 0) + g.nodes.length
          return fromStorage(starts, [starts.length], 'int32') as Tensor<'int32'>
        }),
        'query/marginals': step('query/marginals', () => {
          const K = model.labels.length
          const values = Float64Array.from(
            inferred().flatMap((m) => (m === undefined ? [] : m.nodes.flatMap((row) => [...row]))),
          )
          return fromStorage(values, [values.length / Math.max(1, K), K], 'float64') as Tensor<'float64'>
        }),
        'query/logPartition': step('query/logPartition', () => {
          const values = Float64Array.from(inferred(), (m) => m?.logPartition ?? 0)
          return fromStorage(values, [values.length], 'float64') as Tensor<'float64'>
        }),
        'query/exact': step('query/exact', () => {
          const values = Uint8Array.from(inferred(), (m) => ((m?.exact ?? true) ? 1 : 0))
          return fromStorage(values, [values.length], 'bool') as Tensor<'bool'>
        }),
      },
    }
  }
}

/** The verbs and facts read from the parameters: everything a fitted value has but its channels. */
function fittedOf(
  params: GraphCrfParams,
  oracleOptions: GraphOracleOptions | undefined,
): Omit<GraphCrfFitted, 'observed' | 'query' | 'withObservables' | 'run'> {
  const model = modelOf(params)
  const names = graphParameterNames(model)
  const chain = graphQueryChain(params, oracleOptions)
  const answers = (graphs: readonly GraphInput[]) => chain(graphs as unknown as TensorLike, steps()).answers
  const decode = (g: GraphInput): string[] => answers([g]).predicted()[0] ?? []
  const marginals = (g: GraphInput): Record<string, number>[] => answers([g]).marginals()[0] ?? []
  return {
    estimator: 'pgm/graph-crf',
    kind: 'other',
    params,
    classes: params.labels,
    model,
    predict: (graphs) => answers(graphs).predicted(),
    predictSingle: decode,
    predictMarginals: (graphs) => answers(graphs).marginals(),
    predictMarginalsSingle: marginals,
    score: (graphs, labels) => {
      if (graphs.length !== labels.length)
        throw new OmaiError('shape', `graph crf score: ${graphs.length} graphs and ${labels.length} label lists`)
      let right = 0
      let total = 0
      for (const [i, g] of graphs.entries()) {
        const predicted = decode(g)
        const gold = labels[i] ?? []
        if (predicted.length !== gold.length)
          throw new OmaiError(
            'shape',
            `graph crf score: graph ${i} has ${predicted.length} nodes and ${gold.length} labels`,
          )
        for (const [t, label] of gold.entries()) if (predicted[t] === label) right++
        total += gold.length
      }
      return total === 0 ? Number.NaN : right / total
    },
    weights: () =>
      Object.fromEntries(names.flatMap((n, i) => ((model.weights[i] ?? 0) === 0 ? [] : [[n, model.weights[i] ?? 0]]))),
    serialise: () => ({ estimator: 'pgm/graph-crf', params: params as unknown as Json }),
  }
}

/** The graph CRF the training graphs call for: the labels, the node attributes and the kinds of edge they use. */
function defaultStructure(graphs: readonly GraphInput[]): NonNullable<GraphCrfHyper['structure']> {
  const types = new Set<string>()
  const edgeAttributes = new Set<string>()
  for (const g of graphs)
    for (const e of g.edges) {
      types.add(e.type ?? 'edge')
      for (const a of Object.keys(e.attributes ?? {})) edgeAttributes.add(a)
    }
  return (labels, attributes) =>
    graphCrf(labels, attributes, {
      ...(types.size === 0 ? {} : { edgeTypes: [...types] }),
      edgeAttributes: [...edgeAttributes],
    })
}

function fit(h: GraphCrfHyper, data: LearnData, options: FitOptions): GraphCrfParams {
  const { graphs, labels } = data as Partial<GraphCrfData>
  if (graphs === undefined) throw new OmaiError('value', 'graphCrf: needs graphs (use graphCrfData)')
  if (labels === undefined) throw new OmaiError('value', 'graphCrf: fit needs the label lists')
  const kept: { x: GraphInput; y: readonly string[] }[] = []
  for (const [i, g] of graphs.entries()) {
    const y = labels[i] ?? []
    if (y.length !== g.nodes.length)
      throw new OmaiError('shape', `graphCrf: graph ${i} has ${g.nodes.length} nodes and ${y.length} labels`)
    if (g.nodes.length > 0) kept.push({ x: g, y })
  }
  if (kept.length === 0) throw new OmaiError('value', 'graphCrf: no non-empty training graphs')
  const names = h.labels === undefined ? [...new Set(kept.flatMap((e) => e.y))] : [...h.labels]
  const attributes = [...new Set(kept.flatMap((e) => e.x.nodes.flatMap((n) => Object.keys(n))))]
  const model = (h.structure ?? defaultStructure(kept.map((e) => e.x)))(names, attributes)
  const trained = trainStructured(
    {
      oracle: graphOracle(model, h.oracle),
      data: kept,
      penalty: { c2: h.c2, ...(h.c1 > 0 ? { c1: h.c1 } : {}) },
      start: model.weights,
    },
    {
      ...(h.solver === undefined ? {} : { solver: h.solver }),
      tol: h.tol,
      key: resolveKey(options, 'pgm/graph-crf'),
      ...traceTarget(options),
    },
    h.maxIterations,
  )
  const params: GraphCrfParams = {
    labels: [...model.labels],
    nodeAttributes: [...model.nodeAttributes],
    bias: model.bias,
    edgeTypes: [...model.edgeTypes],
    symmetric: [...model.symmetric],
    edgeAttributes: [...model.edgeAttributes],
    symmetricAttributes: model.symmetricAttributes,
    cliqueTypes: cliqueTypesOf(model),
    weights: Array.from(trained.weights),
    objective: trained.objective,
    error: trained.error,
    converged: trained.converged,
  }
  return params
}

/**
 * The graph CRF as an estimator: `fit` takes {@link graphCrfData} (input graphs and the labels of their nodes), builds
 * the model with `structure` (a builder of `graph-structures.ts`; by default `graphCrf` with the edge types and edge
 * attributes of the training graphs) over the labels and node attributes seen, and trains it with `trainStructured`
 * and any solver of the structured slot (`solver`, `c1`, `c2`). The fitted value predicts labellings and node
 * marginals, scores flat node accuracy, names its weights and serialises as plain JSON.
 *
 * @param hyper - Hyperparameters, as {@link GraphCrfHyper}.
 * @returns The estimator.
 * @concept conditional-random-fields
 * @index estimator Graph CRF estimator: trees, grids and any graph, trained through the structured solver slot.
 * @example
 * ```ts
 * import { graphCrfData, graphCrfEstimator, treeCrf, treeInput } from 'omai-engine/pgm'
 * const tree = (a: number, b: number) => treeInput([{ f: a }, { f: b }], { parents: [-1, 0] })
 * const graphs = [tree(1, 0), tree(1, 1), tree(0, 0), tree(0, 1)]
 * const labels = [['a', 'b'], ['a', 'a'], ['b', 'b'], ['b', 'a']]
 * const fitted = graphCrfEstimator({ structure: treeCrf, c2: 0.1 }).fit(graphCrfData(graphs, labels))
 * fitted.predict([tree(1, 0)]) // => [['a', 'b']]
 * ```
 */
export function graphCrfEstimator(hyper: Partial<GraphCrfHyper> = {}): GraphCrfEstimator {
  checkOptions('pgm/graph-crf', hyper, {
    structure: 'any',
    oracle: 'any',
    solver: 'any',
    c1: 'number',
    c2: 'number',
    tol: 'number',
    maxIterations: 'number',
    labels: 'any',
  })
  const h: GraphCrfHyper = { ...defaults, ...hyper }
  return estimatorOf(baseOf(h), h)
}

/** The observable base under a graph CRF estimator. */
type GraphCrfBase<FC = NoChannels, C = NoChannels> = ObservableDirectEstimator<
  GraphCrfHyper,
  DirectValue<GraphCrfParams, Verbs>,
  CrfAnswers,
  NoChannels,
  GraphCrfPredictChannels,
  FC,
  C
>

function baseOf(h: GraphCrfHyper): GraphCrfBase {
  return observableEstimator<GraphCrfHyper, GraphCrfParams, Verbs, CrfAnswers, NoChannels, GraphCrfPredictChannels>(
    {
      name: 'pgm/graph-crf',
      kind: 'other',
      defaults: h,
      channels: { fit: NO_CHANNELS, predict: GRAPH_CRF_PREDICT },
      fit: (data, given, options) => fit(given, data, options),
      chain: (params, given) => graphQueryChain(params, given.oracle),
      verbs: () => ({}),
    },
    h,
  )
}

/** What the base's fitted value gives the graph CRF's: its parameters, channels and queries. */
interface ObservedGraphCrf<C> {
  readonly params: GraphCrfParams
  readonly run?: Run
  readonly observed: unknown
  query(x: TensorLike): Query<CrfAnswers, GraphCrfPredictChannels & StandardChannels, C>
  withObservables(choices: unknown): unknown
}

/** The graph CRF estimator over a base with its channels chosen. */
function estimatorOf<FC, C>(base: GraphCrfBase<FC, C>, h: GraphCrfHyper): GraphCrfEstimator<FC, C> {
  const wrap = <D>(fitted: ObservedGraphCrf<D>): GraphCrfFitted<FC, D> => ({
    ...fittedOf(fitted.params, h.oracle),
    run: fitted.run ?? { schema: 'omai.run/1', events: [] },
    observed: fitted.observed as GraphCrfFitted<FC, D>['observed'],
    query: (graphs) => fitted.query(graphs as unknown as TensorLike),
    withObservables: (next) => wrap(fitted.withObservables(next) as never),
  })
  const reached = (fitted: unknown): GraphCrfFitted<FC, C> => wrap(fitted as ObservedGraphCrf<C>)
  const estimator: GraphCrfEstimator<FC, C> = {
    name: 'pgm/graph-crf',
    kind: 'other',
    hyper: h,
    channels: base.channels,
    withObservables: (choices) => estimatorOf(base.withObservables(choices as never) as never, h),
    fit: (data, options = {}) => reached(base.fit(data, options as never)),
    fitGraphs: (graphs, labels, options = {}) => estimator.fit(graphCrfData(graphs, labels), options),
    revive: (params) => reached(base.revive(params)),
    with: (changes) => estimatorOf(base.with(changes), { ...h, ...changes }),
    method: (data) => base.method(data as unknown as LearnData) as unknown as Method<OneCallState, Config, string>,
    session: (data, options) =>
      extendSession(base.session(data as unknown as LearnData, options as never), (s) => ({
        fittedAt: (t: number) => reached((s as unknown as OneCallSession<unknown>).fittedAt(t)),
      })) as unknown as OneCallSession<GraphCrfFitted<FC, C>>,
  }
  return estimator
}
