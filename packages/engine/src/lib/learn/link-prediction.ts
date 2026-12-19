/**
 * Link prediction by neighbourhood scores as an estimator: the graph given to `fit` is the model, a query is pairs of
 * node indices and the answer is a score that ranks them, not a probability. It learns nothing, which makes it the
 * baseline to hold a graph autoencoder or a node embedding against, on the same split.
 */

import { OmaiError } from '../base/index.ts'
import { type ObservableDirectEstimator, observableEstimator } from '../estimator/bases/observable-direct.ts'
import { type Fitted, type LearnData, requireTargets, type Verbs } from '../estimator/estimator.ts'
import { checkOptions } from '../estimator/options.ts'
import { fromAdjacency, graph, type LinkScore, linkPredictionScores, linkScoreTerms } from '../graph/index.ts'
import { rocAucScore } from '../metrics/index.ts'
import { choice, dict } from '../space/index.ts'
import { asTensor, ones, segmentSum, type Tensor, type TensorLike, take, toArray, toFlat } from '../tensor/index.ts'
import { type ChannelTable, onceChannel, valueTypes } from '../trace/index.ts'

/** The hyperparameters of {@link neighbourhoodLinkPredictor}. */
export interface NeighbourhoodLinkHyper {
  /** The score of a pair (default `adamic-adar`), one of {@link linkPredictionScores}. */
  readonly kind: LinkScore
}

/** The defaults of {@link neighbourhoodLinkPredictor}. */
export const NEIGHBOURHOOD_LINK_DEFAULTS: NeighbourhoodLinkHyper = { kind: 'adamic-adar' }

/** The graph the scores are read from, as data. */
export type NeighbourhoodLinkParams = {
  readonly nodes: number
  readonly edges: [number, number][]
  readonly kind: LinkScore
}

/** What a fit reports. */
export interface NeighbourhoodLinkFitChannels {
  /** The number of neighbours of every node `[nodes]`. */
  readonly 'links/degrees': Tensor<'float64'>
}

/** The fit channels of {@link neighbourhoodLinkPredictor}. */
export const NEIGHBOURHOOD_LINK_FIT: ChannelTable<NeighbourhoodLinkFitChannels> = {
  'links/degrees': onceChannel('the number of neighbours of every node', valueTypes.float64(['nodes'])),
}

/** What lies behind a query. */
export interface NeighbourhoodLinkPredictChannels {
  /** What each node adds to each pair's score `[pairs, nodes]`; zero for preferential attachment. */
  readonly 'query/contributions': Tensor<'float64'>
  /** The degrees of the two nodes of each pair `[pairs, 2]`. */
  readonly 'query/degrees': Tensor<'float64'>
}

/** The predict channels of {@link neighbourhoodLinkPredictor}. */
export const NEIGHBOURHOOD_LINK_PREDICT: ChannelTable<NeighbourhoodLinkPredictChannels> = {
  'query/contributions': onceChannel('what each node adds to each score', valueTypes.float64(['pairs', 'nodes'])),
  'query/degrees': onceChannel('the degrees of the two ends', valueTypes.float64(['pairs', 'ends'])),
}

/** The answers of a query: the score of each pair. */
export interface NeighbourhoodLinkAnswers {
  readonly predicted: Tensor
}

/** What a fitted neighbourhood predictor does. */
export interface NeighbourhoodLinkVerbs extends Verbs {
  /** The score of each pair of node indices `[pairs, 2]`: larger for a likelier edge. */
  readonly predict: (pairs: TensorLike) => Tensor
  /** The same scores, under the name a scorer looks for. */
  readonly decisionFunction: (pairs: TensorLike) => Tensor
  /** The area under the ROC curve over pairs (`data.x`) with 1 for an edge and 0 for none (`data.y`). */
  readonly score: (data: LearnData) => number
}

/** {@link neighbourhoodLinkPredictor} with typed observables. */
export type NeighbourhoodLinkPredictor = ObservableDirectEstimator<
  NeighbourhoodLinkHyper,
  Fitted<NeighbourhoodLinkParams> & NeighbourhoodLinkVerbs,
  NeighbourhoodLinkAnswers,
  NeighbourhoodLinkFitChannels,
  NeighbourhoodLinkPredictChannels
>

/** The number of edges at every node. */
const degreesOf = (nodes: number, edges: readonly (readonly [number, number])[]): Tensor<'float64'> =>
  segmentSum(ones([2 * edges.length]), asTensor(edges.flat(), 'int32') as Tensor<'int32'>, nodes) as Tensor<'float64'>

const KINDS: readonly LinkScore[] = [
  'common-neighbours',
  'jaccard',
  'adamic-adar',
  'resource-allocation',
  'preferential-attachment',
]

/**
 * A link predictor from the neighbourhoods of a graph: `fit` takes it as an adjacency matrix in `x`, `predict` scores
 * pairs of node indices and `score` is the area under the ROC curve over pairs with 0/1 targets (`linkExamples` makes
 * them from a split). Which common neighbours a score rests on is in `query/contributions`. Compare
 * `graphAutoencoder`, which learns its scores.
 *
 * @param hyper - Changes to {@link NEIGHBOURHOOD_LINK_DEFAULTS}.
 * @returns The estimator.
 * @concept link-prediction
 * @index estimator Link prediction from common neighbours, Adamic-Adar and other scores.
 * @example
 * ```ts
 * import { neighbourhoodLinkPredictor } from 'omai-engine/learn'
 * import { toFlat } from 'omai-engine/tensor'
 * // A square 0 - 1 - 2 - 3 - 0: the diagonals share two neighbours, the sides none.
 * const x = [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]
 * const fitted = neighbourhoodLinkPredictor({ kind: 'common-neighbours' }).fit({ x })
 * toFlat(fitted.predict([[0, 2], [0, 1]])) // => [2, 0]
 * ```
 */
export function neighbourhoodLinkPredictor(hyper: Partial<NeighbourhoodLinkHyper> = {}): NeighbourhoodLinkPredictor {
  checkOptions('neighbourhoodLinkPredictor', hyper, {
    kind: ['jaccard', 'common-neighbours', 'adamic-adar', 'resource-allocation', 'preferential-attachment'],
  })
  const who = 'neighbourhoodLinkPredictor'
  const complete = (h: Partial<NeighbourhoodLinkHyper>): NeighbourhoodLinkHyper => {
    const full = { ...NEIGHBOURHOOD_LINK_DEFAULTS, ...h }
    if (!KINDS.includes(full.kind)) throw new OmaiError('value', `${who}: unknown score '${String(full.kind)}'`)
    return full
  }
  const pairsOf = (x: TensorLike, nodes: number): [number, number][] => {
    const t = asTensor(x, 'int32') as Tensor
    if (t.shape.length !== 2 || t.shape[1] !== 2)
      throw new OmaiError('shape', `${who}: a query is pairs of node indices [pairs, 2]`)
    if (!toFlat(t).every((v) => v >= 0 && v < nodes))
      throw new OmaiError('value', `${who}: a node index is outside 0 to ${nodes - 1}`)
    return toArray(t) as [number, number][]
  }
  return observableEstimator<
    NeighbourhoodLinkHyper,
    NeighbourhoodLinkParams,
    NeighbourhoodLinkVerbs,
    NeighbourhoodLinkAnswers,
    NeighbourhoodLinkFitChannels,
    NeighbourhoodLinkPredictChannels
  >(
    {
      name: who,
      // A query is a pair of nodes, so there is no plane of features to draw.
      kind: 'other',
      defaults: complete(hyper),
      channels: { fit: NEIGHBOURHOOD_LINK_FIT, predict: NEIGHBOURHOOD_LINK_PREDICT },
      update: (h, changes) => complete({ ...h, ...changes }),
      hyperSpace: (h) => dict({ kind: choice([...KINDS], { default: h.kind, label: 'score' }) }),
      fit: (data, h, _options, report) => {
        const found = fromAdjacency(data.x, { directed: false })
        const edges = found.edges.flatMap((e): [number, number][] =>
          e.source === e.target ? [] : [[e.source, e.target]],
        )
        report.at(0)('links/degrees', () => degreesOf(found.n, edges))
        return { nodes: found.n, edges, kind: h.kind }
      },
      chain: (p) => {
        const g = graph(p.edges, { nodes: p.nodes })
        const degrees = degreesOf(p.nodes, p.edges)
        return (x, step) => {
          const pairs = step('pairs', () => pairsOf(x, p.nodes))
          const predicted = step(
            'predicted',
            () => asTensor(linkPredictionScores(g, pairs(), { kind: p.kind }).scores, 'float64') as Tensor,
          )
          return {
            answers: { predicted },
            channels: {
              'query/contributions': step('query/contributions', () => linkScoreTerms(g, pairs(), { kind: p.kind })),
              'query/degrees': step(
                'query/degrees',
                () => take(degrees, asTensor(pairs(), 'int32'), 0) as Tensor<'float64'>,
              ),
            },
          }
        }
      },
      verbs: (p, _h, chain) => {
        const predict = (x: TensorLike): Tensor => chain(x).answers.predicted()
        return {
          predict,
          decisionFunction: predict,
          nFeaturesIn: p.nodes,
          score: (data: LearnData): number =>
            rocAucScore(asTensor(requireTargets(data, who)) as Tensor, predict(data.x)).estimate.value,
        }
      },
    },
    complete(hyper),
  )
}
