/**
 * What the clustering estimators can report: while fitting, what each algorithm records at every step (the typed form of
 * the paths of its contract); for a query, the distances, kernel values or reference point behind a label. The
 * interfaces give the type each channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the clustering estimators.
 */

import type { Json } from '../base/index.ts'
import type {
  ClustererAnswers,
  FittedFacts,
  NoAnswers,
  NoChannels,
  ObservableEstimator,
  Verbs,
} from '../estimator/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  onlyWhen,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  stepChannel,
  stepChannels,
  type TensorSteps,
  valueTypes,
  withRole,
} from '../trace/index.ts'

const { real, integer, float64, int32 } = stepChannels

/**
 * A clusterer on the observable base: its queries answer `predicted`. `F` and `Q` are the fit and predict channels,
 * `A` the answers and `K` the paths its contract adds beside the fit channels.
 */
export type ObservableClusterer<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  F,
  Q = CentrePredictChannels,
  A = ClustererAnswers,
  K extends string = never,
> = ObservableEstimator<H, S, P, V, K, A, F, Q>

/** A clusterer that labels a query by a reference point ({@link NearestPredictChannels}). */
export type ReferenceClusterer<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  F,
  K extends string = never,
> = ObservableClusterer<H, S, P, V, F, NearestPredictChannels, ClustererAnswers, K>

/**
 * A biclusterer on the observable base. It labels the rows and columns of the matrix it was fitted to and says nothing
 * about new rows, so its queries have no answers and no channels of their own.
 */
export type Biclusterer<
  H extends object,
  S,
  P extends Json,
  V extends Verbs & FittedFacts,
  F,
  K extends string = never,
> = ObservableEstimator<H, S, P, V, K, NoAnswers, F, NoChannels>

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

/** What `lloydAlgorithm` and `miniBatchKMeansAlgorithm` write. */
export interface LloydChannels {
  readonly inertia: RealSteps
  readonly moved: RealSteps
  readonly centres: TensorSteps<'float64'>
  readonly labels: TensorSteps<'int32'>
}

/**
 * The channels of `lloydAlgorithm` and `miniBatchKMeansAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { lloydChannels } from 'omai-engine/cluster'
 * Object.keys(lloydChannels) // => ['inertia', 'moved', 'centres', 'labels']
 * ```
 */
export const lloydChannels: ChannelTable<LloydChannels> = {
  inertia: stepChannels.real('sum of squared distances of the rows to their nearest centre', 'lower', 'objective'),
  moved: stepChannels.real(
    'squared distance the centres moved this step (none before the first step)',
    undefined,
    'change',
  ),
  centres: withRole('state', stepChannels.float64('the cluster centres', 'k', 'd')),
  labels: withRole('state', stepChannels.int32('the nearest centre of each row', 'n')),
}

/** What `elkanAlgorithm` writes. */
export interface ElkanChannels {
  readonly inertia: RealSteps
  readonly moved: RealSteps
  readonly computed: RealSteps
  readonly skipped: RealSteps
  readonly centres: TensorSteps<'float64'>
  readonly labels: TensorSteps<'int32'>
  readonly upper: TensorSteps<'float64'>
}

/**
 * The channels of `elkanAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { elkanChannels } from 'omai-engine/cluster'
 * Object.keys(elkanChannels).length // => 7
 * ```
 */
export const elkanChannels: ChannelTable<ElkanChannels> = {
  inertia: stepChannels.real('sum of squared distances of the rows to their centres', 'lower', 'objective'),
  moved: stepChannels.real(
    'squared distance the centres moved this step (none before the first step)',
    undefined,
    'change',
  ),
  computed: stepChannels.real('point-to-centre distances computed this step'),
  skipped: stepChannels.real('point-to-centre distances the bounds made unnecessary this step'),
  centres: withRole('state', stepChannels.float64('the cluster centres', 'k', 'd')),
  labels: withRole('state', stepChannels.int32('the nearest centre of each row', 'n')),
  upper: withRole('state', stepChannels.float64('upper bound on the distance to the assigned centre', 'n')),
}

/** What `bisectingKMeansAlgorithm` writes. */
export interface BisectingKMeansChannels {
  readonly inertia: RealSteps
  readonly centres: TensorSteps<'float64'>
  readonly labels: TensorSteps<'float64'>
}

/**
 * The channels of `bisectingKMeansAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { bisectingKMeansChannels } from 'omai-engine/cluster'
 * Object.keys(bisectingKMeansChannels) // => ['inertia', 'centres', 'labels']
 * ```
 */
export const bisectingKMeansChannels: ChannelTable<BisectingKMeansChannels> = {
  inertia: stepChannels.real('total inertia after the split', 'lower', 'objective'),
  centres: withRole('state', stepChannels.float64('the cluster centres', 'c', 'd')),
  labels: withRole('state', stepChannels.float64('the cluster of each row', 'n')),
}

/** What `kernelKMeansAlgorithm` writes. */
export interface KernelKMeansChannels {
  readonly inertia: RealSteps
  readonly moved: RealSteps
  readonly labels: TensorSteps<'float64'>
}

/**
 * The channels of `kernelKMeansAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { kernelKMeansChannels } from 'omai-engine/cluster'
 * Object.keys(kernelKMeansChannels) // => ['inertia', 'moved', 'labels']
 * ```
 */
export const kernelKMeansChannels: ChannelTable<KernelKMeansChannels> = {
  inertia: stepChannels.real('feature-space sum of squared distances to the cluster means', 'lower', 'objective'),
  moved: stepChannels.real('rows that changed cluster in this step', 'lower', 'change'),
  labels: withRole('state', stepChannels.float64('the cluster of each row', 'n')),
}

/** What `copKMeansAlgorithm` writes. */
export interface CopKMeansChannels {
  readonly inertia: RealSteps
  readonly relaxed: RealSteps
  readonly moved: RealSteps
  readonly centres: TensorSteps<'float64'>
  readonly labels: TensorSteps<'float64'>
}

/**
 * The channels of `copKMeansAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { copKMeansChannels } from 'omai-engine/cluster'
 * Object.keys(copKMeansChannels) // => ['inertia', 'relaxed', 'moved', 'centres', 'labels']
 * ```
 */
export const copKMeansChannels: ChannelTable<CopKMeansChannels> = {
  inertia: stepChannels.real('sum of squared distances of the rows to their centres', 'lower', 'objective'),
  relaxed: stepChannels.real('rows placed against a constraint'),
  moved: stepChannels.real('rows that changed cluster in this step', 'lower', 'change'),
  centres: withRole('state', stepChannels.float64('the cluster centres', 'k', 'd')),
  labels: withRole('state', stepChannels.float64('the cluster of each row', 'n')),
}

/** What `fuzzyCMeansAlgorithm` writes. */
export interface FuzzyCMeansChannels {
  readonly objective: RealSteps
  readonly shift: RealSteps
  readonly centres: TensorSteps<'float64'>
  readonly memberships: TensorSteps<'float64'>
}

/**
 * The channels of `fuzzyCMeansAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { fuzzyCMeansChannels } from 'omai-engine/cluster'
 * Object.keys(fuzzyCMeansChannels) // => ['objective', 'shift', 'centres', 'memberships']
 * ```
 */
export const fuzzyCMeansChannels: ChannelTable<FuzzyCMeansChannels> = {
  objective: stepChannels.real('sum of u^m d^2', 'lower', 'objective'),
  shift: stepChannels.real('the largest distance a centre moved (none before the first step)', undefined, 'change'),
  centres: withRole('state', stepChannels.float64('the cluster centres', 'c', 'd')),
  memberships: withRole(
    'state',
    stepChannels.float64('the degree of membership of each row in each cluster', 'n', 'c'),
  ),
}

/** What `pamAlgorithm` writes. */
export interface PamChannels {
  readonly cost: RealSteps
  readonly improvement: RealSteps
  readonly medoids: TensorSteps<'int32'>
  readonly labels: TensorSteps<'int32'>
}

/**
 * The channels of `pamAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { pamChannels } from 'omai-engine/cluster'
 * Object.keys(pamChannels) // => ['cost', 'improvement', 'medoids', 'labels']
 * ```
 */
export const pamChannels: ChannelTable<PamChannels> = {
  cost: stepChannels.real('the total dissimilarity of the rows to their medoids', 'lower', 'objective'),
  improvement: stepChannels.real(
    'the fall in cost of the last round of exchanges: zero when no exchange lowers it',
    'lower',
    'change',
  ),
  medoids: withRole('state', stepChannels.int32('the medoid rows (indices)', 'k')),
  labels: withRole('state', stepChannels.int32('the nearest medoid of each row', 'n')),
}

/** What `kPrototypesAlgorithm` writes. */
export interface KPrototypesChannels {
  readonly cost: RealSteps
  readonly moved: CountSteps
  readonly prototypes: TensorSteps<'float64'>
  readonly labels: TensorSteps<'int32'>
}

/**
 * The channels of `kPrototypesAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { kPrototypesChannels } from 'omai-engine/cluster'
 * Object.keys(kPrototypesChannels) // => ['cost', 'moved', 'prototypes', 'labels']
 * ```
 */
export const kPrototypesChannels: ChannelTable<KPrototypesChannels> = {
  cost: stepChannels.real('the total dissimilarity of the rows to their prototypes', 'lower', 'objective'),
  moved: stepChannels.integer('rows that changed cluster at the last assignment', 'lower', 'change'),
  prototypes: withRole('state', stepChannels.float64('the mean or modal level of each column, per cluster', 'k', 'd')),
  labels: withRole('state', stepChannels.int32('the prototype of each row', 'n')),
}

/** What `consensusAlgorithm` writes. */
export interface ConsensusChannels {
  readonly ambiguity: RealSteps
  readonly change: RealSteps
  readonly labels: TensorSteps<'int32'>
  readonly consensus: TensorSteps<'float64'>
}

/**
 * The channels of `consensusAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { consensusChannels } from 'omai-engine/cluster'
 * Object.keys(consensusChannels) // => ['ambiguity', 'change', 'labels', 'consensus']
 * ```
 */
export const consensusChannels: ChannelTable<ConsensusChannels> = {
  ambiguity: stepChannels.real('the share of pairs whose consensus lies between 0.1 and 0.9', 'lower'),
  change: stepChannels.real('the mean absolute change of the consensus matrix in this run', 'lower', 'change'),
  labels: withRole('state', stepChannels.int32('the cluster of each row in this run (-1: not drawn)', 'n')),
  consensus: withRole(
    'state',
    stepChannels.float64('the share of the runs drawing two rows that put them together', 'n', 'n'),
  ),
}

/** What `sparseSubspaceAlgorithm` writes. */
export interface SparseSubspaceChannels {
  readonly objective: RealSteps
  readonly primalResidual: RealSteps
  readonly dualResidual: RealSteps
  readonly nonzeros: CountSteps
  readonly coefficients: TensorSteps<'float64'>
}

/**
 * The channels of `sparseSubspaceAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { sparseSubspaceChannels } from 'omai-engine/cluster'
 * Object.keys(sparseSubspaceChannels)[0] // => 'objective'
 * ```
 */
export const sparseSubspaceChannels: ChannelTable<SparseSubspaceChannels> = {
  objective: stepChannels.real(
    'the l1 norm of the coefficients plus the weighted squared reconstruction error',
    'lower',
    'objective',
  ),
  primalResidual: stepChannels.real('how far the two copies of the coefficients are apart', 'lower', 'stationarity'),
  dualResidual: stepChannels.real('the largest change of a coefficient in this step', 'lower', 'change'),
  nonzeros: stepChannels.integer('coefficients that are not zero', 'lower'),
  coefficients: withRole(
    'state',
    stepChannels.float64('the weight of each row (row) in representing each row (column)', 'n', 'n'),
  ),
}

/** What `dbscanAlgorithm` writes. */
export interface DbscanChannels {
  readonly clusters: CountSteps
  readonly unlabelled: RealSteps
  readonly labels: TensorSteps<'float64'>
}

/**
 * The channels of `dbscanAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { dbscanChannels } from 'omai-engine/cluster'
 * Object.keys(dbscanChannels) // => ['clusters', 'unlabelled', 'labels']
 * ```
 */
export const dbscanChannels: ChannelTable<DbscanChannels> = {
  clusters: stepChannels.integer('the number of clusters found'),
  unlabelled: stepChannels.real('the rows not yet in a cluster', undefined, 'progress'),
  labels: withRole('state', stepChannels.float64('the cluster of each row (-1: none)', 'n')),
}

/** What `opticsAlgorithm` writes. */
export interface OpticsChannels {
  readonly emittedReachability: RealSteps
  readonly reachability: TensorSteps<'float64'>
  readonly ordering: TensorSteps<'float64'>
  readonly clusters: CountSteps
  readonly labels: TensorSteps<'int32'>
}

/**
 * The channels of `opticsAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { opticsChannels } from 'omai-engine/cluster'
 * Object.keys(opticsChannels) // => ['emittedReachability', 'reachability', 'ordering', 'clusters', 'labels']
 * ```
 */
export const opticsChannels: ChannelTable<OpticsChannels> = {
  emittedReachability: stepChannels.real('the reachability of the point just emitted, when it has one'),
  reachability: withRole('state', stepChannels.float64('reachability of each row so far (-1: not reached)', 'n')),
  ordering: withRole('state', stepChannels.float64('the rows in the order emitted', 't')),
  clusters: onlyWhen('an extraction is given', stepChannels.integer('clusters read from the ordering so far')),
  labels: onlyWhen(
    'an extraction is given',
    withRole('state', stepChannels.int32('the cluster of each row so far (-1: none)', 'n')),
  ),
}

/** What `meanShiftAlgorithm` writes. */
export interface MeanShiftChannels {
  readonly moving: RealSteps
  readonly shift: RealSteps
  readonly seeds: TensorSteps<'float64'>
}

/**
 * The channels of `meanShiftAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { meanShiftChannels } from 'omai-engine/cluster'
 * Object.keys(meanShiftChannels) // => ['moving', 'shift', 'seeds']
 * ```
 */
export const meanShiftChannels: ChannelTable<MeanShiftChannels> = {
  moving: stepChannels.real('the seeds still moving'),
  shift: stepChannels.real('the farthest a seed moved in this step', 'lower', 'change'),
  seeds: withRole('state', stepChannels.float64('the position of every seed', 's', 'd')),
}

/** What `agglomerativeAlgorithm` writes. */
export interface AgglomerativeChannels {
  readonly height: RealSteps
  readonly clusters: CountSteps
  readonly labels: TensorSteps<'int32'>
  readonly merges: TensorSteps<'float64'>
}

/**
 * The channels of `agglomerativeAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { agglomerativeChannels } from 'omai-engine/cluster'
 * Object.keys(agglomerativeChannels) // => ['height', 'clusters', 'labels', 'merges']
 * ```
 */
export const agglomerativeChannels: ChannelTable<AgglomerativeChannels> = {
  height: stepChannels.real('the height of the merge just made'),
  clusters: stepChannels.integer('the number of clusters left', undefined, 'progress'),
  labels: withRole('state', stepChannels.int32('the cluster of each row now', 'n')),
  merges: withRole('state', stepChannel('the linkage matrix so far', valueTypes.float64(['m', 4]))),
}

/** What `birchAlgorithm` writes. */
export interface BirchChannels {
  readonly subclusters: CountSteps
  readonly centres: TensorSteps<'float64'>
}

/**
 * The channels of `birchAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { birchChannels } from 'omai-engine/cluster'
 * Object.keys(birchChannels) // => ['subclusters', 'centres']
 * ```
 */
export const birchChannels: ChannelTable<BirchChannels> = {
  subclusters: stepChannels.integer('the number of leaf subclusters'),
  centres: withRole('state', stepChannels.float64('the centres of the leaf subclusters', 's', 'd')),
}

/** What `affinityPropagationAlgorithm` writes. */
export interface AffinityPropagationChannels {
  readonly netSimilarity: RealSteps
  readonly change: RealSteps
  readonly exemplars: CountSteps
  readonly labels: TensorSteps<'float64'>
}

/**
 * The channels of `affinityPropagationAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { affinityPropagationChannels } from 'omai-engine/cluster'
 * Object.keys(affinityPropagationChannels) // => ['netSimilarity', 'change', 'exemplars', 'labels']
 * ```
 */
export const affinityPropagationChannels: ChannelTable<AffinityPropagationChannels> = {
  netSimilarity: stepChannels.real(
    'the summed similarity of every row to its exemplar, preferences included',
    'higher',
    'objective',
  ),
  change: stepChannels.real('the largest change of a message in this step', 'lower', 'change'),
  exemplars: stepChannels.integer('the number of rows that are exemplars now'),
  labels: withRole('state', stepChannels.float64('the exemplar each row follows', 'n')),
}

/** What `spectralBiclusteringAlgorithm` writes. */
export interface SpectralBiclusteringChannels {
  readonly rowInertia: RealSteps
  readonly columnInertia: RealSteps
  readonly stage: RealSteps
  readonly inertia: RealSteps
  readonly shift: RealSteps
  readonly rowLabels: TensorSteps<'float64'>
  readonly columnLabels: TensorSteps<'float64'>
}

/**
 * The channels of `spectralBiclusteringAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { spectralBiclusteringChannels } from 'omai-engine/cluster'
 * Object.keys(spectralBiclusteringChannels).length // => 7
 * ```
 */
export const spectralBiclusteringChannels: ChannelTable<SpectralBiclusteringChannels> = {
  rowInertia: stepChannels.real(
    'squared distance of the rows to their centres, in the span of the column vectors',
    'lower',
  ),
  columnInertia: stepChannels.real(
    'squared distance of the columns to their centres, in the span of the row vectors',
    'lower',
  ),
  stage: stepChannels.real('0 while the rows are being clustered, 1 while the columns are', undefined, 'progress'),
  inertia: stepChannels.real('the inertia of the side being clustered at this stage', 'lower', 'objective'),
  shift: stepChannels.real('squared distance the centres of that side moved in this step', 'lower', 'change'),
  rowLabels: withRole('state', stepChannels.float64('the row cluster of each row', 'n')),
  columnLabels: withRole('state', stepChannels.float64('the column cluster of each column', 'd')),
}

/** What Lloyd's iterations record: `kMeans`, `miniBatchKMeans`, and the k-means stage of the spectral methods. */
export interface LloydFitChannels extends PrefixedChannels<'solver', LloydChannels> {}

/** The fit channels of {@link LloydFitChannels}. */
export const LLOYD_FIT: ChannelTable<LloydFitChannels> = {
  ...prefixChannels('solver', lloydChannels),
}

/** What Elkan's k-means records: Lloyd's, the distances computed and saved, and the upper bounds. */
export interface ElkanFitChannels extends PrefixedChannels<'solver', ElkanChannels> {}

/** The fit channels of `elkanKMeans`. */
export const ELKAN_FIT: ChannelTable<ElkanFitChannels> = {
  ...prefixChannels('solver', elkanChannels),
}

/** What bisecting k-means records at each split. */
export interface BisectingFitChannels extends PrefixedChannels<'solver', BisectingKMeansChannels> {}

/** The fit channels of `bisectingKMeans`. */
export const BISECTING_FIT: ChannelTable<BisectingFitChannels> = {
  ...prefixChannels('solver', bisectingKMeansChannels),
}

/** What kernel k-means records. */
export interface KernelKMeansFitChannels extends PrefixedChannels<'solver', KernelKMeansChannels> {}

/** The fit channels of `kernelKMeans`. */
export const KERNEL_KMEANS_FIT: ChannelTable<KernelKMeansFitChannels> = {
  ...prefixChannels('solver', kernelKMeansChannels),
}

/** What constrained k-means records. */
export interface CopKMeansFitChannels extends PrefixedChannels<'solver', CopKMeansChannels> {}

/** The fit channels of `copKMeans`. */
export const COP_KMEANS_FIT: ChannelTable<CopKMeansFitChannels> = {
  ...prefixChannels('solver', copKMeansChannels),
}

/** What fuzzy c-means records. */
export interface FuzzyFitChannels extends PrefixedChannels<'solver', FuzzyCMeansChannels> {}

/** The fit channels of `fuzzyCMeans`. */
export const FUZZY_FIT: ChannelTable<FuzzyFitChannels> = {
  ...prefixChannels('solver', fuzzyCMeansChannels),
}

/** What the k-medoids searches record. */
export interface MedoidFitChannels extends PrefixedChannels<'solver', PamChannels> {}

/** The fit channels of `kMedoids`. */
export const MEDOID_FIT: ChannelTable<MedoidFitChannels> = {
  ...prefixChannels('solver', pamChannels),
  'solver/improvement': onlyWhen('method pam', pamChannels.improvement),
}

/** What k-prototypes and k-modes record. */
export interface PrototypeFitChannels extends PrefixedChannels<'solver', KPrototypesChannels> {}

/** The fit channels of `kPrototypes` and `kModes`. */
export const PROTOTYPE_FIT: ChannelTable<PrototypeFitChannels> = {
  ...prefixChannels('solver', kPrototypesChannels),
}

/** What a query of k-prototypes reports: the dissimilarities and the two parts they are made of. */
export interface PrototypePredictChannels {
  readonly 'query/distances': Tensor<'float64'>
  readonly 'query/numeric': Tensor<'float64'>
  readonly 'query/mismatches': Tensor<'float64'>
}

/** The predict channels of `kPrototypes` and `kModes`. */
export const PROTOTYPE_PREDICT: ChannelTable<PrototypePredictChannels> = {
  'query/distances': onceChannel(
    'the dissimilarity to every prototype: the numeric part plus gamma times the mismatches',
    valueTypes.float64(['queries', 'clusters']),
  ),
  'query/numeric': onceChannel(
    'the squared distance over the numeric columns to every prototype',
    valueTypes.float64(['queries', 'clusters']),
  ),
  'query/mismatches': onceChannel(
    'the categorical columns that differ from every prototype',
    valueTypes.float64(['queries', 'clusters']),
  ),
}

/** What consensus clustering records at each subsample. */
export interface ConsensusFitChannels extends PrefixedChannels<'solver', ConsensusChannels> {}

/** The fit channels of `consensusClustering`. */
export const CONSENSUS_FIT: ChannelTable<ConsensusFitChannels> = {
  ...prefixChannels('solver', consensusChannels),
}

/** What sparse subspace clustering records at each ADMM iteration. */
export interface SubspaceFitChannels extends PrefixedChannels<'solver', SparseSubspaceChannels> {}

/** The fit channels of `sparseSubspaceClustering`. */
export const SUBSPACE_FIT: ChannelTable<SubspaceFitChannels> = {
  ...prefixChannels('solver', sparseSubspaceChannels),
}

/** What DBSCAN records. */
export interface DbscanFitChannels extends PrefixedChannels<'solver', DbscanChannels> {
  /** What each row is so far: 2 a core point, 1 a border point, 0 neither (noise at the end). */
  readonly 'solver/roles': TensorSteps<'int32'>
}

/** The fit channels of `dbscan`. */
export const DBSCAN_FIT: ChannelTable<DbscanFitChannels> = {
  'solver/roles': int32('each row so far: 2 core, 1 border, 0 in no cluster and not core', 'rows'),
  ...prefixChannels('solver', dbscanChannels),
}

/** What OPTICS records. */
export interface OpticsFitChannels extends PrefixedChannels<'solver', OpticsChannels> {
  /** The core distance of each row, written once as the run ends (-1: not a core point within maxEps). */
  readonly 'solver/coreDistances': Tensor<'float64'>
}

/** The fit channels of `optics`. */
export const OPTICS_FIT: ChannelTable<OpticsFitChannels> = {
  'solver/coreDistances': onceChannel(
    'the distance from each row to its minSamples-th nearest row, itself included (-1: none within maxEps)',
    valueTypes.float64(['rows']),
  ),
  ...prefixChannels('solver', opticsChannels),
}

/** What HDBSCAN records, by phase: the tree growing, the condensing, the selection and the labels. */
export interface HdbscanFitChannels {
  readonly 'solver/merges': CountSteps
  readonly 'solver/clusters': CountSteps
  readonly 'solver/selected': CountSteps
  readonly 'hdbscan/phase': CountSteps
  readonly 'tree/merge': CountSteps
  readonly 'tree/height': RealSteps
  readonly 'tree/size': CountSteps
  readonly 'condense/split': CountSteps
  readonly 'condense/lambda': RealSteps
  readonly 'condense/clusters': CountSteps
  readonly 'select/cluster': CountSteps
  readonly 'select/stability': RealSteps
  readonly 'select/selected': CountSteps
  readonly 'labels/labels': TensorSteps<'int32'>
  readonly 'labels/strength': TensorSteps
  readonly 'labels/clusters': CountSteps
  readonly 'labels/noise': CountSteps
}

/** The fit channels of `hdbscanEstimator`. */
export const HDBSCAN_FIT: ChannelTable<HdbscanFitChannels> = {
  'solver/merges': integer('merges of the single-linkage tree'),
  'solver/clusters': integer('clusters of the condensed tree'),
  'solver/selected': integer('clusters selected so far'),
  'hdbscan/phase': integer('the phase: 0 tree, 1 condense, 2 select, 3 label, 4 done'),
  'tree/merge': integer('merges of the single-linkage tree so far'),
  'tree/height': real('the mutual reachability distance of the merge just made'),
  'tree/size': integer('the size of the cluster the merge just made'),
  'condense/split': integer('1 when the tree node just visited split into two clusters, else 0'),
  'condense/lambda': real('1 / distance at the tree node just visited (none when the distance is 0)'),
  'condense/clusters': integer('clusters of the condensed tree so far'),
  'select/cluster': integer('the id of the condensed cluster just visited'),
  'select/stability': real('the stability of that cluster'),
  'select/selected': integer('clusters selected so far'),
  'labels/labels': int32('the cluster of each row (-1: noise)', 'rows'),
  'labels/strength': float64('the membership strength of each row', 'rows'),
  'labels/clusters': integer('the number of clusters'),
  'labels/noise': integer('the number of noise points'),
}

/** What mean shift records. */
export interface MeanShiftFitChannels extends PrefixedChannels<'solver', MeanShiftChannels> {}

/** The fit channels of `meanShift`. */
export const MEAN_SHIFT_FIT: ChannelTable<MeanShiftFitChannels> = {
  ...prefixChannels('solver', meanShiftChannels),
}

/** What agglomerative clustering records at each merge. */
export interface AgglomerativeFitChannels extends PrefixedChannels<'solver', AgglomerativeChannels> {}

/** The fit channels of `agglomerativeClustering`. */
export const AGGLOMERATIVE_FIT: ChannelTable<AgglomerativeFitChannels> = {
  ...prefixChannels('solver', agglomerativeChannels),
}

/** What BIRCH records as it reads the rows. */
export interface BirchFitChannels extends PrefixedChannels<'solver', BirchChannels> {}

/** The fit channels of `birch`. */
export const BIRCH_FIT: ChannelTable<BirchFitChannels> = {
  ...prefixChannels('solver', birchChannels),
}

/** What affinity propagation records. */
export interface AffinityFitChannels extends PrefixedChannels<'solver', AffinityPropagationChannels> {
  /** r(i, k): how well suited row k is to be the exemplar of row i, against the other candidates. */
  readonly 'solver/responsibility': TensorSteps
  /** a(i, k): how right it would be for row i to choose row k, from the support k has from others. */
  readonly 'solver/availability': TensorSteps
}

/** The fit channels of `affinityPropagation`. */
export const AFFINITY_FIT: ChannelTable<AffinityFitChannels> = {
  'solver/responsibility': float64('the responsibility message of each row for each candidate', 'rows', 'rows'),
  'solver/availability': float64('the availability message of each candidate to each row', 'rows', 'rows'),
  ...prefixChannels('solver', affinityPropagationChannels),
}

/** What spectral biclustering records as it clusters the rows, then the columns. */
export interface BiclusteringFitChannels extends PrefixedChannels<'solver', SpectralBiclusteringChannels> {}

/** The fit channels of `spectralBiclustering`. */
export const BICLUSTERING_FIT: ChannelTable<BiclusteringFitChannels> = {
  ...prefixChannels('solver', spectralBiclusteringChannels),
}

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

/** What lies behind a label chosen by the nearest centre: the distance to every centre. */
export interface CentrePredictChannels {
  readonly 'query/distances': Tensor<'float64'>
}

const distancesTo = (description: string, axis: string) =>
  onceChannel(description, valueTypes.float64(['queries', axis]))

/** The predict channels of the clusterers that keep centres: Euclidean distances. */
export const CENTRE_PREDICT: ChannelTable<CentrePredictChannels> = {
  'query/distances': distancesTo('the Euclidean distance from each query to each centre', 'clusters'),
}

/** The predict channels of `kMedoids`: dissimilarities to the medoids. */
export const MEDOID_PREDICT: ChannelTable<CentrePredictChannels> = {
  'query/distances': distancesTo(
    'the dissimilarity of each query to each medoid, by the metric of the fit',
    'clusters',
  ),
}

/** What lies behind a kernel k-means label: the kernel with the training rows and the feature-space distances. */
export interface KernelPredictChannels {
  readonly 'query/kernel': Tensor<'float64'>
  readonly 'query/distances': Tensor<'float64'>
}

/** The predict channels of `kernelKMeans`. */
export const KERNEL_PREDICT: ChannelTable<KernelPredictChannels> = {
  'query/kernel': distancesTo('the kernel of each query with each training row', 'rows'),
  'query/distances': distancesTo('the squared feature-space distance of each query to each cluster mean', 'clusters'),
}

/**
 * What lies behind a label taken from a reference point (a core sample, a centre, an exemplar, a subcluster or a
 * training row): the distance to every point, and which point gave the label.
 */
export interface NearestPredictChannels {
  readonly 'query/distances': Tensor<'float64'>
  readonly 'query/nearest': Tensor<'int32'>
}

/**
 * The predict channels of a model that labels a query by a reference point.
 *
 * @param what - What the points are called in the descriptions, such as `'core sample'`.
 * @returns The table of {@link NearestPredictChannels}.
 * @example
 * ```ts
 * import { nearestPredict } from 'omai-engine/cluster'
 * nearestPredict('exemplar')['query/nearest'].description // => 'the exemplar whose label each query took (-1: none near enough)'
 * ```
 */
export function nearestPredict(what: string): ChannelTable<NearestPredictChannels> {
  return {
    'query/distances': distancesTo(`the distance from each query to each ${what}`, 'points'),
    'query/nearest': onceChannel(
      `the ${what} whose label each query took (-1: none near enough)`,
      valueTypes.int32(['queries']),
    ),
  }
}
