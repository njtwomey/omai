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
} from '../learn/index.ts'
import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  onlyWhen,
  type RealSteps,
  stepChannels,
  type TensorSteps,
  valueTypes,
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

/** What Lloyd's iterations record: `kMeans`, `miniBatchKMeans`, and the k-means stage of the spectral methods. */
export interface LloydFitChannels {
  readonly 'solver/inertia': RealSteps
  readonly 'solver/moved': RealSteps
  readonly 'solver/centres': TensorSteps
  readonly 'solver/labels': TensorSteps<'int32'>
}

/** The fit channels of {@link LloydFitChannels}. */
export const LLOYD_FIT: ChannelTable<LloydFitChannels> = {
  'solver/inertia': real('the sum of squared distances of the rows to their centres', 'lower'),
  'solver/moved': real('the squared distance the centres moved (none before the first step)'),
  'solver/centres': float64('the cluster centres', 'clusters', 'features'),
  'solver/labels': int32('the cluster of each row', 'rows'),
}

/** What Elkan's k-means records: Lloyd's, the distances computed and saved, and the upper bounds. */
export interface ElkanFitChannels extends LloydFitChannels {
  readonly 'solver/computed': CountSteps
  readonly 'solver/skipped': CountSteps
  readonly 'solver/upper': TensorSteps
}

/** The fit channels of `elkanKMeans`. */
export const ELKAN_FIT: ChannelTable<ElkanFitChannels> = {
  ...LLOYD_FIT,
  'solver/computed': integer('point-to-centre distances computed'),
  'solver/skipped': integer('point-to-centre distances the bounds made unnecessary'),
  'solver/upper': float64('the upper bound on the distance of each row to its centre', 'rows'),
}

/** What bisecting k-means records at each split. */
export interface BisectingFitChannels {
  readonly 'solver/inertia': RealSteps
  readonly 'solver/centres': TensorSteps
  readonly 'solver/labels': TensorSteps<'int32'>
}

/** The fit channels of `bisectingKMeans`. */
export const BISECTING_FIT: ChannelTable<BisectingFitChannels> = {
  'solver/inertia': real('the total inertia after the split', 'lower'),
  'solver/centres': float64('the cluster centres so far', 'clusters', 'features'),
  'solver/labels': int32('the cluster of each row', 'rows'),
}

/** What kernel k-means records. */
export interface KernelKMeansFitChannels {
  readonly 'solver/moved': RealSteps
  readonly 'solver/inertia': RealSteps
  readonly 'solver/labels': TensorSteps<'int32'>
}

/** The fit channels of `kernelKMeans`. */
export const KERNEL_KMEANS_FIT: ChannelTable<KernelKMeansFitChannels> = {
  'solver/moved': real('the rows that changed cluster', 'lower'),
  'solver/inertia': real('the sum of squared feature-space distances to the cluster means', 'lower'),
  'solver/labels': int32('the cluster of each row', 'rows'),
}

/** What constrained k-means records. */
export interface CopKMeansFitChannels {
  readonly 'solver/moved': RealSteps
  readonly 'solver/inertia': RealSteps
  readonly 'solver/relaxed': CountSteps
  readonly 'solver/centres': TensorSteps
  readonly 'solver/labels': TensorSteps<'int32'>
}

/** The fit channels of `copKMeans`. */
export const COP_KMEANS_FIT: ChannelTable<CopKMeansFitChannels> = {
  'solver/moved': real('the rows that changed cluster', 'lower'),
  'solver/inertia': real('the sum of squared distances of the rows to their centres', 'lower'),
  'solver/relaxed': integer('rows placed against a constraint'),
  'solver/centres': float64('the cluster centres', 'clusters', 'features'),
  'solver/labels': int32('the cluster of each row', 'rows'),
}

/** What fuzzy c-means records. */
export interface FuzzyFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/shift': RealSteps
  readonly 'solver/centres': TensorSteps
  readonly 'solver/memberships': TensorSteps
}

/** The fit channels of `fuzzyCMeans`. */
export const FUZZY_FIT: ChannelTable<FuzzyFitChannels> = {
  'solver/objective': real('the sum of u^m d^2', 'lower'),
  'solver/shift': real('the largest distance a centre moved (none before the first step)'),
  'solver/centres': float64('the cluster centres', 'clusters', 'features'),
  'solver/memberships': float64('the degree of membership of each row in each cluster', 'rows', 'clusters'),
}

/** What the k-medoids searches record. */
export interface MedoidFitChannels {
  readonly 'solver/improvement': RealSteps
  readonly 'solver/cost': RealSteps
  readonly 'solver/medoids': TensorSteps<'int32'>
  readonly 'solver/labels': TensorSteps<'int32'>
}

/** The fit channels of `kMedoids`. */
export const MEDOID_FIT: ChannelTable<MedoidFitChannels> = {
  'solver/improvement': onlyWhen('method pam', real('the fall in cost of the last round of exchanges', 'lower')),
  'solver/cost': real('the total dissimilarity of the rows to their medoids', 'lower'),
  'solver/medoids': int32('the rows that are medoids', 'clusters'),
  'solver/labels': int32('the nearest medoid of each row', 'rows'),
}

/** What k-prototypes and k-modes record. */
export interface PrototypeFitChannels {
  readonly 'solver/cost': RealSteps
  readonly 'solver/moved': CountSteps
  readonly 'solver/prototypes': TensorSteps
  readonly 'solver/labels': TensorSteps<'int32'>
}

/** The fit channels of `kPrototypes` and `kModes`. */
export const PROTOTYPE_FIT: ChannelTable<PrototypeFitChannels> = {
  'solver/cost': real('the total dissimilarity of the rows to their prototypes', 'lower'),
  'solver/moved': integer('rows that changed cluster at the last assignment'),
  'solver/prototypes': float64('the mean or modal level of each column, per cluster', 'clusters', 'features'),
  'solver/labels': int32('the prototype of each row', 'rows'),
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
export interface ConsensusFitChannels {
  readonly 'solver/ambiguity': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/labels': TensorSteps<'int32'>
  readonly 'solver/consensus': TensorSteps
}

/** The fit channels of `consensusClustering`. */
export const CONSENSUS_FIT: ChannelTable<ConsensusFitChannels> = {
  'solver/ambiguity': real('the share of pairs whose consensus lies between 0.1 and 0.9', 'lower'),
  'solver/change': real('the mean absolute change of the consensus matrix in this run', 'lower'),
  'solver/labels': int32('the cluster of each row in this run (-1: not drawn)', 'rows'),
  'solver/consensus': float64('the share of the runs drawing two rows that put them together', 'rows', 'rows'),
}

/** What sparse subspace clustering records at each ADMM iteration. */
export interface SubspaceFitChannels {
  readonly 'solver/objective': RealSteps
  readonly 'solver/primalResidual': RealSteps
  readonly 'solver/dualResidual': RealSteps
  readonly 'solver/nonzeros': CountSteps
  readonly 'solver/coefficients': TensorSteps
}

/** The fit channels of `sparseSubspaceClustering`. */
export const SUBSPACE_FIT: ChannelTable<SubspaceFitChannels> = {
  'solver/objective': real('the l1 norm of the coefficients plus the weighted squared reconstruction error', 'lower'),
  'solver/primalResidual': real('how far the two copies of the coefficients are apart', 'lower'),
  'solver/dualResidual': real('the largest change of a coefficient in this step', 'lower'),
  'solver/nonzeros': integer('coefficients that are not zero', 'lower'),
  'solver/coefficients': float64('the weight of each row (row) in representing each row (column)', 'rows', 'rows'),
}

/** What DBSCAN records. */
export interface DbscanFitChannels {
  readonly 'solver/clusters': CountSteps
  readonly 'solver/unlabelled': CountSteps
  readonly 'solver/labels': TensorSteps<'int32'>
  /** What each row is so far: 2 a core point, 1 a border point, 0 neither (noise at the end). */
  readonly 'solver/roles': TensorSteps<'int32'>
}

/** The fit channels of `dbscan`. */
export const DBSCAN_FIT: ChannelTable<DbscanFitChannels> = {
  'solver/clusters': integer('the number of clusters found'),
  'solver/unlabelled': integer('the rows not yet in a cluster'),
  'solver/labels': int32('the cluster of each row (-1: none)', 'rows'),
  'solver/roles': int32('each row so far: 2 core, 1 border, 0 in no cluster and not core', 'rows'),
}

/** What OPTICS records. */
export interface OpticsFitChannels {
  readonly 'solver/emittedReachability': RealSteps
  readonly 'solver/reachability': TensorSteps
  readonly 'solver/ordering': TensorSteps<'int32'>
  /** The core distance of each row, written once as the run ends (-1: not a core point within maxEps). */
  readonly 'solver/coreDistances': Tensor<'float64'>
  readonly 'solver/clusters': CountSteps
  readonly 'solver/labels': TensorSteps<'int32'>
}

/** The fit channels of `optics`. */
export const OPTICS_FIT: ChannelTable<OpticsFitChannels> = {
  'solver/emittedReachability': real('the reachability of the point just emitted, when it has one'),
  'solver/reachability': float64('the reachability of each row so far (-1: not reached)', 'rows'),
  'solver/ordering': int32('the rows in the order emitted', 'emitted'),
  'solver/coreDistances': onceChannel(
    'the distance from each row to its minSamples-th nearest row, itself included (-1: none within maxEps)',
    valueTypes.float64(['rows']),
  ),
  'solver/clusters': integer('clusters read from the ordering so far'),
  'solver/labels': int32('the cluster of each row so far (-1: none)', 'rows'),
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
export interface MeanShiftFitChannels {
  readonly 'solver/shift': RealSteps
  readonly 'solver/moving': CountSteps
  readonly 'solver/seeds': TensorSteps
}

/** The fit channels of `meanShift`. */
export const MEAN_SHIFT_FIT: ChannelTable<MeanShiftFitChannels> = {
  'solver/shift': real('the farthest a seed moved', 'lower'),
  'solver/moving': integer('the seeds still moving'),
  'solver/seeds': float64('the position of every seed', 'seeds', 'features'),
}

/** What agglomerative clustering records at each merge. */
export interface AgglomerativeFitChannels {
  readonly 'solver/height': RealSteps
  readonly 'solver/clusters': CountSteps
  readonly 'solver/labels': TensorSteps<'int32'>
  readonly 'solver/merges': TensorSteps
}

/** The fit channels of `agglomerativeClustering`. */
export const AGGLOMERATIVE_FIT: ChannelTable<AgglomerativeFitChannels> = {
  'solver/height': real('the height of the merge just made'),
  'solver/clusters': integer('the number of clusters left'),
  'solver/labels': int32('the cluster of each row now', 'rows'),
  'solver/merges': float64('the linkage matrix so far: two clusters, height, size', 'merges', 'columns'),
}

/** What BIRCH records as it reads the rows. */
export interface BirchFitChannels {
  readonly 'solver/subclusters': CountSteps
  readonly 'solver/centres': TensorSteps
}

/** The fit channels of `birch`. */
export const BIRCH_FIT: ChannelTable<BirchFitChannels> = {
  'solver/subclusters': integer('the number of leaf subclusters'),
  'solver/centres': float64('the centres of the leaf subclusters', 'subclusters', 'features'),
}

/** What affinity propagation records. */
export interface AffinityFitChannels {
  readonly 'solver/netSimilarity': RealSteps
  readonly 'solver/change': RealSteps
  readonly 'solver/exemplars': CountSteps
  readonly 'solver/labels': TensorSteps<'int32'>
  /** r(i, k): how well suited row k is to be the exemplar of row i, against the other candidates. */
  readonly 'solver/responsibility': TensorSteps
  /** a(i, k): how right it would be for row i to choose row k, from the support k has from others. */
  readonly 'solver/availability': TensorSteps
}

/** The fit channels of `affinityPropagation`. */
export const AFFINITY_FIT: ChannelTable<AffinityFitChannels> = {
  'solver/netSimilarity': real('the summed similarity of the rows to their exemplars', 'higher'),
  'solver/change': real('the largest change of a message', 'lower'),
  'solver/exemplars': integer('the number of rows that are exemplars now'),
  'solver/labels': int32('the exemplar each row follows', 'rows'),
  'solver/responsibility': float64('the responsibility message of each row for each candidate', 'rows', 'rows'),
  'solver/availability': float64('the availability message of each candidate to each row', 'rows', 'rows'),
}

/** What spectral biclustering records as it clusters the rows, then the columns. */
export interface BiclusteringFitChannels {
  readonly 'solver/inertia': RealSteps
  readonly 'solver/shift': RealSteps
  readonly 'solver/rowInertia': RealSteps
  readonly 'solver/columnInertia': RealSteps
  readonly 'solver/stage': CountSteps
  readonly 'solver/rowLabels': TensorSteps<'int32'>
  readonly 'solver/columnLabels': TensorSteps<'int32'>
}

/** The fit channels of `spectralBiclustering`. */
export const BICLUSTERING_FIT: ChannelTable<BiclusteringFitChannels> = {
  'solver/inertia': real('the inertia of the side being clustered', 'lower'),
  'solver/shift': real('the squared distance the centres of that side moved', 'lower'),
  'solver/rowInertia': real('the squared distance of the rows to their centres', 'lower'),
  'solver/columnInertia': real('the squared distance of the columns to their centres', 'lower'),
  'solver/stage': integer('0 while the rows are being clustered, 1 while the columns are'),
  'solver/rowLabels': int32('the row cluster of each row', 'rows'),
  'solver/columnLabels': int32('the column cluster of each column', 'features'),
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
