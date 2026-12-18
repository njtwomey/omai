/**
 * The xi extraction of OPTICS (Ankerst et al. 1999, section 4.3; scikit-learn's `cluster_optics_xi`): clusters are read
 * from the reachability plot as the valleys between a steep way down and a steep way up, so clusters of different
 * densities, and clusters inside clusters, come out of one ordering without choosing a radius.
 */

import { OmaiError } from '../base/index.ts'
import {
  arange,
  asTensor,
  concat,
  div,
  full,
  greater,
  greaterEqual,
  item,
  less,
  lessEqual,
  max,
  reshape,
  scatter,
  slice,
  type Tensor,
  take,
  toFlat,
  type Value,
} from '../tensor/index.ts'
import {
  type Algorithm,
  type ChannelTable,
  type CountSteps,
  channels,
  type ObservationOf,
  runAlgorithm,
  stateFromJson,
  stateToJson,
  stepChannels,
  type TensorSteps,
} from '../trace/index.ts'
import type { OpticsOrdering } from './density.ts'

/** Options of {@link opticsXi}. */
export interface XiOptions {
  /** How steep a step of the plot must be to bound a cluster: a fall or rise by this share (default 0.05). */
  readonly xi?: number
  /** A steep area may hold at most this many consecutive steps that are not steep (the ordering's core threshold). */
  readonly minSamples?: number
  /** The smallest cluster kept (default `minSamples`). */
  readonly minClusterSize?: number
  /** Trim a cluster's end until its last point was reached from inside it (Schubert and Gertz 2018; default true). */
  readonly predecessorCorrection?: boolean
}

/** A run of the reachability plot that falls or rises steeply, as positions in the ordering. */
export interface SteepArea {
  readonly direction: 'down' | 'up'
  readonly start: number
  readonly end: number
}

/** What {@link opticsXi} finds. */
export interface XiClusters {
  /** A label per row (-1 for noise): the smallest cluster each row is in. */
  readonly labels: number[]
  /** `[start, end]` positions in the ordering, both inclusive; a cluster comes before the ones that hold it. */
  readonly clusters: number[][]
  /** The steep areas found, left to right. */
  readonly steepAreas: SteepArea[]
}

/** The last index of the steep area that starts at `start`. */
function extend(steep: readonly boolean[], against: readonly boolean[], start: number, minSamples: number): number {
  let idle = 0
  let end = start
  for (let i = start; i < steep.length; i++) {
    if (steep[i]) {
      idle = 0
      end = i
    } else if (!against[i]) {
      if (++idle > minSamples) break
    } else return end
  }
  return end
}

/** A steep downward area still able to open a cluster, and the highest reachability met since it. */
export interface OpenDownArea {
  readonly start: number
  readonly end: number
  readonly mib: number
}

/** The state of {@link opticsXiAlgorithm}: how far along the plot it is and what it has found. */
export interface XiState {
  /** The first position not inside a steep area already handled. */
  readonly position: number
  /** The highest reachability met since the last steep area. */
  readonly mib: number
  /** The downward areas that can still open a cluster. */
  readonly open: readonly OpenDownArea[]
  readonly steepAreas: readonly SteepArea[]
  /** `[first, last]` positions of the clusters found. */
  readonly clusters: readonly (readonly number[])[]
}

/** What {@link opticsXiAlgorithm} writes. */
export interface XiChannels {
  readonly position: CountSteps
  readonly open: CountSteps
  readonly clusters: CountSteps
  readonly labels: TensorSteps<'int32'>
}

/**
 * The channels of {@link opticsXiAlgorithm}, for `observedRun`.
 *
 * @example
 * ```ts
 * import { opticsXiChannels } from 'omai-engine/cluster'
 * Object.keys(opticsXiChannels) // => ['position', 'open', 'clusters', 'labels']
 * ```
 */
export const opticsXiChannels: ChannelTable<XiChannels> = {
  position: stepChannels.integer('the position in the ordering the scan has reached'),
  open: stepChannels.integer('steep downward areas that can still open a cluster'),
  clusters: stepChannels.integer('clusters found, nested ones counted'),
  labels: stepChannels.int32('the smallest cluster of each row so far (-1: none)', 'n'),
}

/** The labels by row `[n]`: each cluster numbered unless a cluster inside it already is. */
function labelsOf(o: OpticsOrdering, clusters: readonly (readonly number[])[]): Tensor {
  const n = o.reachability.length
  const m = o.ordering.length
  const unlabelled = full([n], -1, { dtype: 'int32' }) as Tensor
  if (clusters.length === 0) return unlabelled
  let byPosition = full([m], -1, { dtype: 'int32' }) as Tensor
  let label = 0
  for (const [first, last] of clusters as readonly (readonly [number, number])[]) {
    const span = arange(first, last + 1, 1, { dtype: 'int32' })
    const size = last + 1 - first
    if (item(max(take(byPosition, span, 0))) !== -1) continue
    byPosition = scatter(byPosition, reshape(span, [size, 1]), full([size], label++, { dtype: 'int32' })) as Tensor
  }
  return scatter(unlabelled, reshape(asTensor(o.ordering, 'int32'), [m, 1]), byPosition) as Tensor
}

/**
 * The xi extraction as a traced {@link Algorithm}: the scan of the reachability plot, one steep area per step. A steep
 * fall is kept as the possible start of a cluster; a steep rise closes clusters against every start still open.
 *
 * @param o - The ordering ({@link opticsOrdering}).
 * @param options - `xi`, the smallest area and cluster sizes, and the predecessor correction.
 * @returns The algorithm; as many steps as there are steep areas.
 * @index algorithm The xi scan of a reachability plot, one steep area per step.
 * @example
 * ```ts
 * import { opticsOrdering, opticsXiAlgorithm } from 'omai-engine/cluster'
 * import { runAlgorithm } from 'omai-engine/trace'
 * const o = opticsOrdering([[0], [0.1], [0.2], [0.3], [5], [5.1], [5.2], [5.3]], { minSamples: 2 })
 * const out = runAlgorithm(opticsXiAlgorithm(o, { minSamples: 2, xi: 0.5 }), { maxSteps: 9 })
 * out.state.steepAreas.map((a) => a.direction) // => ['down', 'up', 'down', 'up']
 * ```
 */
export function opticsXiAlgorithm(o: OpticsOrdering, options: XiOptions = {}): Algorithm<XiState, keyof XiChannels> {
  const xi = options.xi ?? 0.05
  const minSamples = options.minSamples ?? 5
  const minClusterSize = options.minClusterSize ?? minSamples
  const correct = options.predecessorCorrection ?? true
  if (!(xi > 0 && xi < 1)) throw new OmaiError('value', `opticsXi: xi must be in (0, 1), got ${xi}`)
  const ordered = o.ordering
  const m = ordered.length
  const n = o.reachability.length
  // The plot, with a wall after the last point so that a cluster may run to the end.
  const along = take(asTensor(o.reachability, 'float64'), asTensor(ordered, 'int32'), 0)
  const plot = concat([along, full([1], Number.POSITIVE_INFINITY)], 0)
  const keep = 1 - xi
  const ratio = div(slice(plot, [0], [m]), slice(plot, [1], [m + 1]))
  // The scan walks the plot position by position, so it reads plain values.
  const r = toFlat(plot)
  const at = (i: number): number => r[i] as number
  const flags = (of: Value): boolean[] => toFlat(of).map(Boolean)
  const steepUp = flags(lessEqual(ratio, keep))
  const steepDown = flags(greaterEqual(ratio, 1 / keep))
  const down = flags(greater(ratio, 1))
  const up = flags(less(ratio, 1))
  const nextSteep = (from: number): number => {
    for (let i = from; i < m; i++) if (steepUp[i] || steepDown[i]) return i
    return -1
  }

  /** The clusters that the steep rise from `start` to `end` closes, the smaller ones first. */
  const closedBy = (open: readonly OpenDownArea[], start: number, end: number): number[][] => {
    const found: number[][] = []
    for (const area of open) {
      let first: number = area.start
      let last: number = end
      if (at(last + 1) * keep < area.mib) continue
      const top = at(area.start)
      if (top * keep >= at(last + 1)) {
        while (at(first + 1) > at(last + 1) && first < area.end) first++
      } else if (at(last + 1) * keep >= top) {
        while (at(last - 1) > top && last > start) last--
      }
      if (correct) {
        let kept = false
        while (first < last && !kept) {
          if (at(first) > at(last)) kept = true
          else {
            const from = o.predecessor[ordered[last] as number]
            for (let i = first; i < last; i++) if (from === ordered[i]) kept = true
            if (!kept) last--
          }
        }
        if (!kept) continue
      }
      if (last - first + 1 < minClusterSize || first > area.end || last < start) continue
      found.push([first, last])
    }
    return found.reverse()
  }

  const step = (s: XiState): XiState => {
    const steep = nextSteep(s.position)
    if (steep < 0) return { ...s, position: m }
    let mib = s.mib
    for (let i = s.position; i <= steep; i++) mib = Math.max(mib, at(i))
    const open =
      mib === Number.POSITIVE_INFINITY
        ? []
        : s.open.filter((a) => mib <= at(a.start) * keep).map((a) => ({ ...a, mib: Math.max(a.mib, mib) }))
    const direction = steepDown[steep] ? 'down' : 'up'
    const end =
      direction === 'down' ? extend(steepDown, up, steep, minSamples) : extend(steepUp, down, steep, minSamples)
    return {
      position: end + 1,
      mib: at(end + 1),
      open: direction === 'down' ? [...open, { start: steep, end, mib: 0 }] : open,
      steepAreas: [...s.steepAreas, { direction, start: steep, end }],
      clusters: direction === 'down' ? s.clusters : [...s.clusters, ...closedBy(open, steep, end)],
    }
  }

  return {
    name: 'optics-xi',
    config: { xi, minSamples, minClusterSize, predecessorCorrection: correct, n },
    schema: channels({
      metrics: {
        position: { description: opticsXiChannels.position.description },
        open: { description: opticsXiChannels.open.description },
        clusters: { description: opticsXiChannels.clusters.description },
      },
      tensors: { labels: { role: 'state', description: opticsXiChannels.labels.description, shape: ['n'] } },
    }),
    init: () => ({ position: 0, mib: 0, open: [], steepAreas: [], clusters: [] }),
    step,
    done: (s) => (nextSteep(s.position) < 0 ? 'completed' : undefined),
    reason: (s, _t, status) => (status === 'completed' ? `${s.clusters.length} clusters in the plot` : undefined),
    observe: (s): ObservationOf<XiChannels> => ({
      metrics: { position: s.position, open: s.open.length, clusters: s.clusters.length },
      tensors: { labels: { role: 'state', value: labelsOf(o, s.clusters), shape: [n] } },
    }),
    serialise: (s) => stateToJson(s),
    deserialise: (j) => stateFromJson(j) as XiState,
  }
}

/**
 * Clusters of an OPTICS ordering by the xi method: {@link opticsXiAlgorithm} run to its end.
 *
 * @param o - The ordering ({@link opticsOrdering}); a part of one gives the clusters of the rows ordered so far.
 * @param options - `xi`, the smallest area and cluster sizes, and the predecessor correction.
 * @returns The labels, the cluster hierarchy and the steep areas.
 * @index function Cluster hierarchy of an OPTICS ordering by steep areas (xi).
 * @example
 * ```ts
 * import { opticsOrdering, opticsXi } from 'omai-engine/cluster'
 * const x = [[0], [0.1], [0.2], [0.3], [5], [5.1], [5.2], [5.3]]
 * opticsXi(opticsOrdering(x, { minSamples: 2 }), { minSamples: 2, xi: 0.5 }).labels // => [0, 0, 0, 0, 1, 1, 1, 1]
 * ```
 */
export function opticsXi(o: OpticsOrdering, options: XiOptions = {}): XiClusters {
  const { state } = runAlgorithm(opticsXiAlgorithm(o, options), { maxSteps: o.ordering.length + 1 })
  return {
    labels: toFlat(labelsOf(o, state.clusters)),
    clusters: state.clusters.map((c) => [...c]),
    steepAreas: [...state.steepAreas],
  }
}
