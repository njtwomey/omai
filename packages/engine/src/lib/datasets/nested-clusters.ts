/**
 * Clusters inside clusters, with the tree they came from: groups of points whose centres are the leaves of a random
 * binary tree (a coalescent), moved apart by a random walk along its branches, so that the squared distance between two
 * centres is on average proportional to the height at which their branches meet. The tree, the height of every merge
 * and the cut of the tree at any height are the truth a hierarchical clustering and its dendrogram are judged by.
 */

import {
  type ClassificationData,
  type DatasetGenerator,
  type NoTruthFields,
  type Truth,
  xyClasses,
} from '../data/index.ts'
import { foldIn, type Key, normal, permutation, uniform } from '../random/index.ts'
import { dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  argmax,
  cast,
  cumsum,
  div,
  equal,
  eye,
  floor,
  lessEqual,
  matmul,
  mul,
  reshape,
  sliceAxis,
  stack,
  sub,
  type Tensor,
  take,
  tensor,
  toFlat,
  transpose,
  type Value,
  zeros,
} from '../tensor/index.ts'
import { stamp } from './_util.ts'

/** One merge of the tree, in the layout of a linkage matrix: the two children, the height and the size of the merged group. */
export type MergeRow = readonly [left: number, right: number, height: number, size: number]

/**
 * A random binary tree over `leaves` leaves by the coalescent: lineages merge in random pairs, the time to the next
 * merge among `m` lineages exponential with rate `m (m - 1) / 2`, the times scaled so that the last merge is at `height`.
 * Leaves are `0..leaves-1` and the merge `i` makes the node `leaves + i`.
 */
function coalescent(key: Key, leaves: number, height: number): MergeRow[] {
  const u = toFlat(uniform(key, [3 * (leaves - 1)]))
  const active = [...toFlat(arange(leaves))]
  const sizes = new Map<number, number>(active.map((i) => [i, 1]))
  const rows: [number, number, number, number][] = []
  let time = 0
  for (let i = 0; i < leaves - 1; i++) {
    const m = active.length
    const a = active.splice(Math.floor((u[3 * i] ?? 0) * m), 1)[0] ?? 0
    const b = active.splice(Math.floor((u[3 * i + 1] ?? 0) * (m - 1)), 1)[0] ?? 0
    time += -Math.log(1 - (u[3 * i + 2] ?? 0)) / ((m * (m - 1)) / 2)
    const size = (sizes.get(a) ?? 1) + (sizes.get(b) ?? 1)
    sizes.set(leaves + i, size)
    rows.push([a, b, time, size])
    active.push(leaves + i)
  }
  const last = rows[rows.length - 1]?.[2] ?? 1
  return rows.map(([a, b, t, s]) => [a, b, (t * height) / last, s])
}

/** The truth of {@link nestedClusters}. */
export type NestedClustersTruth = Truth<
  NoTruthFields,
  {
    readonly merges: Tensor<'float64'>
    readonly cophenetic: Tensor
    readonly centres: Tensor
    readonly height: number
    readonly labelsAt: (cut: number) => Tensor<'int32'>
  }
>

/**
 * Groups of points on a random tree: `groups` leaves of a coalescent tree whose root is at `height`, each leaf a centre
 * reached from the root by a Gaussian random walk of variance one per unit of height along every branch (in `dim`
 * dimensions), and `perGroup` points around each centre with standard deviation `spread`, in random order. Two centres
 * whose branches meet at height `h` are at squared distance `2 dim h` on average. The labels are the groups. The truth has the tree as a linkage matrix (`merges`, rows left, right, height,
 * size, with the leaves `0..groups-1` and the merge `i` the node `groups + i`), the `cophenetic` heights between
 * groups, the `centres`, and `labelsAt(h)`: the labels of the points when the tree is cut at height `h` (groups that
 * have merged by then share a label).
 *
 * @index dataset Groups of points on a random tree, with its merge heights and cuts as truth.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { nestedClusters } from 'omai-engine/datasets'
 * generate(nestedClusters, { knobs: { perGroup: 10, groups: 4 } }).data.x.shape // => [40, 5]
 * ```
 */
export const nestedClusters: DatasetGenerator<ClassificationData, NestedClustersTruth> = {
  name: 'nestedClusters',
  kind: 'classification',
  description: 'Groups of points whose centres sit on a random binary tree, the merge heights and cuts as truth.',
  knobs: dict({
    perGroup: int(1, 10_000, {
      label: 'points per group',
      description: 'The number of points around each centre.',
      default: 40,
    }),
    groups: int(2, 64, { label: 'groups', description: 'The number of leaves of the tree.', default: 8 }),
    dim: int(1, 50, { label: 'dimensions', description: 'The number of features.', default: 5 }),
    height: real(0.01, 1000, {
      label: 'root height',
      description:
        'The height of the last merge; squared distances between centres are 2 times dimensions times height.',
      default: 4,
    }),
    spread: real(0.001, 100, {
      label: 'spread',
      description: 'The standard deviation of the points around their centre.',
      default: 0.5,
    }),
  }),
  generate: (k, knobs) => {
    const g = knobs['groups'] as number
    const n = g * (knobs['perGroup'] as number)
    const d = knobs['dim'] as number
    const root = knobs['height'] as number
    const spread = knobs['spread'] as number
    const merges = coalescent(foldIn(k, 0), g, root)
    // Which leaves lie under each node (a column of ones), and the height of each node.
    const members = new Map<number, Value>(
      [...toFlat(arange(g))].map((j) => [j, sliceAxis(eye(g), 1, j, j + 1)] as [number, Value]),
    )
    const heightOf = new Map<number, number>([...toFlat(arange(g))].map((j) => [j, 0] as [number, number]))
    let cophenetic: Value = zeros([g, g])
    for (const [i, [a, b, h]] of merges.entries()) {
      const left = members.get(a) as Value
      const right = members.get(b) as Value
      const across = add(matmul(left, transpose(right)), matmul(right, transpose(left)))
      cophenetic = add(cophenetic, mul(across, h))
      members.set(g + i, add(left, right))
      heightOf.set(g + i, h)
    }
    // From the root outwards, each node's centre is its parent's plus a step of variance equal to the branch length.
    const steps = normal(foldIn(k, 1), [2 * g - 2, d])
    const position = new Map<number, Value>([[2 * g - 2, zeros([d])]])
    for (const [i, [a, b, h]] of [...merges.entries()].reverse()) {
      for (const child of [a, b]) {
        const z = reshape(sliceAxis(steps, 0, child, child + 1), [d])
        const branch = h - (heightOf.get(child) ?? 0)
        position.set(child, add(position.get(g + i) as Value, mul(z, Math.sqrt(branch))))
      }
    }
    const centres = stack(
      [...toFlat(arange(g))].map((j) => position.get(j) as Value),
      0,
    ) as Tensor
    const group = cast(floor(div(arange(n), knobs['perGroup'] as number)), 'int32')
    const order = permutation(foldIn(k, 2), n)
    const assigned = take(group, order) as Tensor<'int32'>
    const x = add(take(centres, assigned), mul(normal(foldIn(k, 3), [n, d]), spread)) as Tensor
    const heights = tensor(merges.map((row) => [...row]))
    // Cutting the tree: a group joins the lowest-numbered group within the cut height of it, and the groups kept are renumbered.
    const labelsAt = (cut: number): Tensor<'int32'> => {
      const first = argmax(cast(lessEqual(cophenetic, cut), 'int32'), 1)
      const kept = cast(equal(first, arange(g)), 'int32')
      const rank = sub(cumsum(kept), 1)
      return take(take(rank, cast(first, 'int32')), assigned) as Tensor<'int32'>
    }
    return {
      data: xyClasses(x, assigned, {
        ...stamp('nestedClusters', nestedClusters.description, knobs),
        classes: [...toFlat(arange(g))].map((j) => `group${j}`),
        featureNames: [...toFlat(arange(d))].map((j) => `x${j}`),
      }),
      truth: {
        clusters: assigned,
        extra: { merges: heights, cophenetic: cophenetic as Tensor, centres, height: root, labelsAt },
      },
    }
  },
}
