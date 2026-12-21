/**
 * Classification tasks built around one idea each, with the exact posterior in the truth: a threshold on a line (for
 * learning theory: the version space, the true error of any threshold), points that are feasible or not under known
 * constraints (for safe sets and constrained search), and two views of the same class that are independent given the
 * class (for co-training and multi-view learning, with the posterior of each view and of both).
 */

import {
  bayesErrorEstimate,
  type ClassificationData,
  type DatasetGenerator,
  type NoTruthFields,
  type Truth,
  xyClasses,
} from '../data/index.ts'
import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import { choice, dict, int, real } from '../space/index.ts'
import {
  add,
  concat,
  div,
  floor,
  greater,
  less,
  matmul,
  min,
  mul,
  reshape,
  sliceAxis,
  softmax,
  sqrt,
  square,
  stack,
  sub,
  sum,
  type Tensor,
  take,
  toFlat,
  transpose,
  type Value,
  where,
} from '../tensor/index.ts'
import { labels, numbered, stamp } from './_util.ts'

/** The posterior of a two-class problem from the probability of class 1 at each row, as `[n, 2]`. */
function twoClass(p1: Value): Value {
  const flat = reshape(p1, [-1])
  return stack([sub(1, flat), flat], 1)
}

/** The truth of {@link lineThresholdProblem}. */
export type LineThresholdProblemTruth = Truth<
  {
    readonly clean: Tensor<'int32'>
    readonly threshold: number
  },
  {
    readonly threshold: number
    readonly margin: number
    readonly flip: number
    readonly versionSpace?: number[]
    readonly trueError: (h: number) => number
  }
>

/**
 * Points on a line labelled by a threshold, the textbook learning problem of PAC theory: `x` is uniform on [0, 1]
 * outside a gap of width `margin` around `threshold`, the label is 1 above the threshold, and with probability `flip` it
 * is flipped. Without flips the problem is realisable and the thresholds that classify every training point correctly
 * form an interval, the version space, which holds the true threshold and shrinks as points come in. The truth has the
 * exact posterior (`1 - flip` above the threshold, `flip` below), the Bayes error (`flip`), the clean labels, the
 * version space (when `flip` is 0) and the true error of any threshold `h`, `flip + (1 - 2 flip) P(h and the threshold
 * disagree)`.
 *
 * @index dataset Points on a line labelled by a threshold, with the version space and true errors.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { lineThresholdProblem } from 'omai-engine/datasets'
 * generate(lineThresholdProblem, { knobs: { n: 20 } }).data.x.shape // => [20, 1]
 * ```
 */
export const lineThresholdProblem: DatasetGenerator<ClassificationData, LineThresholdProblemTruth> = {
  name: 'lineThresholdProblem',
  kind: 'classification',
  description: 'Points on a line labelled 1 above a hidden threshold, with optional margin and label flips.',
  knobs: dict({
    n: int(2, 1_000_000, { default: 30, label: 'samples', description: 'The number of points.' }),
    threshold: real(0.2, 0.8, { default: 0.4, label: 'threshold', description: 'The hidden threshold on [0, 1].' }),
    margin: real(0, 0.3, {
      default: 0,
      label: 'margin',
      description: 'The width of the gap around the threshold with no points.',
    }),
    flip: real(0, 0.45, { default: 0, label: 'label flips', description: 'The chance that a label is the wrong one.' }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const t = knobs['threshold'] as number
    const margin = knobs['margin'] as number
    const flip = knobs['flip'] as number
    const low = t - margin / 2
    const place = (u: Value): Value => where(less(u, low), u, add(u, margin))
    const x = reshape(place(uniform(foldIn(k, 0), [n], { low: 0, high: 1 - margin })), [n, 1])
    const clean = where(greater(x, t), 1, 0)
    const flipped = less(uniform(foldIn(k, 1), [n, 1]), flip)
    const y = reshape(where(flipped, sub(1, clean), clean), [n])
    const rows = toFlat(x)
    const cleanLabels = toFlat(clean)
    const below = rows.filter((_, i) => cleanLabels[i] === 0)
    const above = rows.filter((_, i) => cleanLabels[i] === 1)
    const noiseFree = flip === 0
    const version = noiseFree
      ? [below.length === 0 ? 0 : Math.max(...below), above.length === 0 ? 1 : Math.min(...above)]
      : undefined
    // The share of the support (the unit interval minus the gap) between two thresholds.
    const mass = (a: number, b: number): number => {
      const [lo, hi] = a < b ? [a, b] : [b, a]
      const gap = Math.max(0, Math.min(hi, t + margin / 2) - Math.max(lo, low))
      return (hi - lo - gap) / (1 - margin)
    }
    return {
      data: xyClasses(x, labels(toFlat(y)), {
        ...stamp('lineThresholdProblem', lineThresholdProblem.description, knobs),
        featureNames: ['x'],
      }),
      truth: {
        posterior: (v) => twoClass(where(greater(v, t), 1 - flip, flip)),
        bayesError: flip,
        relevantFeatures: [0],
        latents: { clean: labels(cleanLabels), threshold: t },
        extra: {
          threshold: t,
          margin,
          flip,
          ...(version === undefined ? {} : { versionSpace: version }),
          trueError: (h: number): number => flip + (1 - 2 * flip) * mass(h, t),
        },
      },
    }
  },
}

/** The shapes of feasible region of {@link feasibilityTask}. */
export type FeasibleShape = 'polytope' | 'ball' | 'ring'

/** The truth of {@link feasibilityTask}. */
export type FeasibilityTaskTruth = Truth<
  {
    readonly slack: Value
  },
  {
    readonly shape: FeasibleShape
    readonly radius: number
    readonly feasible: (x: Value) => Value
    readonly slack: (x: Value) => Value
    readonly feasibleShare: () => number
    readonly normals?: Tensor
  }
>

/**
 * Points in the box `[-1, 1]^d` labelled feasible (1) or not (0) under known constraints: a polytope (`constraints`
 * half-spaces tangent to the ball of radius `radius`, so a polygon around it), a ball, or a ring (between half the
 * radius and the radius, which is not convex and not connected through the middle). It is the data of safe-set
 * learning and constrained optimisation: the boundary is sharp, so the posterior is 0 or 1 and the Bayes error 0. The
 * truth has the labels' rule (`feasible`), the signed distance-like `slack` (positive inside), the normals of a
 * polytope, and the share of the box that is feasible.
 *
 * @index dataset Feasible and infeasible points under known constraints, with the exact rule and slack.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { feasibilityTask } from 'omai-engine/datasets'
 * generate(feasibilityTask, { knobs: { n: 20, shape: 'ball' } }).data.x.shape // => [20, 2]
 * ```
 */
export const feasibilityTask: DatasetGenerator<ClassificationData, FeasibilityTaskTruth> = {
  name: 'feasibilityTask',
  kind: 'classification',
  description: 'Points in a box labelled feasible or infeasible under known constraints (polytope, ball or ring).',
  knobs: dict({
    n: int(2, 1_000_000, { default: 300, label: 'samples', description: 'The number of points.' }),
    dimensions: int(1, 20, { default: 2, label: 'dimensions', description: 'The dimension of the box.' }),
    shape: choice(['polytope', 'ball', 'ring'], {
      default: 'polytope',
      label: 'feasible region',
      description: 'A polygon of tangent constraints, a ball, or a ring.',
    }),
    constraints: int(1, 20, { default: 5, label: 'constraints', description: 'The half-spaces of the polytope.' }),
    radius: real(0.1, 1.5, { default: 0.7, label: 'radius', description: 'The size of the feasible region.' }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const d = knobs['dimensions'] as number
    const shape = knobs['shape'] as FeasibleShape
    const m = knobs['constraints'] as number
    const r = knobs['radius'] as number
    const raw = normal(foldIn(k, 1), [m, d])
    const normals = div(raw, reshape(sqrt(sum(square(raw), 1)), [m, 1])) as Tensor
    const norm = (x: Value): Value => sqrt(sum(square(x), 1))
    const slack = (x: Value): Value => {
      if (shape === 'ball') return sub(r, norm(x))
      if (shape === 'ring') return min(stack([sub(norm(x), r / 2), sub(r, norm(x))], 1), 1)
      return min(sub(r, matmul(x, transpose(normals))), 1)
    }
    const feasible = (x: Value): Value => where(greater(slack(x), 0), 1, 0)
    const x = uniform(foldIn(k, 0), [n, d], { low: -1, high: 1 }) as Tensor
    const y = labels(toFlat(feasible(x)))
    let share: number | undefined
    const feasibleShare = (): number => {
      if (share !== undefined) return share
      const probe = uniform(foldIn(k, 2), [20_000, d], { low: -1, high: 1 })
      share = toFlat(feasible(probe)).reduce((a, b) => a + b, 0) / 20_000
      return share
    }
    return {
      data: xyClasses(x, y, {
        ...stamp('feasibilityTask', feasibilityTask.description, knobs),
        featureNames: numbered('x', d),
      }),
      truth: {
        posterior: (v) => twoClass(feasible(v)),
        bayesError: 0,
        latents: { slack: slack(x) },
        extra: { shape, radius: r, feasible, slack, feasibleShare, ...(shape === 'polytope' ? { normals } : {}) },
      },
    }
  },
}

/** The truth of {@link twoViewClasses}. */
export type TwoViewClassesTruth = Truth<
  NoTruthFields,
  {
    readonly views: number[][]
    readonly means: Tensor[]
    readonly viewPosteriors: ((x: Value) => Value)[]
    readonly viewBayesErrors: number[]
  }
>

/**
 * Two views of the same class that are independent given the class: each view is a Gaussian blob around one mean per
 * class, in its own number of dimensions and its own separation, and the views are stacked as columns (view 1 first).
 * It is the setting of co-training and multi-view learning: each view alone predicts the class, the views carry
 * different information, and since they are independent given the class the joint posterior is the product of the
 * views' likelihoods. The truth has the joint posterior, each view's posterior (`extra.viewPosteriors`, taking the full
 * rows) and the Bayes errors of each, estimated on 20000 fresh draws.
 *
 * @index dataset Two views independent given the class, with each view's posterior and the joint.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { twoViewClasses } from 'omai-engine/datasets'
 * generate(twoViewClasses, { knobs: { n: 20, dims1: 2, dims2: 3 } }).data.x.shape // => [20, 5]
 * ```
 */
export const twoViewClasses: DatasetGenerator<ClassificationData, TwoViewClassesTruth> = {
  name: 'twoViewClasses',
  kind: 'classification',
  description: 'Rows made of two views, each a Gaussian blob per class, independent of each other given the class.',
  knobs: dict({
    n: int(2, 1_000_000, { default: 300, label: 'samples', description: 'The number of rows.' }),
    classes: int(2, 20, { default: 2, label: 'classes', description: 'The number of classes.' }),
    dims1: int(1, 50, { default: 2, label: 'view 1 dimensions', description: 'The columns of the first view.' }),
    dims2: int(1, 50, { default: 2, label: 'view 2 dimensions', description: 'The columns of the second view.' }),
    separation1: real(0, 10, {
      default: 2,
      label: 'view 1 separation',
      description: 'The spread of the class means in the first view.',
    }),
    separation2: real(0, 10, {
      default: 2,
      label: 'view 2 separation',
      description: 'The spread of the class means in the second view.',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const c = knobs['classes'] as number
    const dims = [knobs['dims1'] as number, knobs['dims2'] as number]
    const seps = [knobs['separation1'] as number, knobs['separation2'] as number]
    const means = dims.map((d, v) => mul(normal(foldIn(k, 10 + v), [c, d]), seps[v] ?? 1) as Tensor)
    const loglik = (x: Value, v: number): Value => {
      const d = dims[v] ?? 1
      const start = v === 0 ? 0 : (dims[0] ?? 0)
      const view = reshape(sliceAxis(x, 1, start, start + d), [x.shape[0] ?? 0, 1, d])
      const diff = sub(view, reshape(means[v] as Tensor, [1, c, d]))
      return mul(sum(square(diff), 2), -0.5)
    }
    const posterior = (x: Value): Value => softmax(add(loglik(x, 0), loglik(x, 1)), 1)
    const viewPosterior =
      (v: number) =>
      (x: Value): Value =>
        softmax(loglik(x, v), 1)
    const draw = (key: Key, m: number): { x: Tensor; y: Tensor<'int32'> } => {
      const y = labels(toFlat(floor(mul(uniform(foldIn(key, 0), [m]), c))))
      const views = dims.map((d, v) => add(take(means[v] as Tensor, y, 0), normal(foldIn(key, 1 + v), [m, d])))
      return { x: concat(views as Tensor[], 1), y }
    }
    const sample = draw(foldIn(k, 0), n)
    const fresh = draw(foldIn(k, 9), 20_000).x
    return {
      data: xyClasses(sample.x, sample.y, {
        ...stamp('twoViewClasses', twoViewClasses.description, knobs),
        featureNames: [...numbered('a', dims[0] ?? 0), ...numbered('b', dims[1] ?? 0)],
      }),
      truth: {
        posterior,
        bayesError: bayesErrorEstimate(posterior, fresh).value,
        extra: {
          views: [
            [0, dims[0] ?? 0],
            [dims[0] ?? 0, (dims[0] ?? 0) + (dims[1] ?? 0)],
          ],
          means,
          viewPosteriors: [viewPosterior(0), viewPosterior(1)],
          viewBayesErrors: [0, 1].map((v) => bayesErrorEstimate(viewPosterior(v), fresh).value),
        },
      },
    }
  },
}
