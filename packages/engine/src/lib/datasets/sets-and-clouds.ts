/**
 * Data whose rows are sets or point clouds, for models that must not care about order: sets of numbers with a target
 * that is a known function of the set (`numberSets`: sum, mean, maximum, range, size, median or the number of distinct
 * values, with sets of different sizes padded by NaN), and 2-D point clouds sampled from the outline of a shape under a
 * random rotation, scale and shift (`shapeClouds`). The truth has the exact target function, so permutation-invariant
 * architectures (deep sets, attention without positions, point networks) can be checked against it.
 */

import { OmaiError } from '../base/index.ts'
import {
  type ClassificationData,
  type DatasetGenerator,
  type RegressionData,
  type Truth,
  xy,
  xyClasses,
} from '../data/index.ts'
import { foldIn, normal, permutation, randint, uniform } from '../random/index.ts'
import { bool, choice, dict, int, real } from '../space/index.ts'
import {
  add,
  arange,
  cast,
  concat,
  cos,
  floor,
  less,
  mul,
  repeat,
  reshape,
  sin,
  sliceAxis,
  sub,
  type Tensor,
  take,
  tensor,
  toArray,
  toFlat,
  type Value,
  where,
  zeros,
} from '../tensor/index.ts'
import { evenSplit, numbered, stamp, vector } from './_util.ts'

/** The functions of a set that `numberSets` can ask for. */
export type SetTarget = 'sum' | 'mean' | 'max' | 'range' | 'size' | 'median' | 'distinct'

/** The target of one set (its numbers, without padding). */
function setTarget(target: SetTarget, values: readonly number[]): number {
  const total = values.reduce((a, b) => a + b, 0)
  const sorted = [...values].sort((a, b) => a - b)
  switch (target) {
    case 'sum':
      return total
    case 'mean':
      return total / values.length
    case 'max':
      return sorted[sorted.length - 1] ?? 0
    case 'range':
      return (sorted[sorted.length - 1] ?? 0) - (sorted[0] ?? 0)
    case 'size':
      return values.length
    case 'median': {
      const m = Math.floor(sorted.length / 2)
      return sorted.length % 2 === 1 ? (sorted[m] ?? 0) : ((sorted[m - 1] ?? 0) + (sorted[m] ?? 0)) / 2
    }
    case 'distinct':
      return new Set(values).size
  }
}

/** The truth of {@link numberSets}. */
export type NumberSetsTruth = Truth<
  {
    readonly sizes: Tensor<'int32'>
    readonly mask: Tensor
  },
  {
    readonly target: SetTarget
    readonly permutationInvariant: boolean
  }
>

/**
 * Sets of numbers with a target that is a function of the set: each row is a set of between `minSize` and `maxSize`
 * numbers (normal draws, or the digits 0 to 9), padded on the right with NaN to `maxSize` columns, and the target is
 * its sum, mean, maximum, range, size, median or number of distinct values, plus optional noise. The order of the
 * numbers carries no information. The truth has the target function as the regression function (it reads rows with
 * NaN padding and gives the same value for any permutation of a set), the set sizes and the padding mask.
 *
 * @index dataset Sets of numbers with a known permutation-invariant target.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { numberSets } from 'omai-engine/datasets'
 * generate(numberSets, { knobs: { n: 10, maxSize: 6 } }).data.x.shape // => [10, 6]
 * ```
 */
export const numberSets: DatasetGenerator<RegressionData, NumberSetsTruth> = {
  name: 'numberSets',
  kind: 'regression',
  description: 'Sets of numbers of different sizes (padded with NaN) and a target that is a function of the set.',
  knobs: dict({
    n: int(1, 1_000_000, { default: 500, label: 'sets', description: 'The number of sets.' }),
    minSize: int(1, 100, { default: 2, label: 'smallest set', description: 'The fewest numbers in a set.' }),
    maxSize: int(1, 100, {
      default: 10,
      label: 'largest set',
      description: 'The most numbers in a set (the columns).',
    }),
    target: choice(['sum', 'mean', 'max', 'range', 'size', 'median', 'distinct'], {
      default: 'sum',
      label: 'target',
      description: 'The function of the set to predict.',
    }),
    digits: bool({ default: false, label: 'digits', description: 'Draw the digits 0 to 9 instead of normal numbers.' }),
    noise: real(0, 10, {
      default: 0,
      label: 'noise',
      description: 'The standard deviation of noise added to the target.',
    }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const lo = knobs['minSize'] as number
    const hi = Math.max(lo, knobs['maxSize'] as number)
    const target = knobs['target'] as SetTarget
    const noise = knobs['noise'] as number
    const sizes = randint(foldIn(k, 0), [n], lo, hi + 1)
    const raw =
      knobs['digits'] === true ? (randint(foldIn(k, 1), [n, hi], 0, 10) as Tensor) : normal(foldIn(k, 1), [n, hi])
    const mask = less(reshape(arange(hi), [1, hi]), reshape(sizes, [n, 1]))
    const x = where(mask, raw, Number.NaN) as Tensor
    const f = (rows: Value): Value =>
      vector(
        (toArray(rows) as number[][]).map((row) =>
          setTarget(
            target,
            row.filter((v) => !Number.isNaN(v)),
          ),
        ),
      )
    const clean = f(x) as Tensor
    const y = add(clean, mul(normal(foldIn(k, 2), [n]), noise)) as Tensor
    return {
      data: xy(x, y, {
        ...stamp('numberSets', numberSets.description, knobs),
        featureNames: numbered('e', hi),
      }),
      truth: {
        regressionFunction: f,
        noiseScale: noise,
        bayesError: noise * noise,
        latents: { sizes, mask: where(mask, 1, 0) as Tensor },
        extra: { target, permutationInvariant: true },
      },
    }
  },
}

/** The outlines of the shapes of {@link shapeClouds}, as equal-length segments (the circle is special). */
const OUTLINES: Readonly<Record<string, readonly (readonly [number, number, number, number])[]>> = {
  square: [
    [-1, -1, 1, -1],
    [1, -1, 1, 1],
    [1, 1, -1, 1],
    [-1, 1, -1, -1],
  ],
  triangle: [
    [0, 1, -Math.sqrt(3) / 2, -0.5],
    [-Math.sqrt(3) / 2, -0.5, Math.sqrt(3) / 2, -0.5],
    [Math.sqrt(3) / 2, -0.5, 0, 1],
  ],
  cross: [
    [0, 0, 1, 0],
    [0, 0, -1, 0],
    [0, 0, 0, 1],
    [0, 0, 0, -1],
  ],
  line: [[-1, 0, 1, 0]],
}

/** The shapes `shapeClouds` draws, in the order the classes take them. */
export const CLOUD_SHAPES: readonly string[] = ['circle', 'square', 'triangle', 'cross', 'line']

/** `m` points on the canonical outline of a shape, evenly distributed by length, as `[m, 2]`. */
function outlinePoints(shape: string, u: Tensor): Tensor {
  if (shape === 'circle') {
    const angle = mul(u, 2 * Math.PI)
    return concat([reshape(cos(angle), [-1, 1]), reshape(sin(angle), [-1, 1])], 1) as Tensor
  }
  const segments = OUTLINES[shape]
  if (segments === undefined) throw new OmaiError('value', `shapeClouds: unknown shape ${shape}`)
  const count = segments.length
  const from = segments.map(([x0, y0]) => [x0, y0])
  const to = segments.map(([, , x1, y1]) => [x1, y1])
  const scaled = mul(u, count)
  const index = floor(scaled)
  const along = reshape(sub(scaled, index), [-1, 1])
  const a = take(tensor(from), index, 0)
  const b = take(tensor(to), index, 0)
  return add(a, mul(along, sub(b, a))) as Tensor
}

/** The truth of {@link shapeClouds}. */
export type ShapeCloudsTruth = Truth<
  {
    readonly angle: Tensor
    readonly scale: Tensor
    readonly shift: Tensor
  },
  {
    readonly shapes: string[]
    readonly points: number
    readonly permutationInvariant: boolean
  }
>

/**
 * Point clouds of the outline of a shape (circle, square, triangle, cross or line), the class being the shape: each
 * cloud has `points` points spread along the outline, turned by a random angle (when `rotate`), scaled by 0.7 to 1.3,
 * moved by up to 0.3 and jittered by Gaussian `noise`, and listed in random order (the row is `x0, y0, x1, y1, ...`),
 * so the class is a function of the set of points. The truth has each cloud's angle, scale and shift, with which the
 * canonical outline is recovered, so a model can be judged on whether it learns the shape and not the pose.
 *
 * @index dataset Point clouds of shape outlines under random rotation, scale and shift.
 * @example
 * ```ts
 * import { generate } from 'omai-engine/data'
 * import { shapeClouds } from 'omai-engine/datasets'
 * generate(shapeClouds, { knobs: { n: 10, points: 8 } }).data.x.shape // => [10, 16]
 * ```
 */
export const shapeClouds: DatasetGenerator<ClassificationData, ShapeCloudsTruth> = {
  name: 'shapeClouds',
  kind: 'classification',
  description: 'Point clouds sampled from the outline of a shape under a random rotation, scale and shift.',
  knobs: dict({
    n: int(1, 100_000, { default: 300, label: 'clouds', description: 'The number of point clouds.' }),
    points: int(3, 1000, { default: 32, label: 'points', description: 'The points in each cloud.' }),
    classes: int(2, 5, {
      default: 3,
      label: 'shapes',
      description: 'How many shapes (circle, square, triangle, cross, line, in this order).',
    }),
    noise: real(0, 1, {
      default: 0.02,
      label: 'noise',
      description: 'The standard deviation of the jitter of each point.',
    }),
    rotate: bool({ default: true, label: 'rotate', description: 'Turn each cloud by a random angle.' }),
  }),
  generate: (k, knobs) => {
    const n = knobs['n'] as number
    const p = knobs['points'] as number
    const c = knobs['classes'] as number
    const noise = knobs['noise'] as number
    const counts = evenSplit(n, c)
    const blocks = counts.map((m, j) =>
      reshape(outlinePoints(CLOUD_SHAPES[j] as string, uniform(foldIn(foldIn(k, 0), j), [m * p]) as Tensor), [m, p, 2]),
    )
    const canonical = concat(blocks as Tensor[], 0)
    const sorted = cast(repeat(arange(c), counts), 'int32') as Tensor<'int32'>
    const angle = knobs['rotate'] === true ? mul(uniform(foldIn(k, 1), [n]), 2 * Math.PI) : zeros([n])
    const scale = uniform(foldIn(k, 2), [n], { low: 0.7, high: 1.3 })
    const shift = uniform(foldIn(k, 3), [n, 2], { low: -0.3, high: 0.3 })
    const column = (t: Value, j: number): Value => reshape(sliceAxis(t, 2, j, j + 1), [n, p])
    const s = reshape(scale, [n, 1])
    const cs = reshape(cos(angle), [n, 1])
    const sn = reshape(sin(angle), [n, 1])
    const u = column(canonical, 0)
    const v = column(canonical, 1)
    const px = add(mul(s, sub(mul(cs, u), mul(sn, v))), sliceAxis(shift, 1, 0, 1))
    const py = add(mul(s, add(mul(sn, u), mul(cs, v))), sliceAxis(shift, 1, 1, 2))
    const jitter = mul(normal(foldIn(k, 4), [n, p, 2]), noise)
    const cloud = add(concat([reshape(px, [n, p, 1]), reshape(py, [n, p, 1])], 2), jitter)
    // The clouds are shuffled, so the classes are not in blocks; the points of a cloud are already in random order.
    const rows = permutation(foldIn(k, 5), n)
    const x = reshape(take(cloud, rows, 0), [n, 2 * p]) as Tensor
    return {
      data: xyClasses(x, take(sorted, rows) as Tensor<'int32'>, {
        ...stamp('shapeClouds', shapeClouds.description, knobs),
        featureNames: toFlat(arange(p)).flatMap((i) => [`x${i}`, `y${i}`]),
        classes: CLOUD_SHAPES.slice(0, c),
      }),
      truth: {
        latents: {
          angle: take(angle, rows) as Tensor,
          scale: take(scale as Tensor, rows) as Tensor,
          shift: take(shift as Tensor, rows, 0) as Tensor,
        },
        extra: { shapes: CLOUD_SHAPES.slice(0, c), points: p, permutationInvariant: true },
      },
    }
  },
}
