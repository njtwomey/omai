/**
 * Reading the member fits of a cross-validation or a search: which rows each fold trained on (`foldMasks`), and one
 * recorded curve of every member as a tensor whose axes are named (`memberSeries`): the fold, the candidate or the
 * hyperparameters of a grid, then the step. A member records what its own estimator's `withObservables` switched on,
 * so a curve is there when the model asked for it. Curves of different lengths are padded with NaN, with each length
 * kept beside them.
 */

import { OmaiError } from '../../base/index.ts'
import { add, bincount, cast, mul, pad, reshape, stack, sub, type Tensor, tensor } from '../../tensor/index.ts'
import { metricSeries, type Run } from '../../trace/index.ts'
import type { Fold } from './splitters.ts'

/**
 * One recorded curve of every member fit, on named axes. Tensors have no axis names of their own: `axes` names the
 * axes of `values` in order (the last is `step`) and `coords` gives the value along each of the others.
 */
export interface MemberSeries {
  /** The values, `[...members, step]`: a member's curve from the start, padded with NaN to the longest. */
  readonly values: Tensor
  /** The step of each value (the member's own step: a minibatch or an epoch), NaN where `values` is padding. */
  readonly steps: Tensor
  /** How many values each member recorded, `[...members]` (int32). */
  readonly lengths: Tensor
  /** The names of the axes of `values`, the last `step`. */
  readonly axes: readonly string[]
  /** Along each axis but `step`, its values: the fold numbers, the candidates, or a hyperparameter's values. */
  readonly coords: Readonly<Record<string, readonly unknown[]>>
}

/**
 * Which rows each fold trained on: `[fold, row]`, 1 for a training row, 0 for a held-out row and -1 for a row the fold
 * did not use (a time-series or shuffle split leaves some out).
 *
 * @param folds - The folds.
 * @param rows - The number of rows of the data.
 * @returns The masks (int32).
 * @example
 * ```ts
 * import { foldMasks, kFold, splitIndices } from 'omai-engine/learn/model-selection'
 * import { key } from 'omai-engine/random'
 * import { toArray } from 'omai-engine/tensor'
 * toArray(foldMasks(splitIndices(kFold(2), { n: 4 }, key(0)), 4)) // => [[0, 0, 1, 1], [1, 1, 0, 0]]
 * ```
 */
export function foldMasks(folds: readonly Fold[], rows: number): Tensor {
  if (folds.length === 0) return cast(reshape(tensor([]), [0, rows]), 'int32') as Tensor
  // 2 * train + test - 1: 1 for a training row, 0 for a held-out row, -1 for neither.
  const masks = folds.map((f) => sub(add(mul(bincount(f.train, rows), 2), bincount(f.test, rows)), 1))
  return cast(stack(masks), 'int32') as Tensor
}

/**
 * The run a fitted model kept on its own tape, if it has one (every estimator of the library keeps one).
 *
 * @param fitted - A fitted model, or anything.
 * @returns Its run, or undefined.
 * @example
 * ```ts
 * import { runOfFitted } from 'omai-engine/learn/model-selection'
 * runOfFitted({ run: { schema: 'omai.run/1', events: [] } })?.events.length // => 0
 * runOfFitted({}) // => undefined
 * ```
 */
export function runOfFitted(fitted: unknown): Run | undefined {
  const run = (fitted as { readonly run?: Run } | undefined)?.run
  return run !== undefined && Array.isArray(run.events) ? run : undefined
}

/**
 * One recorded metric of every member, as a tensor on named axes: `[...sizes, step]`, NaN padded.
 *
 * @param runs - The members' runs, in row-major order over `sizes` (undefined for a member that did not fit).
 * @param path - The metric (a channel such as `train/loss` or `eval/loss`).
 * @param axes - The names of the leading axes, one per entry of `sizes`.
 * @param sizes - The lengths of the leading axes; their product is the number of runs.
 * @param coords - The values along each leading axis.
 * @returns The series.
 * @throws OmaiError with code `value` when no member recorded the path (its estimator did not switch it on).
 * @index function One recorded curve of every member fit, NaN padded, on named axes.
 * @example
 * ```ts
 * import { memberSeries } from 'omai-engine/learn/model-selection'
 * import { toArray } from 'omai-engine/tensor'
 * const run = (values: number[]) => ({ schema: 'omai.run/1' as const, events: values.map((value, step) => ({ type: 'metric' as const, runId: 'r', step, name: 'loss', value })) })
 * const s = memberSeries([run([3, 2, 1]), run([4, 3])], 'loss', ['fold'], [2], { fold: [0, 1] })
 * toArray(s.values) // => [[3, 2, 1], [4, 3, NaN]]
 * toArray(s.lengths) // => [3, 2]
 * s.axes // => ['fold', 'step']
 * ```
 */
export function memberSeries(
  runs: readonly (Run | undefined)[],
  path: string,
  axes: readonly string[],
  sizes: readonly number[],
  coords: Readonly<Record<string, readonly unknown[]>>,
): MemberSeries {
  const found = runs.map((r) => (r === undefined ? { steps: [], values: [] } : metricSeries(r, path)))
  const width = found.reduce((m, f) => Math.max(m, f.values.length), 0)
  if (width === 0)
    throw new OmaiError(
      'value',
      `no member recorded ${path}: a member records what its estimator switched on with withObservables ` +
        `(withObservables({ fit: { '${path}': true } })), and nothing when the composite was given members: 'off'`,
      { path },
    )
  const padded = (xs: readonly number[]): Tensor => pad(tensor([...xs]), [[0, width - xs.length]], Number.NaN) as Tensor
  return {
    values: reshape(stack(found.map((f) => padded(f.values))), [...sizes, width]) as Tensor,
    steps: reshape(stack(found.map((f) => padded(f.steps))), [...sizes, width]) as Tensor,
    lengths: reshape(
      tensor(
        found.map((f) => f.values.length),
        { dtype: 'int32' },
      ),
      [...sizes],
    ) as Tensor,
    axes: [...axes, 'step'],
    coords,
  }
}
