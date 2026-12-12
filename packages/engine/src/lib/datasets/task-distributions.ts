/**
 * Distributions over tasks for meta-learning and multi-task benchmarks: a distribution draws a task (the few numbers
 * that name one function or problem) from a key and then draws labelled points of that task, and the truth of the
 * task is a function. `sineTasks` is the few-shot regression benchmark of Finn et al. (2017); `fewShotTasks` turns any
 * distribution into the support-and-query sampler a meta-learning loop takes.
 */

import { foldIn, type Key, normal, uniform } from '../random/index.ts'
import { add, mul, sin, sliceAxis, sub, type Tensor, type Value } from '../tensor/index.ts'

/** Points of one task as columns `[n, 1]`. */
export interface TaskPoints {
  readonly x: Tensor
  readonly y: Tensor
}

/** A distribution over tasks of type `T`. */
export interface TaskDistribution<T> {
  /** A task from a key. */
  sample(key: Key): T
  /** `n` labelled points of a task from a key. */
  points(task: T, key: Key, n: number): TaskPoints
  /** The task's function at the inputs `x` (no noise). */
  truth(task: T, x: Value): Value
}

/** One sine task: y = amplitude * sin(x - phase). */
export interface SineTask {
  readonly amplitude: number
  readonly phase: number
}

/** Options of {@link sineTasks}. */
export interface SineTaskOptions {
  /** The range the amplitude is uniform on (default [0.1, 5]). */
  readonly amplitude?: readonly [number, number]
  /** The range the phase is uniform on (default [0, pi]). */
  readonly phase?: readonly [number, number]
  /** The range the inputs are uniform on (default [-5, 5]). */
  readonly x?: readonly [number, number]
  /** The standard deviation of the noise on the labels (default 0). */
  readonly noise?: number
}

/**
 * The sine-wave task distribution of Finn et al. (2017): a task is y = A sin(x - phi) with the amplitude A and the phase
 * phi uniform on their ranges (by default [0.1, 5] and [0, pi]) and inputs uniform on [-5, 5]. Fifty or so points per
 * task are enough to fit it, a handful to adapt to it from a good starting point, the standard test of few-shot
 * regression.
 *
 * @param options - The ranges and the label noise.
 * @returns The distribution: `sample`, `points` (columns `[n, 1]`) and `truth`.
 * @concept meta-learning
 * @index dataset Sine-wave tasks with random amplitude and phase, the few-shot regression benchmark.
 * @example
 * ```ts
 * import { sineTasks } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const tasks = sineTasks()
 * const task = tasks.sample(key(0))
 * tasks.points(task, key(1), 5).x.shape // => [5, 1]
 * ```
 */
export function sineTasks(options: SineTaskOptions = {}): TaskDistribution<SineTask> {
  const [aLow, aHigh] = options.amplitude ?? [0.1, 5]
  const [pLow, pHigh] = options.phase ?? [0, Math.PI]
  const [xLow, xHigh] = options.x ?? [-5, 5]
  const noise = options.noise ?? 0
  const truth = (task: SineTask, x: Value): Value => mul(sin(sub(x, task.phase)), task.amplitude)
  return {
    sample: (key) => {
      const u = uniform(key, [2]).data
      return { amplitude: aLow + (aHigh - aLow) * (u[0] ?? 0), phase: pLow + (pHigh - pLow) * (u[1] ?? 0) }
    },
    points: (task, key, n) => {
      const x = uniform(foldIn(key, 0), [n, 1], { low: xLow, high: xHigh })
      const clean = truth(task, x) as Tensor
      const y = noise === 0 ? clean : (add(clean, mul(normal(foldIn(key, 1), [n, 1]), noise)) as Tensor)
      return { x, y }
    },
    truth,
  }
}

/** A task with its support and query sets. */
export interface FewShotTask<T> {
  readonly task: T
  readonly support: TaskPoints
  readonly query: TaskPoints
}

/**
 * A sampler of few-shot tasks from a task distribution: each call draws a task and `shots + queries` points of it, the
 * first `shots` the support set and the rest the query set, the shape `metaLearn` takes as `sampleTask`.
 *
 * @param distribution - The task distribution.
 * @param options - Support points per task (`shots`) and query points (default as many).
 * @returns A function from a key to the task and its two sets.
 * @concept meta-learning
 * @index function Sampler of few-shot tasks from a task distribution.
 * @example
 * ```ts
 * import { fewShotTasks, sineTasks } from 'omai-engine/datasets'
 * import { key } from 'omai-engine/random'
 * const t = fewShotTasks(sineTasks(), { shots: 5, queries: 10 })(key(0))
 * [t.support.x.shape[0], t.query.x.shape[0]] // => [5, 10]
 * ```
 */
export function fewShotTasks<T>(
  distribution: TaskDistribution<T>,
  options: { readonly shots: number; readonly queries?: number },
): (key: Key) => FewShotTask<T> {
  const queries = options.queries ?? options.shots
  return (key) => {
    const task = distribution.sample(foldIn(key, 0))
    const all = distribution.points(task, foldIn(key, 1), options.shots + queries)
    const part = (lo: number, hi: number): TaskPoints => ({
      x: sliceAxis(all.x, 0, lo, hi) as Tensor,
      y: sliceAxis(all.y, 0, lo, hi) as Tensor,
    })
    return { task, support: part(0, options.shots), query: part(options.shots, options.shots + queries) }
  }
}
