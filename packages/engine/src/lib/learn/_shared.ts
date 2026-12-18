// Helpers shared by the learn modules (not exported from the domain).
import { OmaiError } from '../base/index.ts'
import { resolveKey } from '../context/index.ts'
import { dgemm } from '../numerics/linalg/index.ts'
import type { Key } from '../random/index.ts'
import { type RunOptions, traceCall, traceFit } from '../trace/index.ts'
import type { FitOptions, LearnData } from './estimator.ts'
import { fitRunOptions } from './explained.ts'
import type { MatrixView } from './validation.ts'

const EPS = Number.EPSILON

/** Default input feature names `x0, x1, ...` (sklearn's), or the given ones checked for length. */
export function inputNames(d: number, input: readonly string[] | undefined, who: string): string[] {
  if (input === undefined) return Array.from({ length: d }, (_, j) => `x${j}`)
  if (input.length !== d) throw new OmaiError('shape', `${who}: ${input.length} feature names for ${d} features`)
  return [...input]
}

/** sklearn's `_handle_zeros_in_scale`: scales below 10 eps become 1 (so constant features pass through). */
export function handleZeros(scale: number): number {
  return scale < 10 * EPS ? 1 : scale
}

/** The non-NaN values of a column. */
export function present(col: ArrayLike<number>): Float64Array {
  let m = 0
  for (let i = 0; i < col.length; i++) if (!Number.isNaN(col[i] ?? Number.NaN)) m++
  const out = new Float64Array(m)
  let k = 0
  for (let i = 0; i < col.length; i++) {
    const v = col[i] ?? Number.NaN
    if (!Number.isNaN(v)) out[k++] = v
  }
  return out
}

/** Apply a function to every column of a view, producing a view of the same shape. */
export function mapColumns(m: MatrixView, f: (col: Float64Array, j: number) => ArrayLike<number>): MatrixView {
  const out = new Float64Array(m.n * m.d)
  const col = new Float64Array(m.n)
  for (let j = 0; j < m.d; j++) {
    for (let i = 0; i < m.n; i++) col[i] = m.data[i * m.d + j] ?? 0
    const r = f(col, j)
    for (let i = 0; i < m.n; i++) out[i * m.d + j] = r[i] ?? 0
  }
  return { n: m.n, d: m.d, data: out }
}

/** Apply a function to every entry of a view, keeping NaN as NaN. */
export function mapEntries(m: MatrixView, f: (v: number, j: number) => number): MatrixView {
  const out = new Float64Array(m.n * m.d)
  for (let i = 0; i < m.n; i++) {
    for (let j = 0; j < m.d; j++) {
      const v = m.data[i * m.d + j] ?? 0
      out[i * m.d + j] = Number.isNaN(v) ? Number.NaN : f(v, j)
    }
  }
  return { n: m.n, d: m.d, data: out }
}

/** The key of a randomised learn function, by the context rule of section 3.2. */
export function keyFor(options: FitOptions, name: string): Key {
  return resolveKey(options, name)
}

/** Run options for a traced learn procedure: the caller's parent run, or the resolved tracer and policy. */
export const runOptionsFor: typeof fitRunOptions = fitRunOptions

/** Fit options for an inner fit, nested under a run and with a derived key; it records no training steps unless `explain` (a refit of the chosen model keeps the caller's choice). */
export function innerFitOptions(
  options: FitOptions,
  key: Key,
  parent?: RunOptions['parent'],
  explain = false,
): FitOptions {
  return {
    key,
    ...(explain ? (options.explain === undefined ? {} : { explain: options.explain }) : { explain: false }),
    ...(options.ctx === undefined ? {} : { ctx: options.ctx }),
    ...(parent === undefined
      ? {
          ...(options.tracer === undefined ? {} : { tracer: options.tracer }),
          ...(options.policy === undefined ? {} : { policy: options.policy }),
        }
      : { parent }),
  }
}

/** Numbers of a typed array as a plain array (for JSON parameters). */
export function plain(xs: ArrayLike<number>): number[] {
  return Array.from(xs)
}

/**
 * The squared Euclidean distances between the rows of two views, `[a.n, b.n]` row-major, by the identity
 * `|a - b|^2 = |a|^2 + |b|^2 - 2 a . b` on one product (clamped at zero against rounding). `b` defaults to `a`.
 */
export function squaredDistances(a: MatrixView, b: MatrixView = a): Float64Array {
  if (a.d !== b.d) throw new OmaiError('shape', `squaredDistances: ${a.d} and ${b.d} columns`)
  const norms = (m: MatrixView): Float64Array =>
    Float64Array.from({ length: m.n }, (_, i) => {
      let s = 0
      for (let j = 0; j < m.d; j++) s += (m.data[i * m.d + j] ?? 0) ** 2
      return s
    })
  const na = norms(a)
  const nb = b === a ? na : norms(b)
  const out = dgemm(a.data, b.data, a.n, a.d, b.n, { transposeB: true })
  for (let i = 0; i < a.n; i++) {
    for (let j = 0; j < b.n; j++) {
      out[i * b.n + j] = Math.max(0, (na[i] ?? 0) + (nb[j] ?? 0) - 2 * (out[i * b.n + j] ?? 0))
    }
  }
  return out
}

/** The Gaussian (RBF) Gram matrix `exp(-gamma |a_i - b_j|^2)` between the rows of two views, `[a.n, b.n]` row-major. */
export function rbfGram(a: MatrixView, b: MatrixView, gamma: number): Float64Array {
  const sq = squaredDistances(a, b)
  for (let i = 0; i < sq.length; i++) sq[i] = Math.exp(-gamma * (sq[i] ?? 0))
  return sq
}

/**
 * The fit of a composite (a column transformer, a feature union, a transformed-target regressor) under the caller's
 * tracer: the composite is one run, `<name>/fit`, and the fits of its parts are made as children of it, so that the tape
 * has one root run whatever the parts write. `fit` gets the run to pass on as `parent` to the parts' fits. With no
 * tracer, or as a child of a parent run, nothing is added and `fit` gets the caller's parent, if any.
 *
 * @param name - The composite.
 * @param options - The options of the fit.
 * @param fit - The fit, given the run the parts are fitted under.
 * @returns What the fit returned.
 */
export function nestedFit<P>(name: string, options: FitOptions, fit: (parent: RunOptions['parent']) => P): P {
  const { tracer } = options
  if (tracer === undefined || !tracer.enabled || options.parent !== undefined) return fit(options.parent)
  return traceCall(`${name}/fit`, (run) => fit(run), {
    tracer,
    reason: 'the fit is one call of its parts, each fitted under this run: it has no iterations of its own',
    ...(options.policy === undefined ? {} : { policy: options.policy }),
  })
}

/**
 * The fit of a one-call estimator that says on a caller's tracer that it ran and how it ended ({@link traceFit}): a fit
 * that records nothing of its own gets the run `<name>/fit`, ended `completed`, or `failed` with the error. With no
 * tracer, and as a child of a parent run, nothing is added.
 */
export function recordedFit<H, R extends unknown[], P>(
  name: string,
  fit: (data: LearnData, hyper: H, options: FitOptions, ...rest: R) => P,
): (data: LearnData, hyper: H, options: FitOptions, ...rest: R) => P {
  return (data, hyper, options, ...rest) => traceFit(name, options, (heard) => fit(data, hyper, heard, ...rest))
}
