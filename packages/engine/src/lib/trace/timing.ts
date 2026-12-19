/**
 * Timing spans: what the `timing` channel records and how a computation is measured. The library reads no clock, so the
 * caller gives one with the switch ({@link TimingChoice}); without it nothing is measured. {@link steps} makes the
 * memoised, labelled steps of a query chain, each timed when it runs.
 */

import { once } from '../base/index.ts'
import type { DType, Shape, Tensor, Value } from '../tensor/index.ts'
import type { LogEvery, LogKeep } from './contract.ts'

/** One measured computation: what it was, when it started and how long it took, in milliseconds of the caller's clock. */
export type TimingSpan = {
  readonly label: string
  readonly start: number
  readonly duration: number
}

/**
 * The switch of the `timing` channel: the clock that measures, and how to thin the spans of the steps (as for any
 * logged series; the spans of `init`, `conclude` and the whole `fit` or `query` are always kept).
 */
export interface TimingChoice {
  /** A clock in milliseconds. In an app, return `performance.timeOrigin` plus the reading of `performance.now`. */
  readonly clock: () => number
  /** Which steps of a fit to time (default every one). */
  readonly every?: LogEvery
  /** How many spans the tape holds (default all). */
  readonly keep?: LogKeep
  /** Stop recording once the spans held pass this many bytes of JSON. */
  readonly budget?: number
}

/** Runs `compute` now and returns its value, timed as `label` when timing is on. */
export type Span = <T>(label: string, compute: () => T) => T

/**
 * The span of no timing: it runs the computation.
 *
 * @param _label - What would be timed.
 * @param compute - The computation.
 * @returns Its value.
 * @example
 * ```ts
 * import { untimed } from 'omai-engine/trace'
 * untimed('two', () => 2) // => 2
 * ```
 */
export const untimed: Span = <T>(_label: string, compute: () => T): T => compute()

/**
 * A span that measures with a clock and hands each record on as the computation ends, so an inner span comes before the
 * one around it. A computation that throws records nothing.
 *
 * @param clock - A clock in milliseconds.
 * @param write - Where a record goes.
 * @returns The span.
 * @example
 * ```ts
 * import { spans, type TimingSpan } from 'omai-engine/trace'
 * let now = 0
 * const out: TimingSpan[] = []
 * spans(() => now++, (s) => out.push(s))('one', () => 1)
 * out // => [{ label: 'one', start: 0, duration: 1 }]
 * ```
 */
export function spans(clock: () => number, write: (span: TimingSpan) => void): Span {
  return <T>(label: string, compute: () => T): T => {
    const start = clock()
    const out = compute()
    write({ label, start, duration: clock() - start })
    return out
  }
}

declare const STEP: unique symbol

/** A computation of a query chain made by {@link steps}: run when first asked for, then kept. */
export type Step<T> = (() => T) & { readonly [STEP]: true }

/** Makes the steps of a chain: `step(label, compute)`. */
export interface Steps {
  /**
   * A step computed with the tensor operations, which return a `Value`: it holds a `Tensor`, what the verbs and
   * answers of a model are typed as, so a chain needs no conversion. (Under a transformation such as `grad`, the value
   * is the traced one, as for any verb.)
   */
  <D extends DType, S extends Shape>(label: string, compute: () => Value<D, S>): Step<Tensor<D, S>>
  /** A step of any other value. */
  <T>(label: string, compute: () => T): Step<T>
  /** A finer span inside a step: runs `compute` now, timed as `label`. */
  readonly span: Span
}

/**
 * The maker of a chain's steps. Each step is computed at most once and timed by `span` when it is computed, so a value
 * read twice is one record, and the span of a step holds those of the steps it was first to ask for.
 *
 * @param span - What times a computation (default nothing).
 * @returns The maker.
 * @example
 * ```ts
 * import { steps } from 'omai-engine/trace'
 * let runs = 0
 * const three = steps()('three', () => (runs += 1) + 2)
 * ;[three(), three(), runs] // => [3, 3, 1]
 * ```
 */
export function steps(span: Span = untimed): Steps {
  const step = <T>(label: string, compute: () => T): Step<T> => once(() => span(label, compute)) as unknown as Step<T>
  return Object.assign(step, { span })
}
