/**
 * How an estimator is made, one way for all: a factory called with the hyperparameters to change
 * (`kMeans({ k: 3 })`), and `with` on what it returns for a copy with others changed. Both take the hyperparameters
 * through the same check, `estimatorOptions`, which every base applies in `with`: the options are an object of names
 * and values, and the estimator's own `update` (when it has one) applies them. `estimatorFactory` turns a prototype
 * estimator into its factory, whose call is its `with`.
 */

import { OmaiError } from '../base/index.ts'

/**
 * Hyperparameters checked and applied the one way every estimator takes them: `given` must be an object of names and
 * values (or nothing), applied by `update` when the estimator has one, else over `base`.
 *
 * @param name - The estimator, for the message.
 * @param base - The hyperparameters to change (the defaults, or the estimator's own).
 * @param given - The hyperparameters asked for.
 * @param update - The estimator's own way to apply changes, when it has one.
 * @returns The hyperparameters.
 * @example
 * ```ts
 * import { estimatorOptions } from 'omai-engine/estimator'
 * estimatorOptions('demo', { k: 3, tol: 1e-4 }, { k: 5 }) // => { k: 5, tol: 1e-4 }
 * ```
 */
export function estimatorOptions<H extends object, C = Readonly<Record<string, unknown>>>(
  name: string,
  base: H,
  given?: unknown,
  update?: (hyper: H, changes: C) => H,
): H {
  if (given === undefined) return base
  if (given === null || typeof given !== 'object' || Array.isArray(given))
    throw new OmaiError('value', `${name}: the hyperparameters are given as an object of names and values`)
  return update?.(base, given as C) ?? ({ ...base, ...given } as H)
}

/**
 * The factory of an estimator: called with the hyperparameters to change, it gives the estimator with them. `with` and
 * `withObservables` on the factory itself are those of the estimator with its defaults, kept for code written when
 * some estimators were values (`kMeans.with({ k: 3 })`).
 */
export type EstimatorFactory<E extends { readonly hyper: object }> = ((hyper?: Partial<E['hyper']>) => E) & {
  /** @deprecated Call the factory: `kMeans({ k: 3 })`, not `kMeans.with({ k: 3 })`. */
  with(changes: Partial<E['hyper']>): E
} & ObservablesOfDefaults<E>

/** The `withObservables` of an estimator with its defaults, on its factory (deprecated: call the factory first). */
export type ObservablesOfDefaults<E> = E extends { readonly withObservables: infer W }
  ? {
      /** @deprecated Call the factory first: `kMeans().withObservables(choices)`. */
      readonly withObservables: W
    }
  : unknown

/**
 * The factory of an estimator built with its defaults: calling it applies the hyperparameters given through the
 * estimator's `with` (so through `estimatorOptions`, as every base does), and calling it with nothing gives the
 * estimator with its defaults.
 *
 * @param prototype - The estimator with its default hyperparameters.
 * @returns The factory.
 * @example
 * ```ts
 * import { defineEstimator, estimatorFactory, NOTHING_TO_OBSERVE } from 'omai-engine/estimator'
 * import { full } from 'omai-engine/tensor'
 * const constant = estimatorFactory(
 *   defineEstimator(
 *     {
 *       name: 'constant',
 *       kind: 'regressor',
 *       channels: NOTHING_TO_OBSERVE,
 *       fit: (_d, h) => ({ value: h.value }),
 *       methods: (p) => ({ predict: (x) => full([(x as number[][]).length], p.value) }),
 *     },
 *     { value: 1 },
 *   ),
 * )
 * constant().hyper // => { value: 1 }
 * constant({ value: 2 }).hyper // => { value: 2 }
 * ```
 */
export function estimatorFactory<E extends { readonly hyper: object; with(changes: never): unknown }>(
  prototype: E,
): EstimatorFactory<E> {
  const make = (hyper?: Partial<E['hyper']>): E =>
    hyper === undefined ? prototype : ((prototype.with as (changes: object) => E)(hyper as object) as E)
  const observables = (prototype as { readonly withObservables?: (choices: object) => unknown }).withObservables
  return Object.assign(make, {
    with: (changes: Partial<E['hyper']>): E => make(changes),
    ...(observables === undefined ? {} : { withObservables: observables }),
  }) as EstimatorFactory<E>
}
