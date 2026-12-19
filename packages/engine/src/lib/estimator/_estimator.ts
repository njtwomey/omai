/**
 * The bare builder of the estimator protocol: `fit`, `revive` and `with` over a spec, with no channels. It is what the
 * observable bases are built on and is not public: an estimator is made by a base that requires a channel table
 * (`defineEstimator`, `observable`, `observableEstimator`, `observableTrainer`), so this value is not an
 * `Estimator` and no function that takes a model accepts it.
 */

import {
  type Estimator,
  type EstimatorSpec,
  type FitOptions,
  type Fitted,
  type FittedFacts,
  type Hyper,
  type LearnData,
  type Verbs,
  withDefaultScore,
} from './estimator.ts'
import { estimatorOptions } from './options.ts'

/** An estimator without its observable surface. */
export type BareEstimator<H extends Hyper, F extends Fitted> = Omit<
  Estimator<H, F>,
  'channels' | 'withObservables' | 'with'
> & { with(changes: Readonly<Record<string, unknown>>): BareEstimator<H, F> }

/**
 * A bare estimator from a spec and hyperparameters: the fitted value gets the default `score` of its kind when the spec
 * gives none, and `with` re-applies the spec to changed hyperparameters.
 *
 * @param spec - Name, kind, hyperparameter space, `fit` and `methods`.
 * @param hyper - The hyperparameters.
 * @returns The bare estimator.
 */
export function bareEstimator<H extends Hyper, P extends Fitted['params'], V extends Verbs & FittedFacts>(
  spec: EstimatorSpec<H, P, V>,
  hyper: H,
): BareEstimator<H, Fitted<P> & V> {
  const build = (params: P): Fitted<P> & V => {
    const verbs = withDefaultScore(spec.kind, spec.methods(params, hyper))
    return { ...verbs, estimator: spec.name, kind: spec.kind, params }
  }
  const space = spec.hyperSpace?.(hyper)
  const fit = (data: LearnData, options: FitOptions = {}): Fitted<P> & V => build(spec.fit(data, hyper, options))
  const crossFit = spec.fitTransform
  return {
    name: spec.name,
    kind: spec.kind,
    hyper,
    ...(space === undefined ? {} : { hyperSpace: space }),
    ...(crossFit === undefined
      ? {}
      : {
          fitTransform: (data: LearnData, options?: FitOptions) => {
            const fitted = fit(data, options)
            return { fitted, transformed: crossFit(fitted, data) }
          },
        }),
    fit,
    revive: (params) => build(params as P),
    with: (changes) => bareEstimator(spec, estimatorOptions(spec.name, hyper, changes, spec.update)),
  }
}
