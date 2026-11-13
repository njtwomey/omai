/**
 * The one posterior builder of the variational methods: the guide's `Posterior` at the parameters of a state (`status` is
 * `completed` whatever the run did, and the last single ELBO estimate and the guide's kind ride in `diagnostics`), and the
 * `failed` posterior that carries a reason when the guide cannot be read, which the methods of Laplace and Pathfinder return
 * too. Before the registry the plain, the extra, the natural-gradient Gaussian and the conjugate methods each had a copy.
 */

import { foldIn, type Key, key as makeKey } from '../../../random/index.ts'
import type { Tensor } from '../../../tensor/index.ts'
import { definePosterior, type Posterior } from '../../posterior.ts'
import type { Model } from '../../primitives.ts'
import { sviPosterior } from '../engines/svi.ts'
import type { AutoGuide } from '../guides/guides.ts'

/** The key the methods read a guide at (a method's posterior is a function of the state, so the key is fixed). */
export const primeKey: Key = foldIn(makeKey(0), 0)

/**
 * A posterior that says it failed: no sites, status `failed` and the reason in its diagnostics.
 *
 * @param engine - The engine that produced it (`svi`, `laplace`, `pathfinder`).
 * @param reason - Why.
 * @returns The posterior.
 * @example
 * ```ts
 * import { failedPosterior } from 'omai-engine/probprog/variational/methods'
 * [failedPosterior('svi', 'no starting point').status, failedPosterior('svi', 'no starting point').diagnostics] // => ['failed', { reason: 'no starting point' }]
 * ```
 */
export function failedPosterior(engine: string, reason: string): Posterior {
  return definePosterior({
    form: 'variational',
    engine,
    sites: [],
    status: 'failed',
    draws: {},
    diagnostics: { reason },
  })
}

/**
 * The variational posterior of a guide at constrained parameters, with the last ELBO estimate and the guide's kind in its
 * diagnostics; a guide that cannot be read at those parameters gives a `failed` posterior with the message.
 *
 * @param guide - An automatic guide or a guide written by hand.
 * @param params - The guide's parameters on the constrained scale.
 * @param elbo - The last single ELBO estimate of the run (`null` in the diagnostics when it is not finite).
 * @returns The posterior (status `completed`: the method does not judge the run).
 */
export function variationalPosterior(
  guide: AutoGuide<void> | Model,
  params: Readonly<Record<string, Tensor>>,
  elbo: number,
): Posterior {
  try {
    return sviPosterior(guide as Model, undefined, params, {
      key: primeKey,
      status: 'completed',
      diagnostics: {
        elbo: Number.isFinite(elbo) ? elbo : null,
        guide: (guide as Partial<AutoGuide<void>>).kind ?? 'custom',
      },
    })
  } catch (e) {
    return failedPosterior('svi', e instanceof Error ? e.message : String(e))
  }
}
