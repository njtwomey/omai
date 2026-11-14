/**
 * The entry of the `guides` table for the semi-implicit family (Yin and Zhou 2018): `autoSemiImplicit`, a Gaussian whose mean is
 * a learned map of noise. Its own group, `semiImplicit`, so that it is offered by the method of its own (`svi-semi-implicit`)
 * and not by `svi-structured`, whose default estimator, sticking the landing, drops a term of the gradient that a mixture's
 * density needs. It is kept in a file of its own and joined to the table by `guides.ts`.
 */

import { choice, dict, int, real } from '../../../space/index.ts'
import type { Config } from '../../../trace/index.ts'
import { autoSemiImplicit, type SemiImplicitMixing } from '../guides/guides-semi-implicit.ts'
import { latentsVerdict } from './checks.ts'
import { defineGuide, type GuideEntry } from './define.ts'

const numberOf = (c: Config, name: string, fallback: number): number => {
  const v = c[name]
  return typeof v === 'number' ? v : fallback
}

/**
 * The guide entry of the semi-implicit family, which `guides` appends to its own.
 *
 * @concept variational-inference
 * @example
 * ```ts
 * import { semiImplicitGuideEntries } from 'omai-engine/probprog/variational'
 * semiImplicitGuideEntries.map((e) => [e.name, e.bound]) // => [['autoSemiImplicit', 'lower']]
 * ```
 */
export const semiImplicitGuideEntries: readonly GuideEntry[] = [
  defineGuide({
    name: 'autoSemiImplicit',
    summary:
      'a Gaussian whose mean is a learned map of noise (semi-implicit variational inference), scored by the K-sample surrogate bound',
    factory: 'autoSemiImplicit',
    params: 'flow',
    knobs: dict({
      mixing: choice(['mlp', 'linear'], {
        default: 'mlp',
        label: 'mixing map',
        description:
          'the map from noise to the mean of the Gaussian in autoSemiImplicit: one tanh hidden layer, or linear (a Gaussian with a full-rank covariance)',
      }),
      inner: int(0, 1000, {
        default: 10,
        label: 'inner draws',
        description:
          'K, the further draws of the mixing variable in the semi-implicit bound of autoSemiImplicit (0: the conditional density; the bound rises with K)',
      }),
      mixingScale: real(0.01, 20, {
        log: true,
        default: 1,
        label: 'initial mixing spread',
        description:
          'the spread of the mean of autoSemiImplicit at the start, in unconstrained units: the mixture has to be wide enough to find the modes of the posterior',
      }),
    }),
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { semiImplicit: 0 },
    needs: [],
    starts: [],
    note: 'the number on the tape is the K-sample semi-implicit bound, E[log p(x, z) - log q_K(z)], which is below the ELBO of the guide for every K, rises with K and reaches the ELBO as K goes to infinity (Yin and Zhou 2018, Proposition 1), so it is a lower bound on the log evidence that is looser than the ELBO of the same guide; the density of the guide is not available, so it has no entropy and sticking the landing does not apply (its dropped term is not zero in mean for a mixture); the fit of a posterior with several modes is not guaranteed to find them or to split its mass as they do (a 0.3 / 0.7 mixture was split about 0.5 / 0.5)',
    make: (m, c, o) =>
      autoSemiImplicit(m, {
        ...o,
        inner: numberOf(c, 'inner', 10),
        mixing: (typeof c['mixing'] === 'string' ? c['mixing'] : 'mlp') as SemiImplicitMixing,
        mixingScale: numberOf(c, 'mixingScale', 1),
      }),
  }),
]
