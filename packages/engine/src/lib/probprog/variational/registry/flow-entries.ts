/**
 * The entries of the `guides` table for the normalising flows built on the library's autoregressive and spline bijectors: the
 * masked autoregressive flow (`autoMafNormal`) and the neural spline flow (`autoSplineFlowNormal`). Both are guides of the
 * `structured` group, so the method of structured and flow guides offers them beside the planar, radial and coupling flows;
 * both have a lower bound, reparameterised draws and the `flow` family of parameters. They are kept in a file of their own and
 * joined to the table by `guides.ts`.
 */

import { dict, int, real } from '../../../space/index.ts'
import type { Config } from '../../../trace/index.ts'
import { autoMafNormal } from '../guides/guides-maf.ts'
import { autoSplineFlowNormal } from '../guides/guides-spline.ts'
import { latentsVerdict } from './checks.ts'
import { defineGuide, type GuideEntry } from './define.ts'

const numberOf = (c: Config, name: string, fallback: number): number => {
  const v = c[name]
  return typeof v === 'number' ? v : fallback
}

/**
 * The guide entries for the autoregressive and spline flows, which `guides` appends to its own.
 *
 * @concept variational-inference
 * @example
 * ```ts
 * import { flowGuideEntries } from 'omai-engine/probprog/variational'
 * flowGuideEntries.map((e) => e.name) // => ['autoMafNormal', 'autoSplineFlowNormal']
 * ```
 */
export const flowGuideEntries: readonly GuideEntry[] = [
  defineGuide({
    name: 'autoMafNormal',
    summary:
      'a normal pushed through masked autoregressive flow layers (MAF) with bounded log-scales, starting at the identity',
    factory: 'autoMafNormal',
    params: 'flow',
    knobs: dict({
      numFlows: int(1, 8, {
        default: 2,
        label: 'flow layers',
        description: 'layers of autoIafNormal, autoMafNormal, autoSplineFlowNormal and autoFlowNormal',
      }),
    }),
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { structured: 6 },
    needs: [],
    starts: [],
    note: 'a draw takes one pass of the conditioner per latent coordinate (the density comes free from the same passes), so it costs D times an inverse autoregressive layer; the log-scale of each layer is bounded by a tanh, so it cannot overflow (the coupling flow of autoFlowNormal diverged silently in the audit, gap 4); a one-dimensional latent has no layers',
    make: (m, c, o) => autoMafNormal(m, { ...o, numFlows: numberOf(c, 'numFlows', 2) }),
  }),
  defineGuide({
    name: 'autoSplineFlowNormal',
    summary:
      'a normal pushed through rational-quadratic spline coupling layers (neural spline flow), bounded, starting at the identity',
    factory: 'autoSplineFlowNormal',
    params: 'flow',
    knobs: dict({
      numFlows: int(1, 8, {
        default: 2,
        label: 'flow layers',
        description: 'layers of autoIafNormal, autoMafNormal, autoSplineFlowNormal and autoFlowNormal',
      }),
      bins: int(2, 64, {
        default: 8,
        label: 'spline bins',
        description: 'bins of each monotone spline of autoSplineFlowNormal',
      }),
      splineBound: real(1, 12, {
        default: 4,
        label: 'spline interval',
        description:
          'the splines act on [-bound, bound] of the standard normal and are the identity outside it (autoSplineFlowNormal)',
      }),
    }),
    check: latentsVerdict,
    bound: 'lower',
    discrete: 'none',
    reparameterised: true,
    groups: { structured: 7 },
    needs: [],
    starts: [],
    note: 'bounded by construction (a spline maps its interval onto itself and is the identity beyond it, with floors on bin sizes and slopes), so it cannot diverge as the coupling flow of autoFlowNormal did (audit gap 4); the price is that a coordinate beyond the interval is not bent, and that a fit is slow (about eight times an inverse autoregressive flow per step) and needs a few thousand steps on a curved ridge; a one-dimensional latent gets an unconditional spline',
    make: (m, c, o) =>
      autoSplineFlowNormal(m, {
        ...o,
        numFlows: numberOf(c, 'numFlows', 2),
        bins: numberOf(c, 'bins', 8),
        bound: numberOf(c, 'splineBound', 4),
      }),
  }),
]
