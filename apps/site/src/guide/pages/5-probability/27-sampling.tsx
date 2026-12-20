import { key } from 'omai-engine/random'
import { banana, nuts, parameterDraws, randomWalkMetropolis, sampleChains } from 'omai-engine/sampling'
import { concat, full, reshape, stack, toArray } from 'omai-engine/tensor'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide
import { densityField, planeOver } from '../../plane.ts' // hide

export const recipe: GuidePage = {
  title: 'Sampling and MCMC',
  lede: 'Drawing from a density known only up to a constant.',
  body: [
    "A Markov chain Monte Carlo sampler walks so that, in the long run, it visits each region as often as the target density says. `omai-engine/sampling` has the walkers (random-walk Metropolis, slice sampling, Gibbs), the gradient-based ones (MALA, HMC and NUTS with Stan's window adaptation), ensembles, sequential Monte Carlo, tempering, and the diagnostics (R-hat, effective sample size, divergences). A target is any log density, with its gradient when the sampler needs one.",
    "Below, both random-walk Metropolis and NUTS take 400 draws from Haario's banana, a curved density on which a walker with one step size does badly.",
  ],
  reading: [
    'The NUTS draws (orange) reach far out along both arms of the banana. The random-walk draws (blue) stay near the bend: in the narrow arms most of its proposals land outside the density and are rejected, so after 400 draws it has not yet been far up either arm.',
  ],
  api: ['sampling'],
  examples: ['sampling/nuts', 'sampling/hmc'],
  next: [
    'Run four chains each and compare `summary(chains)`: the R-hat and the effective sample size.',
    "Raise the banana's `curvature` and watch NUTS's tree depth grow.",
    'Give the walker a smaller `scale` and see it accept more and move less.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const target = banana()
  const settings = { numChains: 1, numWarmup: 300, numDraws: 400 }
  const walker = randomWalkMetropolis(target, { scale: 1.5 })
  const walk = sampleChains(walker, { key: key(1), ...settings })
  const hamiltonian = nuts(target, { key: key(2), ...settings })
  // The draws as rows [x1, x2], walker first.
  const coordinate = (chains: typeof walk, i: number) => reshape(parameterDraws(chains, i), [400])
  const rowsOf = (chains: typeof walk) => stack([coordinate(chains, 0), coordinate(chains, 1)], 1)
  const draws = concat([rowsOf(walk), rowsOf(hamiltonian)], 0)
  const groups = concat([full([400], 0), full([400], 1)], 0)
  // The target's density on a grid over the draws.
  const plane = planeOver(draws)
  const density = (toArray(plane.grid) as number[][]).map((p) => Math.exp(target.logDensity(p)))
  const names = ['random-walk Metropolis', 'NUTS']
  return densityField({ plane, values: density, mode, label: 'density', groups, names })
}
// endregion
