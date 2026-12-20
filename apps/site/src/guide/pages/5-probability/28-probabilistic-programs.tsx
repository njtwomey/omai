import { generate } from 'omai-engine/data'
import { lineData } from 'omai-engine/datasets'
import { halfNormal, normal } from 'omai-engine/dists'
import { mcmc, observe, plate, sample } from 'omai-engine/probprog'
import { key } from 'omai-engine/random'
import { add, linspace, mul, type TensorLike, toFlat, zeros } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Probabilistic programs',
  lede: 'Write the model as a program; the inference engine is a choice.',
  body: [
    'In `omai-engine/probprog` a model is a plain function that calls `sample` for each unknown and `observe` for each datum, in the style of NumPyro. The same function runs under many engines: NUTS and other MCMC (`mcmc`), stochastic variational inference with mean-field or full-rank guides (`svi`), the Laplace approximation, expectation propagation, importance sampling and SMC, and simulation-based inference when the likelihood can only be simulated. Each returns a `Posterior` with the same methods: draws, means, quantiles and a summary.',
    'Below, a Bayesian line: priors on the intercept, the slope and the noise, and one `observe` per row inside a `plate`. NUTS draws from the posterior; each draw is a line.',
  ],
  reading: [
    "Forty posterior lines over the rows. They fan out at the ends, where a small change of slope moves the line most, and pinch near the middle of the rows, where the data fix the line's height best.",
  ],
  api: ['probprog', 'dists'],
  examples: ['probprog/logistic'],
  next: [
    "Swap `mcmc` for `svi` and compare the two posteriors' `summary()`.",
    'Use `studentT` for the noise and add outliers to the dataset.',
    "Compare the posterior mean of the slope with the dataset's true slope.",
  ],
}

// region
export function figure(mode: ColourMode) {
  const knobs = { n: 30, noise: 0.5 }
  const { data } = generate(lineData, { knobs, key: key(5) })
  const x = toFlat(data.x)
  // The model: priors, then one observation per row.
  const model = (y: TensorLike) => {
    const intercept = sample('intercept', normal(0, 10))
    const slope = sample('slope', normal(0, 10))
    const noise = sample('noise', halfNormal(1))
    const mean = add(intercept, mul(slope, x))
    plate('rows', x.length, () => observe('y', normal(mean, noise), y))
  }
  const settings = { key: key(6), numChains: 1, numWarmup: 300, numDraws: 400 }
  const posterior = mcmc(model, data.y, settings)
  // Forty draws from the posterior, each a line over the x range.
  const draws = posterior.sample(key(7), 40)
  const intercepts = toFlat(draws['intercept'] ?? zeros([40]))
  const slopes = toFlat(draws['slope'] ?? zeros([40]))
  const ends = linspace(Math.min(...x), Math.max(...x), 2)
  const lineOf = (a: number, i: number) => ({
    x: ends,
    y: add(a, mul(slopes[i] ?? 0, ends)),
    colour: 'tab0',
    opacity: 0.3,
  })
  const fan = lines(intercepts.map(lineOf), { mode })
  const rows = points([{ x: data.x, y: data.y, name: 'rows', size: 5, colour: 'tab1' }], { mode })
  return cartesian([fan, rows], { mode, x: { label: 'x' }, y: { label: 'y' } })
}
// endregion
