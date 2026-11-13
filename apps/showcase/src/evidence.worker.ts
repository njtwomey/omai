import { beta } from 'omai-engine/dists'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { toFlat } from 'omai-engine/tensor'
import { serveStory } from './kit/protocol.ts'
import { epMarginals } from './kit/epMarginals.ts'

export interface EvidenceFrame {
  readonly seen: number
  readonly successes: number
  readonly mean: number
  readonly lo: number
  readonly hi: number
  readonly fair: number
  readonly density: readonly number[]
  readonly epMean: number | undefined
}
export interface EvidenceResult {
  readonly kind: 21 | 22 | 23
  readonly values: readonly number[]
  readonly grid: readonly number[]
  readonly frames: readonly EvidenceFrame[]
  readonly second?: {
    readonly visitors: number
    readonly clicks: number
    readonly mean: number
    readonly lo: number
    readonly hi: number
    readonly density: readonly number[]
    readonly epMean: number | undefined
    readonly chanceBetter: number
    readonly comparisonDensity: readonly number[]
  }
  readonly converged: boolean
}

// A model definition, rather than a call to an opaque showcase wrapper.
const coinModel = defineModel('unknown coin bias', m => {
  const p = m.latent('p', d.beta(2, 2))
  m.observe('flip', d.bernoulli({ probs: p }), m.data('flip', { dims: ['i'], support: 'binary', role: 'response' }))
})

const buttonModel = defineModel('two click probabilities', m => {
  const visitorsA = m.data('visitorsA')
  const visitorsB = m.data('visitorsB')
  const clicksA = m.data('clicksA')
  const clicksB = m.data('clicksB')
  const rateA = m.latent('rateA', d.beta(1, 1))
  const rateB = m.latent('rateB', d.beta(1, 1))
  m.observe('clicksA', d.binomial(visitorsA, rateA), clicksA)
  m.observe('clicksB', d.binomial(visitorsB, rateB), clicksB)
})

const coin21 = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1]
// The ordering is deliberately surprising: early heads then a long run of tails.
const coin22 = [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
const grid = Array.from({ length: 201 }, (_, i) => (i + .5) / 201)
const num = (x: unknown) => Number(toFlat(x as Parameters<typeof toFlat>[0])[0])
type Marginal = ReturnType<ReturnType<typeof epMarginals>['posterior']['marginal']>

function frame(values: readonly number[], seen: number, epMean: number | undefined, a0 = 2, b0 = 2, belief?: Marginal): EvidenceFrame {
  const successes = values.slice(0, seen).reduce((sum, v) => sum + v, 0)
  const posterior = belief ?? beta(a0 + successes, b0 + seen - successes)
  const [lo, hi] = toFlat(posterior.ppf([.05, .95]))
  const [fairLo, fairHi] = toFlat(posterior.cdf([.45, .55]))
  return { seen, successes, mean: num(posterior.mean()), lo: lo ?? 0, hi: hi ?? 1, fair: (fairHi ?? 0) - (fairLo ?? 0), density: toFlat(posterior.prob(grid)), epMean }
}

function probabilityBetter(a: Marginal, b: Marginal): number {
  // P(B > A) = integral f_B(p) F_A(p) dp, by trapezoidal quadrature.
  const densityB = toFlat(b.prob(grid))
  const cdfA = toFlat(a.cdf(grid))
  const dx = 1 / 201
  return densityB.reduce((sum, value, i) => sum + value * (cdfA[i] ?? 0) * dx, 0)
}

function compute(kind: 21 | 22 | 23, say: (status: string) => void): EvidenceResult {
  if (kind === 23) {
    const a = { visitors: 40, clicks: 12 }
    const b = { visitors: 40, clicks: 18 }
    say('Run 1/2 · fitting both button rates')
    const fit = epMarginals(buttonModel.bind({ visitorsA: a.visitors, visitorsB: b.visitors, clicksA: a.clicks, clicksB: b.clicks }))
    say('Run 2/2 · integrating the chance that B is better')
    const aPosterior = fit.posterior.marginal('rateA')
    const bPosterior = fit.posterior.marginal('rateB')
    const first = frame(Array(a.clicks).fill(1).concat(Array(a.visitors - a.clicks).fill(0)), a.visitors, num(aPosterior.mean()), 1, 1, aPosterior)
    const densityB = toFlat(bPosterior.prob(grid))
    const cdfA = toFlat(aPosterior.cdf(grid))
    return { kind, values: [a.clicks, a.visitors, b.clicks, b.visitors], grid, frames: [first], second: { visitors: b.visitors, clicks: b.clicks, mean: num(bPosterior.mean()), lo: num(bPosterior.ppf(.05)), hi: num(bPosterior.ppf(.95)), density: densityB, epMean: num(bPosterior.mean()), chanceBetter: probabilityBetter(aPosterior, bPosterior), comparisonDensity: densityB.map((v, i) => v * (cdfA[i] ?? 0)) }, converged: fit.converged && Number.isFinite(num(aPosterior.mean())) }
  }
  const values = kind === 21 ? coin21 : coin22
  const checkpoints = kind === 21 ? [0, 1, 5, 15, 30] : Array.from({ length: values.length + 1 }, (_, i) => i)
  const frames = [frame(values, 0, undefined)]
  let converged = true
  for (const [index, seen] of checkpoints.slice(1).entries()) {
    say(`Run ${index + 1}/${checkpoints.length - 1} · incorporating ${seen} flips`)
    const fit = epMarginals(coinModel.bind({ flip: values.slice(0, seen) }))
    converged &&= fit.converged
    const belief = fit.posterior.marginal('p')
    frames.push(frame(values, seen, num(belief.mean()), 2, 2, belief))
  }
  return { kind, values, grid, frames, converged }
}

serveStory(self, (seed, say) => compute(seed as 21 | 22 | 23, say))
