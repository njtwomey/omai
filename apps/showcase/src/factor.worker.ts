import { runEp } from 'omai-engine/probprog/ep'
import { normal as omaiNormal } from 'omai-engine/dists'
import { defineModel } from 'omai-engine/probprog/model'
import * as d from 'omai-engine/probprog/model/dists'
import { compileGraph, defaultOperators, epAlgorithm, gaussianPrior, marginalsOf, numericOperator } from 'omai-engine/message-passing'
import { runAlgorithm } from 'omai-engine/trace'
import { item } from 'omai-engine/tensor'
import { serveStory } from './kit/protocol.ts'

export interface FactorResult {
  readonly kind: 11 | 12 | 13 | 14
  readonly grid: readonly number[]
  readonly prior: readonly number[]
  readonly likelihood: readonly number[]
  readonly posterior: readonly number[]
  readonly epMean: number
  readonly epSd: number
  readonly exactMean: number
  readonly exactSd: number
  readonly converged: boolean
  readonly observation: number
  readonly normalizer: number
}

const normal = (x: number, mean: number, sd: number): number => Math.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI))
const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x))

function integrate(x: readonly number[], values: readonly number[]): number {
  let sum = 0
  for (let i = 1; i < x.length; i++) sum += ((values[i-1] ?? 0) + (values[i] ?? 0)) * ((x[i] ?? 0) - (x[i-1] ?? 0)) / 2
  return sum
}

function compute(seed: number, say: (status: string) => void): FactorResult {
  if (seed !== 11 && seed !== 12 && seed !== 13 && seed !== 14) throw new Error('Unknown factor lesson')
  const kind = seed
  say('Defining the factor graph')
  const model = kind === 11 ? defineModel('affine observation', m => {
    const x = m.latent('x', d.normal(0, 1.5))
    m.observe('y', d.normal(x.mul(2).add(1), 0.6), m.data('y', { role: 'response' }))
  }) : kind === 12 ? defineModel('sigmoid observation', m => {
    const x = m.latent('x', d.normal(0, 1))
    m.observe('y', d.bernoulli({ logits: x }), m.data('y', { support: 'binary', role: 'response' }))
  }) : kind === 14 ? defineModel('middle ordinal category', m => {
    const x = m.latent('x', d.normal(1, 1.2))
    m.observe('y', d.orderedProbit(x, [-0.5, 0.5]), m.data('y', { support: 'count', role: 'response' }))
  }) : undefined
  const threshold = numericOperator({
    name: 'above-zero', arity: 1,
    logDensity: ([x]) => (x as number) > 0 ? 0 : Number.NEGATIVE_INFINITY,
  })
  const thresholdGraph = kind === 13 ? compileGraph({
    variables: [{ name: 'x', family: { kind: 'gaussian' } }],
    factors: [gaussianPrior('x', -0.5, 1), { operator: 'above-zero', args: ['x'] }],
  }, { ...defaultOperators(), 'above-zero': threshold }) : undefined
  const observation = kind === 11 ? 4.2 : 1
  say('Running expectation propagation')
  let epMean: number
  let epSd: number
  let converged: boolean
  if (thresholdGraph !== undefined) {
    const result = runAlgorithm(epAlgorithm(thresholdGraph, { tol: 1e-8 }), { maxSteps: 100 })
    const belief = marginalsOf(thresholdGraph, result.state)['x'] as { mean: number; variance: number }
    epMean = belief.mean
    epSd = Math.sqrt(belief.variance)
    converged = result.status === 'converged'
  } else {
    if (model === undefined) throw new Error('No model definition')
    const result = runEp(model.bind({ y: observation }), { light: true, quantities: [{ name: 'x', label: 'unknown x', support: 'real' }] })
    if (result.status !== 'ran') throw new Error(`EP did not run: ${result.reason}`)
    const mean = result.beliefs['x']?.mean
    const sd = result.beliefs['x']?.sd
    if (mean === undefined || sd === undefined) throw new Error('EP returned no Gaussian belief for x')
    epMean = mean
    epSd = sd
    converged = result.converged
  }
  say('Integrating an independent reference')
  const grid = Array.from({ length: 401 }, (_, i) => -5 + i * .025)
  const prior = grid.map(x => kind === 11 ? normal(x, 0, 1.5) : kind === 12 ? normal(x, 0, 1) : kind === 13 ? normal(x, -0.5, 1) : normal(x, 1, 1.2))
  const likelihood = grid.map(x => kind === 11 ? normal(observation, 2*x+1, .6) : kind === 12 ? sigmoid(x) : kind === 13 ? x > 0 ? 1 : 0 : item(omaiNormal(0, 1).cdf(0.5 - x)) - item(omaiNormal(0, 1).cdf(-0.5 - x)))
  const raw = grid.map((_, i) => (prior[i] ?? 0) * (likelihood[i] ?? 0))
  const normalizer = kind === 13 ? 1 - item(omaiNormal(-0.5, 1).cdf(0)) : integrate(grid, raw)
  const posterior = raw.map(v => v / normalizer)
  const truncationRatio = kind === 13 ? normal(0, -0.5, 1) / normalizer : 0
  const exactMean = kind === 13 ? -0.5 + truncationRatio : integrate(grid, grid.map((x,i) => x * (posterior[i] ?? 0)))
  const exactVariance = kind === 13 ? 1 + 0.5 * truncationRatio - truncationRatio ** 2 : integrate(grid, grid.map((x,i) => (x-exactMean)**2 * (posterior[i] ?? 0)))
  return { kind, grid, prior, likelihood, posterior, epMean, epSd, exactMean, exactSd: Math.sqrt(exactVariance), converged, observation, normalizer }
}

serveStory(self, compute)
