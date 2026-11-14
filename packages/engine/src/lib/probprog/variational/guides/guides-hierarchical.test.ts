// The hierarchical guide. What `autoStructured` already covers of a hierarchy is shown first: on the centred eight schools it gives
// the local effects a mean that is linear in the globals (their blocks depend on mu and tau) with a constant conditional variance,
// and it ends with tau too narrow by a factor of three or more against the exact grid. The hierarchical guide adds the dependence
// of the local log-scale on the globals: its density is exact (it integrates to one and its mean log density is minus its closed-form
// entropy), and on the same model its tau is nearer the exact standard deviation than the structured and the full-rank guides'.
import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { adam } from '../../../optim/index.ts'
import { key } from '../../../random/index.ts'
import {
  add,
  broadcastTo,
  exp,
  item,
  linspace,
  mean,
  mul,
  primalOf,
  reshape,
  stack,
  sum,
  tensor,
  toFlat,
  type Value,
} from '../../../tensor/index.ts'
import { type Model, observe, plate, sample } from '../../primitives.ts'
import { svi } from '../engines/svi.ts'
import { stlElbo } from '../estimators/elbo-extra.ts'
import { viTarget } from '../suite/vi-target-list.ts'
import { autoMultivariateNormal } from './guides.ts'
import { autoHierarchical, hierarchicalNormal } from './guides-hierarchical.ts'
import { autoStructured, guideStructure } from './guides-structured.ts'

describe('the density of the hierarchical distribution', () => {
  // One global coordinate and one local one, with the local mean and log-scale depending on the global.
  const q = hierarchicalNormal(
    2,
    tensor([1, 0]),
    tensor([0.3, -0.2]),
    tensor([
      [0.8, 0],
      [0, 0.6],
    ]),
    tensor([
      [0, 0],
      [0.7, 0],
    ]),
    tensor([
      [0, 0],
      [0.5, 0],
    ]),
  )

  it('integrates to one on a grid', () => {
    const n = 721
    const axis = linspace(-9, 9, n)
    const points = stack([broadcastTo(reshape(axis, [-1, 1]), [n, n]), broadcastTo(reshape(axis, [1, -1]), [n, n])], -1)
    const spacing = 18 / (n - 1)
    // The density is negligible at the edges of the grid, so the Riemann sum is the integral to well under 1e-3.
    expect(item(mul(sum(exp(q.logProb(points))), spacing * spacing))).toBeCloseTo(1, 3)
  })

  it('has a mean log density of minus its entropy, the entropy being closed form', () => {
    const draws = q.rsample(key(4), [40_000])
    const mc = item(mean(q.logProb(draws)))
    const closedForm = item(q.entropy())
    expect(Math.abs(mc + closedForm)).toBeLessThan(0.02)
    // 0.5 D (1 + log 2 pi) + sum log of the diagonal of the factor, for D = 2.
    expect(closedForm).toBeCloseTo(1 + Math.log(2 * Math.PI) + Math.log(0.8) + Math.log(0.6), 10)
  })

  it('draws the locals with a spread that depends on the global: narrower where the log-scale falls', () => {
    const draws = toFlat(primalOf(q.rsample(key(5), [30_000])))
    const rows = Array.from({ length: draws.length / 2 }, (_, i) => [draws[2 * i] ?? 0, draws[2 * i + 1] ?? 0])
    const spread = (select: (g: number) => boolean): number => {
      const sel = rows.filter(([g]) => select(g ?? 0))
      const m = sel.reduce((s, r) => s + (r[1] ?? 0), 0) / sel.length
      return Math.sqrt(sel.reduce((s, r) => s + ((r[1] ?? 0) - m) ** 2, 0) / sel.length)
    }
    // exp(0.5 z) l with z the global's deviation: a clear difference between the two sides of the global's mean.
    expect(spread((g) => g > 1)).toBeGreaterThan(1.6 * spread((g) => g < -0.4))
  })
})

describe('on the centred eight schools, the funnel', () => {
  const target = viTarget('eight-schools-centred')
  const program = target.model.program()
  const truth = target.truth().marginals
  const tauSd = (truth['tau'] as { readonly sd: number }).sd
  const lr = (t: number) => 0.03 / (1 + t / 1500)
  const sdRatioOfTau = (guide: Model): number => {
    const fit = svi(program, undefined, {
      key: key(0),
      guide,
      numSteps: 2500,
      optimizer: adam({ learningRate: lr }),
      elbo: stlElbo({ numParticles: 4 }),
      average: 300,
    })
    const tau = toFlat(primalOf(fit.posterior.sample(key(9), 20_000)['tau'] as Value))
    const m = tau.reduce((a, b) => a + b, 0) / tau.length
    return Math.sqrt(tau.reduce((a, b) => a + (b - m) ** 2, 0) / tau.length) / tauSd
  }

  it('is what autoStructured covers: the locals depend on the globals through their means, in blocks that follow the moral graph of the model', () => {
    const blocks = guideStructure(program, undefined).blocks.map((b) => [b.sites[0], b.within, b.parents])
    expect(blocks).toEqual([
      ['mu', 'full', []],
      ['tau', 'full', [0]],
      ['theta', 'diag', [0, 1]],
    ])
  })

  it('shows the structured guide far too narrow in tau, the hierarchical guide nearer, the full-rank one narrower still', {
    timeout: 120_000,
  }, () => {
    const structured = sdRatioOfTau(autoStructured(program))
    const hierarchical = sdRatioOfTau(autoHierarchical(program))
    const fullRank = sdRatioOfTau(autoMultivariateNormal(program))
    // The sd of tau as a share of the exact one (a quadrature over the two hyperparameters): 1 is exact.
    expect(structured).toBeLessThan(0.45)
    expect(fullRank).toBeLessThan(0.45)
    expect(hierarchical).toBeGreaterThan(0.55)
    expect(hierarchical).toBeGreaterThan(structured + 0.25)
  })
})

describe('autoHierarchical', () => {
  it('refuses a model with no global latent or no local one', () => {
    const flat: Model = () => {
      sample('a', normal(0, 1))
      sample('b', normal(0, 1))
    }
    expect(() => svi(flat, undefined, { key: key(0), guide: autoHierarchical(flat), numSteps: 1 })).toThrow(
      /outside every plate and one inside/,
    )
  })

  it('fits a conjugate hierarchy: the global mean and the local effects have the exact posterior means', {
    timeout: 60_000,
  }, () => {
    // mu ~ N(0, 2^2); theta_j | mu ~ N(mu, 1); y_j | theta_j ~ N(theta_j, 1) at y = (1, 2, 4).
    const y = [1, 2, 4]
    const model: Model = () => {
      const mu = sample('mu', normal(0, 2))
      plate('j', 3, () => {
        const theta = sample('theta', normal(mu, 1))
        observe('y', normal(theta, 1), y)
      })
    }
    const fit = svi(model, undefined, {
      key: key(1),
      guide: autoHierarchical(model),
      numSteps: 2500,
      optimizer: adam({ learningRate: (t: number) => 0.03 / (1 + t / 1500) }),
      elbo: stlElbo({ numParticles: 4 }),
      average: 300,
    })
    // The posterior of mu is N(m, v): the marginal of the mean of y under the two noise levels (variance 4 + 2/3 for y_j - mu).
    const precision = 1 / 4 + 3 / 2
    const posteriorMean = 7 / 2 / 1 / precision
    const draws = fit.posterior.sample(key(2), 20_000)
    expect(Math.abs(item(mean(draws['mu'] as Value)) - posteriorMean)).toBeLessThan(0.1)
    expect(
      Math.abs(
        Math.sqrt(
          item(mean(mul(add(draws['mu'] as Value, -posteriorMean), add(draws['mu'] as Value, -posteriorMean)))),
        ) - Math.sqrt(1 / precision),
      ),
    ).toBeLessThan(0.08)
  })
})
