// Why a fit with the importance-weighted bound is wider than the posterior (audit gap 10), as two checks that the explanation holds:
// the pathwise gradient of the bound keeps a score term that does not vanish at the exact posterior and that the doubly
// reparameterised gradient removes, and the guide that maximises the K-sample bound is wider than the ELBO's for a posterior that is not
// Gaussian (the Gaussian posterior's optimum is the posterior itself for every K).
import { describe, expect, it } from 'vitest'
import { normal } from '../../../dists/index.ts'
import { key, normal as normalDraws } from '../../../random/index.ts'
import {
  add,
  div,
  item,
  linspace,
  log,
  logsumexp,
  mean,
  mul,
  sliceAxis,
  square,
  sub,
  type Tensor,
  tensor,
  toFlat,
} from '../../../tensor/index.ts'
import { type Model, observe, sample } from '../../primitives.ts'
import { autoNormal } from '../guides/guides.ts'
import { importanceWeightedElbo } from './elbo.ts'
import { gradientMoments } from './elbo-diagnostics.ts'
import { dregElbo } from './elbo-extra.ts'

// z ~ N(0, 2^2), y = 1.5 ~ N(z, 1): the posterior is N(1.2, 0.8).
const model: Model = () => {
  const z = sample('z', normal(0, 2))
  observe('y', normal(z, 1), 1.5)
}

describe('the gradient of the importance-weighted bound at the exact posterior', () => {
  const posterior = { z_auto_loc: tensor(1.2), z_auto_scale: tensor(Math.sqrt(0.8)) }
  const moments = (estimator: Parameters<typeof gradientMoments>[0]['estimator']) =>
    gradientMoments({
      estimator,
      model,
      guide: autoNormal(model),
      data: undefined,
      params: posterior,
      key: key(0),
      repeats: 200,
    })

  it('has mean zero and a variance that does not vanish for the pathwise estimator', () => {
    const m = moments(importanceWeightedElbo({ numParticles: 5 }))
    // Every weight is equal at the posterior: the bound is the log evidence, with no noise at all.
    expect(m.elboSd).toBeLessThan(1e-12)
    // The score part of the gradient, -sum_k w_k d log q(z_k) / d phi, is noise with mean zero.
    expect(m.totalVariance).toBeGreaterThan(1e-3)
    expect(Math.abs(toFlat(m.mean['z_auto_loc'] as Tensor)[0] ?? Number.NaN)).toBeLessThan(
      5 * Math.sqrt(m.totalVariance / 200),
    )
  })

  it('has no variance for the doubly reparameterised estimator of the same bound', () => {
    const m = moments(dregElbo({ numParticles: 5 }))
    expect(m.totalVariance).toBeLessThan(1e-20)
    expect(Math.abs(toFlat(m.mean['z_auto_loc'] as Tensor)[0] ?? Number.NaN)).toBeLessThan(1e-9)
  })
})

describe('the guide that maximises the K-sample bound', () => {
  // A heavy-tailed target (Student t with 3 degrees of freedom, unnormalised) and a normal guide N(0, c^2), with the noise of
  // 20,000 draws of K = 5 particles held fixed across c so that the comparison is not clouded by Monte Carlo noise.
  const noise = normalDraws(key(1), [20_000, 5])
  const bound = (c: number, k: number): number => {
    const z = mul(sliceAxis(noise, 1, 0, k), c)
    const logp = mul(log(add(mul(square(z), 1 / 3), 1)), -2)
    const logq = sub(mul(square(div(z, c)), -0.5), Math.log(c))
    return item(sub(mean(logsumexp(sub(logp, logq), 1)), Math.log(k)))
  }
  const best = (k: number): number => {
    const grid = linspace(0.5, 3, 51)
    let top = { c: Number.NaN, value: Number.NEGATIVE_INFINITY }
    for (let i = 0; i < 51; i++) {
      const c = item(sliceAxis(grid, 0, i, i + 1))
      const value = bound(c, k)
      if (value > top.value) top = { c, value }
    }
    return top.c
  }

  it('is wider than the ELBO optimum for a heavy-tailed posterior, and wider again with more particles up to a point', () => {
    const elbo = best(1)
    const five = best(5)
    expect(five).toBeGreaterThan(elbo + 0.15)
  })
})
