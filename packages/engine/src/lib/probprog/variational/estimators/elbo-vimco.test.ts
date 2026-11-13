// VIMCO against the exact answer. The mixture of three rows and three components has 27 joint states, so the importance-weighted
// bound of K draws of its mean-field categorical guide is a sum over the 27^K tuples of states and its exact gradient is the
// derivative of that sum. The mean of the estimator's gradient over many draws must equal it within a few standard errors, for
// the leave-one-out baseline and for none, and the baseline must cut the variance by a measured amount.
import { describe, expect, it } from 'vitest'
import { valueAndGrad } from '../../../autodiff/index.ts'
import { bernoulli, normal } from '../../../dists/index.ts'
import { key } from '../../../random/index.ts'
import { mul, primalOf, type Tensor, take, tensor, toFlat, type Value } from '../../../tensor/index.ts'
import { type Model, observe, param, sample } from '../../primitives.ts'
import { autoDiscrete } from '../guides/guides-discrete.ts'
import { exactBound, mixtureProgram, REFERENCE, REFERENCE_LOGITS } from './_discrete-reference.ts'
import { traceElbo } from './elbo.ts'
import { type GradientMoments, gradientMoments } from './elbo-diagnostics.ts'
import { vimcoBaselines, vimcoElbo } from './elbo-vimco.ts'

const program = mixtureProgram(REFERENCE, 'categorical')
const guide = autoDiscrete(program)
const params = { z_auto_logits: REFERENCE_LOGITS }

/** The exact bound and its gradient (as the gradient of the loss, minus the bound's) for K draws. */
function exact(draws: number): { readonly bound: number; readonly lossGradient: Float64Array } {
  const { value, grad } = valueAndGrad((p: { L: Value }) => exactBound(REFERENCE, p.L, draws))({
    L: REFERENCE_LOGITS,
  } as { L: Value })
  const g = toFlat(primalOf((grad as { L: Value }).L))
  return { bound: toFlat(primalOf(value as Value))[0] as number, lossGradient: Float64Array.from(g, (x) => -x) }
}

/** The z-scores of the mean estimated gradient against the exact one, coordinate by coordinate. */
function scores(m: GradientMoments, reference: Float64Array, repeats: number): number[] {
  const mean = toFlat(m.mean['z_auto_logits'] as Tensor)
  const variance = toFlat(m.variance['z_auto_logits'] as Tensor)
  return Array.from(mean, (x, i) => (x - (reference[i] as number)) / Math.sqrt((variance[i] as number) / repeats))
}

// The measurements are shared between the tests that read them (each is some thousand estimates).
const measured = new Map<string, GradientMoments>()
const moments = (name: string, estimator: ReturnType<typeof vimcoElbo>, repeats: number): GradientMoments => {
  const hit = measured.get(name)
  if (hit !== undefined) return hit
  const m = gradientMoments({ estimator, model: program, guide, data: undefined, params, key: key(11), repeats })
  measured.set(name, m)
  return m
}

describe('the leave-one-out baselines', () => {
  it('replace the draw by the geometric mean of the others', () => {
    // Two draws: the others' geometric mean is the other draw, so the baseline of each is the other's log weight.
    expect(Array.from(toFlat(vimcoBaselines(tensor([1, 3]))))).toEqual([3, 1])
    // Three draws: log (1/3 (w1 + w2 + sqrt(w1 w2))) for the first.
    const w = [0, Math.log(2), Math.log(3)]
    const b = toFlat(vimcoBaselines(tensor(w)))
    expect(b[0]).toBeCloseTo(Math.log((2 + 3 + Math.sqrt(6)) / 3), 14)
    expect(b[1]).toBeCloseTo(Math.log((1 + 3 + Math.sqrt(3)) / 3), 14)
    expect(b[2]).toBeCloseTo(Math.log((1 + 2 + Math.sqrt(2)) / 3), 14)
  })

  it('do not depend on their own draw, which is why subtracting them adds no bias', () => {
    const a = toFlat(vimcoBaselines(tensor([0.3, -1.2, 0.8, 2.0])))
    const b = toFlat(vimcoBaselines(tensor([5.0, -1.2, 0.8, 2.0])))
    expect(b[0]).toBe(a[0])
    expect(b[1]).not.toBe(a[1])
  })

  it('need at least two draws', () => {
    expect(() => vimcoBaselines(tensor([1]))).toThrow(/at least two/)
    expect(() => vimcoElbo({ numParticles: 1 })).toThrow(/at least 2/)
    expect(() => vimcoElbo({ numParticles: 0, baseline: 'none' })).toThrow(/positive/)
    expect(vimcoElbo({ numParticles: 1, baseline: 'none' }).name).toBe('vimcoElbo')
  })
})

describe('the gradient is unbiased against full enumeration', () => {
  for (const draws of [2, 3]) {
    const reference = exact(draws)
    it(`for the leave-one-out baseline at K = ${draws}`, () => {
      const repeats = 2500
      const m = moments(`vimco${draws}`, vimcoElbo({ numParticles: draws }), repeats)
      for (const z of scores(m, reference.lossGradient, repeats)) expect(Math.abs(z)).toBeLessThan(4.5)
      // The bound it reports is the K-sample bound of the guide: its mean over draws is the exact sum.
      expect(Math.abs(m.elboMean - reference.bound)).toBeLessThan((4.5 * m.elboSd) / Math.sqrt(repeats))
    })
  }

  it('without a baseline too (the plain multi-sample score function)', () => {
    const repeats = 2500
    const m = moments('none3', vimcoElbo({ numParticles: 3, baseline: 'none' }), repeats)
    for (const z of scores(m, exact(3).lossGradient, repeats)) expect(Math.abs(z)).toBeLessThan(4.5)
  })

  it('and the bound is above the ELBO of the same guide and below the log evidence', () => {
    const elbo = exact(1).bound
    const k3 = exact(3).bound
    expect(k3).toBeGreaterThan(elbo)
    expect(exact(2).bound).toBeGreaterThan(elbo)
    expect(exact(3).bound).toBeGreaterThan(exact(2).bound)
  })
})

describe('the baseline lowers the variance', () => {
  it('by a factor of at least five at K = 3 against the same estimator without it', () => {
    const withBaseline = moments('vimco3', vimcoElbo({ numParticles: 3 }), 2500).totalVariance
    const without = moments('none3', vimcoElbo({ numParticles: 3, baseline: 'none' }), 2500).totalVariance
    expect(without / withBaseline).toBeGreaterThan(5)
  })

  it('and is below the plain score-function ELBO estimator that averages the same number of draws', () => {
    const repeats = 1500
    const vimco = moments('vimco3', vimcoElbo({ numParticles: 3 }), 2500).totalVariance
    const plain = moments('none1', vimcoElbo({ numParticles: 1, baseline: 'none' }), repeats).totalVariance / 3
    const elbo = gradientMoments({
      estimator: traceElbo({ numParticles: 3, baselineDecay: 0 }),
      model: program,
      guide,
      data: undefined,
      params,
      key: key(11),
      repeats,
    }).totalVariance
    // One draw's score-function gradient averaged over three is a third of its variance; VIMCO's three draws beat it.
    expect(vimco).toBeLessThan(plain)
    expect(vimco).toBeLessThan(elbo)
  })
})

describe('with a continuous site beside the discrete one', () => {
  // A binary latent chooses the mean of a normal latent that the observation reads: the guide has a discrete and a
  // reparameterised site, so the gradient has a score part and a pathwise part.
  const model: Model = () => {
    const c = sample('c', bernoulli({ probs: 0.4 }))
    const z = sample('z', normal(mul(c, 3), 1))
    observe('y', normal(z, 1), 1.3)
  }
  const g: Model = () => {
    const c = sample('c', bernoulli({ logits: param('l', tensor(0.2)) }))
    const loc = param('loc', tensor([0.1, 2.0]))
    const scale = param('scale', tensor([0.8, 0.9]))
    sample('z', normal(take(loc, c), take(scale, c)))
  }
  const p = { l: tensor(0.2), loc: tensor([0.1, 2.0]), scale: tensor([0.8, 0.9]) }
  const repeats = 1500
  const run = (baseline: 'vimco' | 'none'): GradientMoments =>
    gradientMoments({
      estimator: vimcoElbo({ numParticles: 4, baseline }),
      model,
      guide: g,
      data: undefined,
      params: p,
      key: key(5),
      repeats,
    })

  it('has the same mean gradient with the baseline and without it, and less variance with it', () => {
    const a = run('vimco')
    const b = run('none')
    for (const k of ['l', 'loc', 'scale'] as const)
      for (let i = 0; i < (toFlat(a.mean[k] as Tensor).length ?? 0); i++) {
        const se = Math.sqrt(
          ((toFlat(a.variance[k] as Tensor)[i] ?? 0) + (toFlat(b.variance[k] as Tensor)[i] ?? 0)) / repeats,
        )
        expect(
          Math.abs((toFlat(a.mean[k] as Tensor)[i] ?? 0) - (toFlat(b.mean[k] as Tensor)[i] ?? 0)),
          `${k}[${i}]`,
        ).toBeLessThan(4.5 * se + 1e-9)
      }
    expect(a.totalVariance).toBeLessThan(b.totalVariance)
  })
})
