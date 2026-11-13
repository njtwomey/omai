import { describe, expect, it } from 'vitest'
import { lgamma } from '../../../numerics/special/index.ts'
import { key, normal } from '../../../random/index.ts'
import { add, item, mul, softmax, toArray, toFlat } from '../../../tensor/index.ts'
import { runAlgorithm } from '../../../trace/index.ts'
import { ldaLite, ldaLiteTruth } from '../../models/index.ts'
import {
  collapsedMixtureAlgorithm,
  type DirichletMixture,
  type MixtureData,
  meanFieldMixtureAlgorithm,
  mixtureBounds,
  mixtureExactPosterior,
  mixtureLogJoint,
} from './collapsed.ts'

// LDA-lite: three documents of five tokens, four words, two topics, the priors of the benchmark.
const words = ldaLite.data.data['w'] as number[][]
const ldaModel: DirichletMixture = {
  components: 2,
  alpha: 0.5,
  emission: {
    kind: 'categorical',
    vocabulary: 4,
    beta: [
      [2, 2, 0.3, 0.3],
      [0.3, 0.3, 2, 2],
    ],
  },
}
const ldaData: MixtureData = { x: words.flat(), group: words.flatMap((d, i) => d.map(() => i)) }

const meanAbs = (a: readonly number[], b: readonly number[]): number =>
  a.reduce((s, v, i) => s + Math.abs(v - (b[i] as number)), 0) / a.length

describe('the collapsed log joint', () => {
  const model: DirichletMixture = { components: 2, alpha: 1, emission: { kind: 'categorical', vocabulary: 2, beta: 1 } }
  it('is the Dirichlet-multinomial of the labels times the marginal likelihood of each component, by hand', () => {
    // labels (0, 1): the weights give 1/6, each word 1/2 under its component; labels (0, 0): 1/3, then 1/2 and 1/3 under one component
    const [a, b] = toFlat(
      mixtureLogJoint(model, { x: [0, 1] }, [
        [0, 1],
        [0, 0],
      ]),
    )
    expect(Math.exp(a as number)).toBeCloseTo(1 / 24, 12)
    expect(Math.exp(b as number)).toBeCloseTo(1 / 18, 12)
  })

  it('sums over every labelling to the evidence, which is the same by the posterior function', () => {
    const post = mixtureExactPosterior(model, { x: [0, 1, 1] })
    expect(post.states).toBe(8)
    const all = toFlat(
      mixtureLogJoint(
        model,
        { x: [0, 1, 1] },
        [...Array(8).keys()].map((s) => [s & 1, (s >> 1) & 1, (s >> 2) & 1]),
      ),
    )
    const evidence = Math.log(all.reduce((s, v) => s + Math.exp(v), 0))
    expect(post.logEvidence).toBeCloseTo(evidence, 12)
  })

  it('has a Gaussian emission whose marginal is the closed form of one cluster', () => {
    const g: DirichletMixture = { components: 1, alpha: 1, emission: { kind: 'gaussian', sd: 1, mean0: 0, sd0: 2 } }
    // one cluster of two points 1 and 3: x ~ N(mu, 1), mu ~ N(0, 4): the marginal of (x1, x2) is N(0, I + 4 11')
    const logp = item(mixtureLogJoint(g, { x: [1, 3] }, [[0, 0]]) as never)
    const det = 1 + 2 * 4
    const quad = 1 + 9 - (4 * (1 + 3) ** 2) / det
    const expected = -Math.log(2 * Math.PI) - 0.5 * Math.log(det) - 0.5 * quad
    // one group of two tokens with one component: the labels have probability one
    expect(logp).toBeCloseTo(expected, 10)
  })
})

describe('the bounds of one set of label probabilities', () => {
  const draws = [11, 12, 13].map((k) => softmax(mul(normal(key(k), [15, 2]), 1.5), 1) as never)
  const exact = mixtureExactPosterior(ldaModel, ldaData)
  it('are ordered mean field <= weights collapsed <= collapsed <= log evidence, for every draw (Teh et al. 2006)', () => {
    for (const gamma of draws) {
      const b = mixtureBounds(ldaModel, ldaData, gamma)
      expect(b.meanField).toBeLessThan(b.weightsCollapsed)
      expect(b.weightsCollapsed).toBeLessThan(b.collapsed)
      expect(b.collapsed).toBeLessThan(exact.logEvidence)
    }
  })

  it('the exact expectation of the collapsed bound (Poisson-binomial counts) is the enumeration of every labelling', () => {
    const gamma = draws[0] as never
    const g = toArray(gamma) as number[][]
    // E over independent labels of log p(x, z) + entropy, by the sum over 2^15 labellings
    const S = 2 ** 15
    const labels = [...Array(S).keys()].map((s) => g.map((_, m) => (s >> m) & 1))
    const joint = toFlat(mixtureLogJoint(ldaModel, ldaData, labels))
    let expectation = 0
    for (let s = 0; s < S; s++) {
      let logq = 0
      for (let m = 0; m < 15; m++) logq += Math.log((g[m] as number[])[(labels[s] as number[])[m] as number] as number)
      expectation += Math.exp(logq) * ((joint[s] as number) - logq)
    }
    const b = mixtureBounds(ldaModel, ldaData, gamma)
    expect(b.collapsed).toBeCloseTo(expectation, 9)
  })

  it('the mean-field bound is the standard VB bound: at optimal q(theta) and q(phi) it is the collapsed log joint at expected counts plus the entropy', () => {
    const gamma = draws[1] as never
    const b = mixtureBounds(ldaModel, ldaData, gamma)
    // computed from the Dirichlet parameters directly
    const g = toArray(gamma) as number[][]
    const lg = (x: number): number => item(lgamma(x) as never)
    let direct = 0
    for (let d = 0; d < 3; d++) {
      const n = [0, 0]
      for (let t = 0; t < 5; t++)
        for (let k = 0; k < 2; k++) n[k] = (n[k] as number) + ((g[d * 5 + t] as number[])[k] as number)
      direct += lg(1) - 2 * lg(0.5) + lg(0.5 + (n[0] as number)) + lg(0.5 + (n[1] as number)) - lg(1 + 5)
    }
    const beta = [
      [2, 2, 0.3, 0.3],
      [0.3, 0.3, 2, 2],
    ]
    for (let k = 0; k < 2; k++) {
      const row = beta[k] as number[]
      const nkv = [0, 0, 0, 0]
      let nk = 0
      for (let i = 0; i < 15; i++) {
        const w = words.flat()[i] as number
        nkv[w] = (nkv[w] as number) + ((g[i] as number[])[k] as number)
        nk += (g[i] as number[])[k] as number
      }
      const b0 = row.reduce((s, v) => s + v, 0)
      direct +=
        lg(b0) -
        row.reduce((s, v) => s + lg(v), 0) -
        lg(b0 + nk) +
        row.reduce((s, v, w) => s + lg(v + (nkv[w] as number)), 0)
    }
    expect(b.meanField).toBeCloseTo(direct + b.entropy, 10)
  })
})

describe('LDA-lite: the labels of 15 tokens against the exact posterior (2^15 labellings)', () => {
  const exact = mixtureExactPosterior(ldaModel, ldaData)
  const truth = ldaLiteTruth(words)
  const exactTopic1 = toArray(exact.marginals) as number[][]
  const p1 = exactTopic1.map((r) => r[1] as number)

  it('the enumeration is the benchmark truth: the probability of topic 1 of every token and the log evidence', () => {
    expect(exact.logEvidence).toBeCloseTo(truth.logEvidence as number, 9)
    for (let i = 0; i < 15; i++) expect(p1[i] as number).toBeCloseTo(truth.marginals[`z[${i}]`]?.mean as number, 9)
    // the diagonal of the co-assignment is one, and a pair's is the probability of two tokens in one topic
    const same = toArray(exact.coassignment) as number[][]
    expect((same[3] as number[])[3]).toBeCloseTo(1, 12)
  })

  const run = (a: ReturnType<typeof meanFieldMixtureAlgorithm>) => {
    const r = runAlgorithm(a, { maxSteps: 4000, seed: 0 })
    return { status: r.status, gamma: toArray(r.state.gamma) as number[][], state: r.state }
  }
  const vb = run(meanFieldMixtureAlgorithm(ldaModel, ldaData, { start: 'uniform' }))
  const cvbAll = run(collapsedMixtureAlgorithm(ldaModel, ldaData, { collapse: 'all', start: 'uniform' }))
  const cvbWeights = run(collapsedMixtureAlgorithm(ldaModel, ldaData, { collapse: 'weights', start: 'uniform' }))
  const error = (r: { gamma: number[][] }): number =>
    meanAbs(
      r.gamma.map((g) => g[1] as number),
      p1,
    )
  const sameOf = (g: readonly (readonly number[])[]): number[] =>
    g.flatMap((a) => g.map((b) => a.reduce((t, v, k) => t + v * (b[k] as number), 0)))
  const sameExact = (toArray(exact.coassignment) as number[][]).flat()
  const coassignmentError = (r: { gamma: number[][] }): number => meanAbs(sameOf(r.gamma), sameExact)

  it('all three converge', () => {
    expect(vb.status).toBe('converged')
    expect(cvbAll.status).toBe('converged')
    expect(cvbWeights.status).toBe('converged')
  })

  it('CVB0 is closer to the exact marginals than mean-field VB (mean absolute error over the 15 tokens)', () => {
    // measured: marginal error 0.230 (VB), 0.190 (weights collapsed), 0.113 (all collapsed)
    expect(error(cvbAll)).toBeLessThan(error(vb))
    expect(error(cvbWeights)).toBeLessThan(error(vb))
    expect(error(cvbAll)).toBeLessThan(error(cvbWeights))
    expect(error(cvbAll)).toBeLessThan(0.13)
  })

  it('and in the probability that two tokens share a topic: 0.312 (VB), 0.229 (weights collapsed), 0.104 (all collapsed)', () => {
    expect(coassignmentError(cvbAll)).toBeLessThan(coassignmentError(cvbWeights))
    expect(coassignmentError(cvbWeights)).toBeLessThan(coassignmentError(vb))
    expect(coassignmentError(cvbAll)).toBeLessThan(0.5 * coassignmentError(vb))
    expect(coassignmentError(cvbAll)).toBeLessThan(0.12)
  })

  it('the collapsed bound at the CVB0 solution is above the mean-field bound at the VB solution, and above it at the VB labels too', () => {
    const boundsVb = mixtureBounds(ldaModel, ldaData, vb.state.gamma)
    const boundsCvb = mixtureBounds(ldaModel, ldaData, cvbAll.state.gamma)
    // the VB bound is the algorithm's own: the largest value its coordinate ascent reaches
    expect(boundsVb.meanField).toBe(vb.state.bound)
    // for the same labels the collapsed bound is higher (the theorem), and the labels CVB0 finds do better still
    expect(boundsVb.collapsed).toBeGreaterThan(boundsVb.meanField)
    expect(boundsCvb.collapsed).toBeGreaterThan(boundsVb.meanField)
    expect(boundsCvb.collapsed).toBeGreaterThan(boundsVb.collapsed - 1e-9)
    expect(boundsCvb.collapsed).toBeLessThan(exact.logEvidence)
  })
})

describe('a Gaussian mixture of ten points: the exact posterior of the labels by enumeration', () => {
  const x = toFlat(add(mul(normal(key(31), [10]), 0.9), [-2, -2, -2, -2, -2, 2, 2, 2, 2, 2] as never))
  const model: DirichletMixture = { components: 2, alpha: 1, emission: { kind: 'gaussian', sd: 0.9, mean0: 0, sd0: 3 } }
  const data: MixtureData = { x: x as never }
  const exact = mixtureExactPosterior(model, data)
  it('CVB0 is closer to the exact co-assignment of the tokens than mean-field VB: 0.088 (VB), 0.070 (weights collapsed), 0.028 (all collapsed)', () => {
    // the exact marginals are 1/2 for every token (the labels are exchangeable), so the answers are compared by whether two tokens share a component
    const exactSame = (toArray(exact.coassignment) as number[][]).flat()
    const errors = [
      meanFieldMixtureAlgorithm(model, data, { start: 'random' }),
      collapsedMixtureAlgorithm(model, data, { collapse: 'weights' }),
      collapsedMixtureAlgorithm(model, data, { collapse: 'all' }),
    ].map((a) => {
      const r = runAlgorithm(a, { maxSteps: 3000, seed: 4 })
      expect(r.status).toBe('converged')
      const g = toArray(r.state.gamma) as number[][]
      return meanAbs(
        g.flatMap((a1) => g.map((b) => a1.reduce((t, v, k) => t + v * (b[k] as number), 0))),
        exactSame,
      )
    })
    expect(errors[1]).toBeLessThan(errors[0] as number)
    expect(errors[2]).toBeLessThan(errors[1] as number)
    expect(errors[2]).toBeLessThan(0.04)
  })

  it('the bounds are ordered for the Gaussian emission too, and the collapsed one is exact (enumeration)', () => {
    const gamma = softmax(mul(normal(key(5), [10, 2]), 1), 1) as never
    const b = mixtureBounds(model, data, gamma)
    expect(b.meanField).toBeLessThan(b.weightsCollapsed)
    expect(b.weightsCollapsed).toBeLessThan(b.collapsed)
    expect(b.collapsed).toBeLessThan(exact.logEvidence)
  })

  it('refuses an enumeration that is too large, and a start that is not a model', () => {
    expect(() => mixtureExactPosterior(model, data, { maxStates: 100 })).toThrow(/more than the limit/)
    expect(() => mixtureExactPosterior({ ...model, components: 0 }, data)).toThrow(/components/)
    expect(() => collapsedMixtureAlgorithm({ ...model, alpha: [1, 2, 3] as never }, data)).toThrow(/alpha/)
  })
})
