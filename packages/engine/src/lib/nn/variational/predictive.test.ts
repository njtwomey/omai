import { describe, expect, it } from 'vitest'
import { expectClose } from '../../../testing/close.ts'
import { key } from '../../random/index.ts'
import { add, matmul, mul, softmax, square, tensor, toFlat, transpose, type Value } from '../../tensor/index.ts'
import { BayesLinear } from './bayes-linear.ts'
import { bayesianMlp } from './bayes-network.ts'
import { categoricalLikelihood, gaussianLikelihood } from './elbo.ts'
import { mcPredictive, summarisePredictions } from './predictive.ts'

describe('the summary of sampled outputs', () => {
  it('splits the Gaussian predictive variance by the law of total variance', () => {
    // two draws at two inputs: the means 1 and 3 (variance 2 with one degree of freedom lost), 0 and 0
    const s = summarisePredictions(
      gaussianLikelihood({ noise: 0.5 }),
      tensor([
        [[1], [0]],
        [[3], [0]],
      ]),
    )
    expect(s.samples).toBe(2)
    expectClose(s.mean, [2, 0], 1e-14)
    expectClose(s.epistemic, [2, 0], 1e-14)
    expectClose(s.aleatoric, [0.25, 0.25], 1e-14)
    expectClose(s.variance, [2.25, 0.25], 1e-14)
    expectClose(s.sd, [1.5, 0.5], 1e-14)
    expect(s.entropy).toBeUndefined()
    expect(() => summarisePredictions(gaussianLikelihood({ noise: 1 }), tensor([[[1]]]))).toThrow(/at least two draws/)
  })

  it('uses the learned noise columns of the output for the aleatoric part', () => {
    const noisy = tensor([[[1, Math.log(0.2)]], [[3, Math.log(0.4)]]])
    const s = summarisePredictions(gaussianLikelihood(), noisy)
    expectClose(s.aleatoric, [(0.04 + 0.16) / 2], 1e-12)
    expectClose(s.mean, [2], 1e-14)
  })

  it('gives class probabilities, their entropy and the mutual information of the label and the weights', () => {
    // two draws that disagree completely: probabilities (1, 0) and (0, 1) up to the logit scale
    const big = 30
    const s = summarisePredictions(categoricalLikelihood(), tensor([[[big, 0]], [[0, big]]]))
    expectClose(s.mean, [0.5, 0.5], 1e-12)
    expect(item0(s.entropy as Value)).toBeCloseTo(Math.LN2, 10)
    // the average entropy of the draws is zero, so all the entropy is epistemic
    expect(item0(s.mutualInformation as Value)).toBeCloseTo(Math.LN2, 10)
    // draws that agree: no mutual information
    const agree = summarisePredictions(categoricalLikelihood(), tensor([[[1, 2, 3]], [[1, 2, 3]]]))
    expect(Math.abs(item0(agree.mutualInformation as Value))).toBeLessThan(1e-12)
    expectClose(agree.mean, softmax(tensor([[1, 2, 3]]), -1), 1e-14)
    expectClose(agree.epistemic, [0, 0, 0], 1e-14)
  })
})

describe('the Monte Carlo predictive of a network', () => {
  const layer = new BayesLinear(2, 1, { key: key(0), initialScale: 0.3, estimator: 'local' })
  const x = tensor([
    [1, -2],
    [0.5, 0.5],
  ])
  const likelihood = gaussianLikelihood({ noise: 0.1 })

  it('has the mean and the variance of the pre-activation of a linear layer', () => {
    const q = layer.posterior(layer.params)
    const mean = add(matmul(x, transpose(q.weightMean)), q.biasMean as Value)
    const variance = add(matmul(square(x), transpose(square(q.weightScale))), square(q.biasScale as Value))
    for (const estimator of ['weight', 'local', 'flipout'] as const) {
      const l = new BayesLinear(2, 1, { key: key(0), initialScale: 0.3, estimator })
      const p = mcPredictive(l, l.params, x, { likelihood, samples: 4000, key: key(1) })
      const m = toFlat(p.mean)
      const v = toFlat(p.epistemic)
      for (const [i, expected] of toFlat(mean).entries()) {
        expect(Math.abs((m[i] as number) - expected), `${estimator} mean`).toBeLessThan(
          5 * Math.sqrt((toFlat(variance)[i] as number) / 4000),
        )
        expect(Math.abs((v[i] as number) / (toFlat(variance)[i] as number) - 1), `${estimator} variance`).toBeLessThan(
          0.15,
        )
      }
      expectClose(p.variance, add(p.epistemic, mul(p.aleatoric, 1)), 1e-14)
    }
  })

  it('is reproducible from its key and refuses fewer than two draws', () => {
    const net = bayesianMlp([2, 3, 1], { key: key(2) })
    const a = mcPredictive(net, net.params, x, { likelihood, samples: 5, key: key(3) })
    const b = mcPredictive(net, net.params, x, { likelihood, samples: 5, key: key(3) })
    const c = mcPredictive(net, net.params, x, { likelihood, samples: 5, key: key(4) })
    expect(toFlat(a.mean)).toEqual(toFlat(b.mean))
    expect(toFlat(a.mean)).not.toEqual(toFlat(c.mean))
    expect(() => mcPredictive(net, net.params, x, { likelihood, samples: 1 })).toThrow(/at least 2/)
  })

  it('collapses to the posterior mean network when the scales are tiny', () => {
    const net = bayesianMlp([2, 3, 1], { key: key(2), initialScale: 1e-9 })
    const p = mcPredictive(net, net.params, x, { likelihood, samples: 4, key: key(3) })
    expectClose(p.mean, net.forward(x, { train: false }) as Value, 1e-7)
    expect(Math.max(...toFlat(p.epistemic))).toBeLessThan(1e-12)
  })
})

const item0 = (t: Value): number => toFlat(t)[0] as number
