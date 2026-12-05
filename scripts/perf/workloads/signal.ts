/**
 * The signal and time-series workloads: dynamic time warping, the matrix profile, the cross-correlation lag, the continuous wavelet
 * transform, a moving average, a median filter and the features of a time series, and the byte-pair encoding of a long word. The
 * signals are drawn from keys in the workload.
 */
import type { Tensor } from '../../../packages/engine/src/lib/tensor/index.ts'
import type { Use, Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'signal'

/** A sine of n samples (frequency in radians a sample) plus noise of the given scale. */
async function noisySine(use: Use, n: number, omega: number, noise: number, seed: number): Promise<Tensor> {
  const { add, arange, mul, sin } = await use('tensor')
  const { key, normal } = await use('random')
  return add(sin(mul(arange(n), omega)), normal(key(seed), [n], { scale: noise })) as Tensor
}

export const signalWorkloads: readonly Workload[] = [
  {
    id: 'signal/dtw-2000',
    group: g,
    title: 'dtw of two series of 2,000 samples (symmetric2, no window): distance and path',
    setup: async (use) => {
      const { dtw } = await use('signal')
      const x = await noisySine(use, 2000, 0.02, 0.2, 1)
      const y = await noisySine(use, 2000, 0.0215, 0.2, 2)
      return () => {
        const r = dtw(x, y)
        return { distance: r.distance, normalizedDistance: r.normalizedDistance, index1: r.index1, index2: r.index2 }
      }
    },
  },
  {
    id: 'signal/stump-2000',
    group: g,
    title: 'stump, the matrix profile of a series of 2,000 samples with windows of 50',
    setup: async (use) => {
      const { stump } = await use('timeseries')
      const x = await noisySine(use, 2000, 0.07, 0.3, 1)
      return () => {
        const mp = stump(x, 50)
        return { P: mp.P, I: mp.I }
      }
    },
  },
  {
    id: 'signal/cross-correlation-lag-8000',
    group: g,
    title: 'crossCorrelationLag of two noisy signals of 8,000 samples (the second delayed by 37), x 3',
    setup: async (use) => {
      const { crossCorrelationLag } = await use('signal')
      const { add, concat, sliceAxis, zeros } = await use('tensor')
      const { key, normal } = await use('random')
      const x = normal(key(1), [8000])
      const y = add(concat([zeros([37]), sliceAxis(x, 0, 0, 7963)]), normal(key(2), [8000], { scale: 0.5 }))
      return () => repeat(3, () => crossCorrelationLag(x, y))
    },
  },
  {
    id: 'signal/cwt-2000',
    group: g,
    title: 'cwt with the Morlet wavelet at 20 scales (3 to 60) of a signal of 2,000 samples',
    setup: async (use) => {
      const { cwt } = await use('signal')
      const { arange, mul, toFlat } = await use('tensor')
      const x = await noisySine(use, 2000, 0.15, 0.2, 1)
      const scales = toFlat(mul(arange(1, 21), 3))
      return () => cwt(x, scales, 'morl').coefficients.re
    },
    changes: 'the convolution of a scale of 100 samples or more is by the FFT (last bits)',
  },
  {
    id: 'signal/moving-average-500',
    group: g,
    title: 'movingAverage with a window of 500 on 32,768 samples, x 20',
    setup: async (use) => {
      const { movingAverage } = await use('signal')
      const { key, normal } = await use('random')
      const { add, cumsum } = await use('tensor')
      const x = add(cumsum(normal(key(1), [32768], { scale: 0.1 }), 0), normal(key(2), [32768]))
      return () => repeat(20, () => movingAverage(x, 500))
    },
    changes: 'windows of 16 samples and more are summed by a running sum (last bits)',
  },
  {
    id: 'signal/medfilt-101',
    group: g,
    title: 'medfilt with a window of 101 on 20,000 samples',
    setup: async (use) => {
      const { medfilt } = await use('signal')
      const x = await noisySine(use, 20000, 0.01, 0.5, 1)
      return () => medfilt(x, 101)
    },
  },
  {
    id: 'signal/time-series-features-3000',
    group: g,
    title: 'timeSeriesFeatures of a series of 3,000 samples (the efficient set)',
    setup: async (use) => {
      const { timeSeriesFeatures } = await use('timeseries')
      const { toFlat } = await use('tensor')
      const x = toFlat(await noisySine(use, 3000, 0.05, 0.4, 1))
      return () => {
        const f = timeSeriesFeatures(x)
        return { names: f.names, values: f.values }
      }
    },
    changes: 'the tensor sums add in the pairwise order (last bits)',
  },
  {
    id: 'signal/bpe-tokenize-long-word',
    group: g,
    title: 'bpeTokenize of one word of 3,000 characters with a model of 300 tokens trained on short words, x 5',
    setup: async (use) => {
      const { bpeTokenize, trainBpe } = await use('text/subword')
      const { key, randint } = await use('random')
      const { toFlat } = await use('tensor')
      const letters = 'abcdefgh'
      const word = (n: number, seed: number): string =>
        toFlat(randint(key(seed), [n], 0, letters.length))
          .map((i) => letters.charAt(i))
          .join('')
      const corpus = new Map<string, number>()
      for (let i = 0; i < 400; i++) corpus.set(word(7, 100 + i), 1 + (i % 5))
      const model = trainBpe(corpus, { vocabSize: 300 })
      const long = word(3000, 7)
      return () => repeat(5, () => bpeTokenize(model, long))
    },
  },
]
