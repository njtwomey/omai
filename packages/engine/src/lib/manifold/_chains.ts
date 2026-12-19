// Private: the query chain the embeddings share and the verbs that read its answer. A row is placed at the
// inverse-distance weighted mean of the embeddings of its nearest training rows, or at the fitted embedding of a training
// row it equals.

import { type Chain, matrixView, type TransformerAnswers } from '../estimator/index.ts'
import { fromStorage, type Tensor, type TensorLike } from '../tensor/index.ts'
import type { EmbeddingParams, EmbeddingVerbs } from './_support.ts'
import type { EmbeddingPredictChannels } from './channels.ts'

/** One near training row of a query. */
interface Near {
  readonly j: number
  readonly dist: number
}

/**
 * The query chain of an embedding of the training rows: an exact training row gets its fitted embedding; any other row
 * the mean of the embeddings of its `k` nearest training rows weighted by inverse distance (an out-of-sample extension
 * that none of these methods has in closed form).
 *
 * @param p - The parameters.
 * @param k - Neighbours used for new rows (default 5).
 * @returns The chain.
 */
export function embeddingChain(p: EmbeddingParams, k = 5): Chain<TransformerAnswers, EmbeddingPredictChannels> {
  const d = p.data[0]?.length ?? 0
  const e = p.embedding[0]?.length ?? 0
  const kept = Math.min(k, p.data.length)
  return (x, step) => {
    const nearest = step('neighbours', (): Near[][] => {
      const m = matrixView(x, 'transform', { nFeatures: d })
      return Array.from({ length: m.n }, (_, i) => {
        const near: Near[] = []
        for (const [j, row] of p.data.entries()) {
          let s = 0
          for (let q = 0; q < d; q++) s += ((m.data[i * d + q] ?? 0) - (row[q] ?? 0)) ** 2
          near.push({ j, dist: Math.sqrt(s) })
        }
        near.sort((a, b) => a.dist - b.dist || a.j - b.j)
        return near.slice(0, kept)
      })
    })
    // The inverse distances of each query, or none for a query that equals a training row.
    const inverse = step('weights', () =>
      nearest().map((top) => ((top[0]?.dist ?? 1) === 0 ? undefined : top.map((t) => 1 / t.dist))),
    )
    const transformed = step('transformed', () => {
      const out = new Float64Array(nearest().length * e)
      for (const [i, top] of nearest().entries()) {
        const w = inverse()[i]
        if (w === undefined) {
          for (let c = 0; c < e; c++) out[i * e + c] = p.embedding[top[0]?.j ?? 0]?.[c] ?? 0
          continue
        }
        const total = w.reduce((a, v) => a + v, 0)
        for (let c = 0; c < e; c++)
          out[i * e + c] = top.reduce((a, t, r) => a + (w[r] ?? 0) * (p.embedding[t.j]?.[c] ?? 0), 0) / total
      }
      return fromStorage(out, [nearest().length, e], 'float64')
    })
    const shape = (): [number, number] => [nearest().length, kept]
    return {
      answers: { transformed },
      channels: {
        'query/neighbours': step('query/neighbours', () => {
          const ids = Int32Array.from(nearest().flatMap((top) => top.map((t) => t.j)))
          return fromStorage(ids, shape(), 'int32') as Tensor<'int32'>
        }),
        'query/distances': step('query/distances', () => {
          const dist = Float64Array.from(nearest().flatMap((top) => top.map((t) => t.dist)))
          return fromStorage(dist, shape(), 'float64') as Tensor<'float64'>
        }),
        'query/weights': step('query/weights', () => {
          const shares = inverse().flatMap((w) => {
            if (w === undefined) return Array.from({ length: kept }, (_, r) => (r === 0 ? 1 : 0))
            const total = w.reduce((a, v) => a + v, 0)
            return w.map((v) => v / total)
          })
          return fromStorage(Float64Array.from(shares), shape(), 'float64') as Tensor<'float64'>
        }),
      },
    }
  }
}

/**
 * The verbs of a fitted embedding.
 *
 * @param p - The parameters.
 * @param prefix - The output feature prefix.
 * @param query - The chain of {@link embeddingChain}, unobserved.
 * @returns The verbs.
 */
export function embeddingVerbs(
  p: EmbeddingParams,
  prefix: string,
  query: (x: TensorLike) => { readonly answers: { readonly transformed: () => Tensor } },
): EmbeddingVerbs {
  const e = p.embedding[0]?.length ?? 0
  return {
    transform: (x) => query(x).answers.transformed(),
    nFeaturesIn: p.data[0]?.length ?? 0,
    featureNamesOut: () => Array.from({ length: e }, (_, c) => `${prefix}${c}`),
  }
}
