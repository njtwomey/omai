import { describe, expect, it } from 'vitest'
import { decode, loadFixture } from '../../testing/golden.ts'
import { foldIn, key, permutation } from '../random/index.ts'
import { type Tensor, toArray, toFlat } from '../tensor/index.ts'
import { selfOrganisingMap, somAlgorithm, uMatrix } from './som.ts'

const fixture = loadFixture('manifold/som')
const cases = (fn: string) => fixture.cases.filter((c) => c.fn === fn)
const numberOf = (params: Readonly<Record<string, unknown>>, name: string): number =>
  Number(decode(params[name] as never))
const inputsOf = (c: { inputs: readonly unknown[] }): Tensor[] => c.inputs.map((v) => decode(v as never) as Tensor)
const outputOf = (c: { output: unknown }, name: string): Tensor =>
  decode((c.output as Record<string, never>)[name]) as Tensor

/** The position of a permutation among all of them in lexicographic order (the order of itertools.permutations). */
function lexicographicRank(order: ArrayLike<number>): number {
  const n = order.length
  let rank = 0
  for (let i = 0; i < n; i++) {
    let smaller = 0
    for (let j = i + 1; j < n; j++) if ((order[j] ?? 0) < (order[i] ?? 0)) smaller++
    rank = rank * (n - i) + smaller
  }
  return rank
}

function expectClose(got: readonly number[], want: readonly number[], rtol: number, atol: number, label: string): void {
  expect(got.length, label).toBe(want.length)
  for (const [i, v] of got.entries()) {
    const w = want[i] ?? Number.NaN
    expect(Math.abs(v - w), `${label}[${i}]: ${v} vs ${w}`).toBeLessThanOrEqual(atol + rtol * Math.abs(w))
  }
}

// The fixture holds the new weights for every order in which an epoch can visit the rows; the key of the step decides
// the order, so the step is checked against the entry of the order it drew.
describe('self-organising map: one epoch against the online rule written out in numpy', () => {
  for (const c of cases('epoch')) {
    it(c.name, () => {
      const [x, start] = inputsOf(c)
      const all = toArray(outputOf(c, 'weights')) as number[][]
      const grid: [number, number] = [numberOf(c.params, 'rows'), numberOf(c.params, 'cols')]
      const alg = somAlgorithm(x as Tensor, toArray(start as Tensor) as number[][], grid, {
        epochs: numberOf(c.params, 'epochs'),
        learningRate: numberOf(c.params, 'rate'),
        sigma: numberOf(c.params, 'sigma'),
      })
      const n = (x as Tensor).shape[0] ?? 0
      const seen = new Set<number>()
      for (let seed = 0; seed < 12; seed++) {
        const k = key(seed)
        const state = alg.step(alg.init(key(0)), { t: numberOf(c.params, 't'), key: k } as never)
        const rank = lexicographicRank(permutation(k, n).data)
        seen.add(rank)
        expectClose(state.weights.flat(), all[rank] ?? [], c.rtol, c.atol, `${c.name}/seed${seed}/order${rank}`)
      }
      expect(seen.size).toBeGreaterThan(6)
    })
  }
})

describe('self-organising map: two epochs from the start against every pair of orders', () => {
  for (const c of cases('twoEpochs')) {
    it(c.name, () => {
      const [x, start] = inputsOf(c)
      const all = toArray(outputOf(c, 'weights')) as number[][]
      const grid: [number, number] = [numberOf(c.params, 'rows'), numberOf(c.params, 'cols')]
      const alg = somAlgorithm(x as Tensor, toArray(start as Tensor) as number[][], grid, {
        epochs: numberOf(c.params, 'epochs'),
        learningRate: numberOf(c.params, 'rate'),
        sigma: numberOf(c.params, 'sigma'),
      })
      const n = (x as Tensor).shape[0] ?? 0
      const orders = all.length / 24
      expect(orders).toBe(24)
      for (let seed = 0; seed < 12; seed++) {
        const first = key(seed)
        const second = foldIn(key(seed), 1)
        let state = alg.init(key(0))
        state = alg.step(state, { t: 0, key: first } as never)
        state = alg.step(state, { t: 1, key: second } as never)
        const rank =
          lexicographicRank(permutation(first, n).data) * orders + lexicographicRank(permutation(second, n).data)
        expectClose(state.weights.flat(), all[rank] ?? [], c.rtol, c.atol, `${c.name}/seed${seed}/pair${rank}`)
      }
    })
  }
})

// Four well-separated blobs on a two by two grid: the prototypes are the k-means centres, within what the last learning
// rate leaves, and the quantisation error is that of k-means plus a little.
describe('self-organising map against k-means on well-separated blobs', () => {
  for (const c of cases('blobs')) {
    it(c.name, () => {
      const [x] = inputsOf(c)
      const centroids = toArray(outputOf(c, 'centroids')) as number[][]
      const error = toFlat(outputOf(c, 'error'))[0] ?? Number.NaN
      const fit = selfOrganisingMap
        .with({
          rows: numberOf(c.params, 'rows'),
          cols: numberOf(c.params, 'cols'),
          epochs: numberOf(c.params, 'epochs'),
          learningRate: 0.5,
        })
        .fit({ x: x as Tensor }, { key: key(1) })
      const taken = new Set<number>()
      for (const w of fit.params.weights) {
        const gaps = centroids.map((m) => Math.hypot((w[0] ?? 0) - (m[0] ?? 0), (w[1] ?? 0) - (m[1] ?? 0)))
        const nearest = gaps.indexOf(Math.min(...gaps))
        expect(gaps[nearest] ?? Number.POSITIVE_INFINITY).toBeLessThan(0.4)
        taken.add(nearest)
      }
      expect(taken.size).toBe(centroids.length)
      expect(fit.params.quantisationError).toBeGreaterThanOrEqual(error * 0.999)
      expect(fit.params.quantisationError).toBeLessThan(error * 1.5)
    })
  }
})

describe('U-matrix against pairwise distances in scipy', () => {
  for (const c of cases('umatrix')) {
    it(c.name, () => {
      const [w] = inputsOf(c)
      const got = uMatrix(toArray(w as Tensor) as number[][], [numberOf(c.params, 'rows'), numberOf(c.params, 'cols')])
      expectClose(got.flat(), Array.from(toFlat(decode(c.output as never) as Tensor)), c.rtol, c.atol, c.name)
    })
  }
})
