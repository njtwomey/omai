import { describe, expect, it } from 'vitest'
import { key, normal, randint, split } from '../../random/index.ts'
import {
  add,
  arange,
  div,
  floor,
  mean,
  mod,
  mul,
  slice,
  square,
  stack,
  sub,
  sum,
  tensor,
  toFlat,
} from '../../tensor/index.ts'
import { runAlgorithm } from '../../trace/index.ts'
import { codePrefixTree, kmeansCodebook, residualQuantiser, residualQuantiserAlgorithm } from './quantisation.ts'

// Four coarse places forty apart, each with the same four fine offsets one apart: two levels of four codewords.
const n = 64
const i = arange(n)
const coarse = mul(mod(i, 4), 40)
const fine = mod(floor(div(i, 4)), 4)
const x = stack([add(coarse, fine), mul(coarse, 0.5)], 1)

const error = (a: unknown, b: unknown): number => toFlat(mean(sum(square(sub(a as never, b as never)), 1)))[0] as number

describe('residual quantisation', () => {
  it('recovers a two-level structure exactly and names the coarse place first', () => {
    const rq = residualQuantiser(x, { levels: 2, codewords: 4, key: key(1) })
    const codes = rq.encode(x)
    expect(error(rq.decode(codes), x)).toBeLessThan(1e-18)
    expect(rq.distortionByLevel[1]).toBeLessThan(1e-18)
    // Points of one coarse place share their first code, and no two places do.
    const first = toFlat(slice(codes, [0, 0], [n, 1]))
    expect(new Set(first.filter((_, r) => r % 4 === 0)).size).toBe(1)
    expect(new Set([first[0], first[1], first[2], first[3]]).size).toBe(4)
    const tree = codePrefixTree(codes)
    expect(tree.filter((g) => g.depth === 1).map((g) => g.count)).toEqual([16, 16, 16, 16])
    expect(tree.filter((g) => g.depth === 2)).toHaveLength(16)
    expect(
      tree
        .filter((g) => g.depth === 2)
        .map((g) => g.count)
        .reduce((a, b) => a + b, 0),
    ).toBe(n)
  })

  it('lowers the distortion at every level, and its first level is k-means', () => {
    const [a, b] = split(key(5), 2)
    const points = add(normal(a as never, [200, 3]), mul(randint(b as never, [200, 1], 0, 3), 4))
    const rq = residualQuantiser(points, { levels: 4, codewords: 8, key: key(2) })
    const d = rq.distortionByLevel
    expect(d).toHaveLength(4)
    for (let l = 1; l < d.length; l++) expect(d[l] as number).toBeLessThan(d[l - 1] as number)
    const codes = rq.encode(points)
    for (let upTo = 1; upTo <= 4; upTo++)
      expect(error(rq.decode(codes, upTo), points)).toBeCloseTo(d[upTo - 1] as number, 10)
    const run = runAlgorithm(residualQuantiserAlgorithm(points, { levels: 1, codewords: 8 }), {
      maxSteps: 2,
      key: key(2),
    })
    expect(run.status).toBe('completed')
    expect(run.state.codebooks[0]?.shape).toEqual([8, 3])
  })

  it('refuses points that are not a matrix and codes of the wrong width', () => {
    expect(() => residualQuantiser(tensor([1, 2, 3]), { key: key(0) })).toThrow(/points/)
    expect(() => codePrefixTree(tensor([1, 2, 3], { dtype: 'int32' }))).toThrow(/levels/)
    expect(kmeansCodebook(x, 4, { key: key(0) }).inertia).toBeGreaterThan(0)
  })
})
