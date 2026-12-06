import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { generate } from '../data/index.ts'
import { plantedRelations } from '../datasets/index.ts'
import { flatObjective } from '../optim/index.ts'
import { key } from '../random/index.ts'
import { toArray, toFlat } from '../tensor/index.ts'
import {
  headCorruptionProbability,
  type KgHyper,
  type KgLoss,
  type KgModel,
  type KgOptions,
  kgProblem,
  kgScore,
  kgScoreBatch,
  rankKg,
  trainKg,
} from './knowledge-graph.ts'

const added: KgModel[] = ['transh', 'transr', 'rescal', 'cp', 'simple', 'tucker']

const problemFor = (model: KgModel, options: KgOptions = {}) =>
  kgProblem(
    { heads: [0, 1, 2], relations: [0, 1, 0], tails: [1, 2, 0] },
    4,
    2,
    { model, dimension: 3, relationDimension: 2, ...options },
    key(0),
  )

describe('the added scoring functions', () => {
  for (const model of added) {
    it(`${model}: the tensor path used by the loss agrees with the plain scorer`, () => {
      const p = problemFor(model)
      const x = Float64Array.from({ length: (p.x0 as Float64Array).length }, (_, i) => Math.sin(i + 1))
      const triples: [number, number, number][] = [
        [0, 0, 1],
        [3, 1, 2],
        [2, 1, 2],
      ]
      const batch = kgScoreBatch(p, x, triples)
      const relationsAt = p.entities * p.entityWidth
      const sharedAt = relationsAt + p.relations * p.relationWidth
      const row = (off: number, w: number, e: number): Float64Array => x.slice(off + e * w, off + (e + 1) * w)
      for (const [i, [h, r, t]] of triples.entries()) {
        const plain = kgScore(
          model,
          row(0, p.entityWidth, h),
          row(relationsAt, p.relationWidth, r),
          row(0, p.entityWidth, t),
          p.options.norm,
          x.slice(sharedAt),
        )
        expect(batch[i]).toBeCloseTo(plain, 10)
      }
    })
  }

  it('has the sizes of its parameters: TransH two vectors, TransR a projection, RESCAL a matrix, Tucker a core', () => {
    const widthsOf = (model: KgModel): number[] => {
      const p = problemFor(model)
      return [p.entityWidth, p.relationWidth, p.sharedWidth]
    }
    expect(widthsOf('transh')).toEqual([3, 6, 0])
    expect(widthsOf('transr')).toEqual([3, 2 + 2 * 3, 0])
    expect(widthsOf('rescal')).toEqual([3, 9, 0])
    expect(widthsOf('cp')).toEqual([6, 3, 0])
    expect(widthsOf('simple')).toEqual([6, 6, 0])
    expect(widthsOf('tucker')).toEqual([3, 2, 3 * 2 * 3])
  })

  it('TransH projects onto the hyperplane: a move along the normal changes nothing, and the normal is scale free', () => {
    // Normal (0, 1): only the first coordinate matters. h = (1, 5), t = (1, -3) project to the same point.
    expect(kgScore('transh', [1, 5], [0, 0, 0, 1], [1, -3])).toBeCloseTo(0, 9)
    expect(kgScore('transh', [1, 5], [0, 0, 0, 1], [1, 100])).toBeCloseTo(0, 9)
    expect(kgScore('transh', [1, 5], [0.3, 0, 0, 7], [2, 0])).toBeCloseTo(
      kgScore('transh', [1, 5], [0.3, 0, 0, 1], [2, 0]),
      10,
    )
    // Translation 0.3 along the first axis: the residual is |1 + 0.3 - 2| = 0.7 in the first coordinate.
    expect(kgScore('transh', [1, 5], [0.3, 0, 0, 1], [2, 0])).toBeCloseTo(-0.7, 10)
  })

  it('TransR with the identity projection is TransE', () => {
    const h = [0.4, -1.2, 0.7]
    const t = [1.1, 0.3, -0.5]
    const translation = [0.2, 0.1, -0.6]
    const identity = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    for (const norm of [1, 2] as const)
      expect(kgScore('transr', h, [...translation, ...identity], t, norm)).toBeCloseTo(
        kgScore('transe', h, translation, t, norm),
        10,
      )
  })

  it('TransR projects into a smaller space: two entities that differ only in the nullspace are not told apart', () => {
    // k = 1, d = 2: the projection (1, 0) ignores the second coordinate.
    expect(kgScore('transr', [1, 9], [0, 1, 0], [1, -4])).toBeCloseTo(0, 9)
  })

  it('RESCAL with a diagonal matrix is DistMult, and a skew matrix is antisymmetric', () => {
    const h = [0.4, -1.2, 0.7]
    const t = [1.1, 0.3, -0.5]
    const diag = [0.5, 0, 0, 0, -2, 0, 0, 0, 1.5]
    expect(kgScore('rescal', h, diag, t)).toBeCloseTo(kgScore('distmult', h, [0.5, -2, 1.5], t), 12)
    const skew = [0, 1, -2, -1, 0, 3, 2, -3, 0]
    expect(kgScore('rescal', h, skew, t)).toBeCloseTo(-kgScore('rescal', t, skew, h), 12)
  })

  it('CP with tied head and tail tables is DistMult; with separate tables it is not symmetric', () => {
    const a = [0.4, -1.2, 0.7]
    const b = [1.1, 0.3, -0.5]
    const r = [0.9, -0.2, 0.5]
    const tied = (v: number[]): number[] => [...v, ...v]
    expect(kgScore('cp', tied(a), r, tied(b))).toBeCloseTo(kgScore('distmult', a, r, b), 12)
    const u = [...a, 0.1, 0.8, -0.3]
    const v = [...b, -0.6, 0.2, 0.9]
    expect(kgScore('cp', u, r, v)).not.toBeCloseTo(kgScore('cp', v, r, u), 3)
  })

  it('SimplE averages the relation with its inverse: tied tables and r = r_inv give DistMult', () => {
    const a = [0.4, -1.2, 0.7]
    const b = [1.1, 0.3, -0.5]
    const r = [0.9, -0.2, 0.5]
    const tied = (v: number[]): number[] => [...v, ...v]
    expect(kgScore('simple', tied(a), tied(r), tied(b))).toBeCloseTo(kgScore('distmult', a, r, b), 12)
  })

  it('SimplE scores a pair and its reverse with the relation and its inverse swapped', () => {
    const h = [0.4, -1.2, 0.3, 0.8]
    const t = [1.1, 0.3, -0.5, 0.2]
    const r = [0.9, -0.2, 0.5, 0.7]
    const swapped = [r[2] as number, r[3] as number, r[0] as number, r[1] as number]
    expect(kgScore('simple', h, r, t)).toBeCloseTo(kgScore('simple', t, swapped, h), 12)
  })

  it('Tucker with a superdiagonal core is DistMult', () => {
    const h = [0.4, -1.2, 0.7]
    const t = [1.1, 0.3, -0.5]
    const r = [0.9, -0.2, 0.5]
    const core = fromDiagonalCore(3)
    expect(kgScore('tucker', h, r, t, 1, core)).toBeCloseTo(kgScore('distmult', h, r, t), 12)
  })
})

/** A d x d x d core with ones on the superdiagonal, flattened. */
function fromDiagonalCore(d: number): number[] {
  return Array.from({ length: d * d * d }, (_, q) =>
    Math.floor(q / (d * d)) === Math.floor(q / d) % d && Math.floor(q / d) % d === q % d ? 1 : 0,
  )
}

describe('headCorruptionProbability', () => {
  it('is distinct tails over distinct heads plus tails: one-to-many replaces heads, many-to-one tails', () => {
    const train = { heads: [0, 0, 0, 1, 2, 3], relations: [0, 0, 0, 1, 1, 1], tails: [1, 2, 3, 4, 4, 4] }
    // Relation 0: one head, three tails. Relation 1: three heads, one tail. Relation 2 is unseen.
    expect(toArray(headCorruptionProbability(train, 3))).toEqual([0.75, 0.25, 0.5])
  })

  it('lies in (0, 1) for any triples (property)', () => {
    fc.assert(
      fc.property(
        fc.array(
          fc.tuple(fc.integer({ min: 0, max: 5 }), fc.integer({ min: 0, max: 2 }), fc.integer({ min: 0, max: 5 })),
          { minLength: 1, maxLength: 20 },
        ),
        (ts) => {
          const p = toFlat(
            headCorruptionProbability(
              { heads: ts.map((t) => t[0]), relations: ts.map((t) => t[1]), tails: ts.map((t) => t[2]) },
              3,
            ),
          )
          for (const v of p) {
            expect(v).toBeGreaterThan(0)
            expect(v).toBeLessThan(1)
          }
        },
      ),
    )
  })
})

describe('the loss options', () => {
  const train = { heads: [0, 1, 2, 3, 0], relations: [0, 0, 1, 1, 1], tails: [1, 2, 3, 0, 2] }
  const check = (model: KgModel, options: KgOptions): void => {
    const p = kgProblem(train, 5, 2, { model, dimension: 3, relationDimension: 2, ...options }, key(4))
    const f = flatObjective(p.objective, p.x0)
    const x = Float64Array.from(p.x0 as Float64Array, (v, i) => v + 0.05 * Math.sin(3 * i))
    const g = f.valueAndGrad(x).grad
    for (const i of [1, 4, 9, 14, (x.length >> 1) + 2, x.length - 2]) {
      const h = 1e-6
      const up = Float64Array.from(x)
      const dn = Float64Array.from(x)
      up[i] = (up[i] ?? 0) + h
      dn[i] = (dn[i] ?? 0) - h
      expect((f.value(up) - f.value(dn)) / (2 * h), `${model} ${JSON.stringify(options)} at ${i}`).toBeCloseTo(
        g[i] ?? 0,
        5,
      )
    }
  }

  for (const model of added)
    it(`${model}: the gradient of every loss agrees with finite differences`, () => {
      for (const loss of ['margin', 'negative-sampling', 'cross-entropy'] as KgLoss[])
        check(model, { loss, l2: 0.01, n3: 0.01 })
    })

  it('the Bernoulli rule keeps the gradient correct', () => {
    check('rotate', { loss: 'negative-sampling', corruption: 'bernoulli' })
    check('complex', { loss: 'margin', corruption: 'bernoulli', negatives: 6 })
  })

  it("the self-adversarial weights are held constant: at a tiny temperature the gradient is the uniform loss's", () => {
    const make = (extra: KgOptions) =>
      kgProblem(
        train,
        5,
        2,
        { model: 'transe', dimension: 3, loss: 'negative-sampling', negatives: 6, ...extra },
        key(5),
      )
    const x = Float64Array.from({ length: 5 * 3 + 2 * 3 }, (_, i) => 0.4 * Math.sin(2 * i + 1))
    const gradient = (extra: KgOptions): Float64Array => {
      const p = make(extra)
      return flatObjective(p.objective, p.x0).valueAndGrad(x).grad
    }
    const plain = gradient({})
    const tiny = gradient({ adversarialTemperature: 1e-9 })
    for (const [i, v] of plain.entries()) expect(tiny[i]).toBeCloseTo(v, 6)
  })

  it('adversarial weighting at temperature 0 limit equals the uniform loss, and a high temperature approaches the hardest negative', () => {
    const base = { model: 'transe' as const, dimension: 3, loss: 'negative-sampling' as const, negatives: 6 }
    const x = Float64Array.from({ length: 5 * 3 + 2 * 3 }, (_, i) => 0.4 * Math.sin(2 * i + 1))
    const value = (extra: KgOptions): number => {
      const p = kgProblem(train, 5, 2, { ...base, ...extra }, key(5))
      return flatObjective(p.objective, p.x0).value(x)
    }
    expect(value({ adversarialTemperature: 1e-9 })).toBeCloseTo(value({}), 6)
    // Weighting towards the largest softplus term cannot make the loss smaller than the uniform average.
    expect(value({ adversarialTemperature: 50 })).toBeGreaterThan(value({}))
  })

  it('rejects an adversarial temperature without negative sampling', () => {
    expect(() => problemFor('transe', { adversarialTemperature: 1 })).toThrow(/adversarialTemperature/)
  })

  it('draws fresh corruptions at every step, and the same ones when asked for the loss of the whole set', () => {
    const p = kgProblem(train, 20, 2, { model: 'transe', dimension: 3, negatives: 4, freshNegatives: true }, key(6))
    const f = flatObjective(p.objective, p.x0)
    const x = p.x0 as Float64Array
    const full = f.value(x)
    expect(f.value(x)).toBe(full)
    const batch = (): number => (p.objective(x as never, [0, 1, 2, 3, 4]) as { data: Float64Array }).data[0] as number
    expect(batch()).not.toBe(batch())
    const once = kgProblem(train, 20, 2, { model: 'transe', dimension: 3, negatives: 4 }, key(6))
    const g = (): number => (once.objective(x as never, [0, 1, 2, 3, 4]) as { data: Float64Array }).data[0] as number
    expect(g()).toBe(g())
  })

  it('trains reproducibly from the key with fresh corruptions', () => {
    const run = (): number[][] =>
      trainKg(train, 6, 2, { model: 'transe', dimension: 3, freshNegatives: true, maxSteps: 30 }, key(7)).entities.map(
        (e) => Array.from(e),
      )
    expect(run()).toEqual(run())
  })
})

describe('what each added scorer can express (planted relations)', () => {
  const { data, truth } = generate(plantedRelations, { key: key(2), knobs: { groups: 6, perGroup: 10, heldOut: 0.4 } })
  const all = truth.extra?.['allTriples'] as [number, number, number][]
  const test = truth.extra?.['heldOut'] as [number, number, number][]
  const train = { heads: toFlat(data.heads), relations: toFlat(data.relations), tails: toFlat(data.tails) }
  const nE = data.entityNames.length
  const fit = (model: KgModel, options: KgHyper = {}) =>
    trainKg(train, nE, 5, { model, dimension: 8, margin: 1, negatives: 8, maxSteps: 300, ...options }, key(1))
  const cycle = all.filter((f) => f[1] === 3)
  const direction = (m: ReturnType<typeof fit>): number =>
    cycle.filter(([h, r, t]) => m.score(h, r, t) > m.score(t, r, h) + 1e-9).length / cycle.length

  it('RESCAL, SimplE and Tucker learn the asymmetric cycle that DistMult cannot', { timeout: 30000 }, () => {
    for (const model of ['rescal', 'simple', 'tucker'] as KgModel[]) {
      const m = fit(model, { loss: 'cross-entropy', maxSteps: 250 })
      expect(direction(m), model).toBeGreaterThan(0.9)
    }
  })

  it('TransH and TransR with the self-adversarial loss rank held-out facts well above chance', () => {
    const chance = Math.log(nE) / nE
    for (const model of ['transh', 'transr'] as KgModel[]) {
      const m = fit(model, {
        loss: 'negative-sampling',
        adversarialTemperature: 1,
        corruption: 'bernoulli',
        freshNegatives: true,
        margin: 4,
      })
      expect(rankKg(m, test, all, { heads: false }).mrr, model).toBeGreaterThan(3 * chance)
    }
  })

  it('CP learns to fit its training facts with the 1-N loss and the N3 regulariser', () => {
    const m = fit('cp', { loss: 'cross-entropy', n3: 0.001, maxSteps: 250 })
    const trainFacts = all
      .filter((f) => !test.some((t) => t[0] === f[0] && t[1] === f[1] && t[2] === f[2]))
      .slice(0, 80)
    expect(rankKg(m, trainFacts, all, { heads: false }).mrr).toBeGreaterThan(0.5)
  })
})
