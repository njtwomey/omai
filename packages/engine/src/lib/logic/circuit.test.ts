import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { grad } from '../autodiff/index.ts'
import { item, sum, tensor, toArray, toFlat, type Value } from '../tensor/index.ts'
import { compileDdnnf, semanticLoss, weightedModelCount } from './circuit.ts'
import { evaluateFormula, type Formula, formulaVariables, models, parseFormula } from './propositional.ts'

/** The probability by enumerating every assignment: an independent route to the weighted model count. */
function bruteForce(f: Formula, p: Record<string, number>): number {
  const vars = formulaVariables(f)
  let total = 0
  for (let mask = 0; mask < 1 << vars.length; mask++) {
    const valuation = Object.fromEntries(vars.map((v, i) => [v, ((mask >> i) & 1) === 1]))
    if (!evaluateFormula(f, valuation)) continue
    total += vars.reduce((acc, v) => acc * (valuation[v] ? (p[v] as number) : 1 - (p[v] as number)), 1)
  }
  return total
}

const EXACTLY_ONE = '(x1 | x2 | x3) & (~x1 | ~x2) & (~x1 | ~x3) & (~x2 | ~x3)'

describe('compileDdnnf', () => {
  it('has the closed forms of small formulas', () => {
    const p = { x: 0.3, y: 0.8 }
    expect(compileDdnnf('x & y').evaluate(p)).toBeCloseTo(0.3 * 0.8, 14)
    expect(compileDdnnf('x | y').evaluate(p)).toBeCloseTo(0.3 + 0.8 - 0.3 * 0.8, 14)
    expect(compileDdnnf('x -> y').evaluate(p)).toBeCloseTo(1 - 0.3 * 0.2, 14)
    expect(compileDdnnf('x <-> y').evaluate(p)).toBeCloseTo(0.3 * 0.8 + 0.7 * 0.2, 14)
    expect(compileDdnnf('x ^ y').evaluate(p)).toBeCloseTo(0.3 * 0.2 + 0.7 * 0.8, 14)
    expect(compileDdnnf('x | ~x').evaluate({})).toBe(1)
    expect(compileDdnnf('x & ~x').evaluate({})).toBe(0)
  })

  it('counts exactly one of three: the sum over i of p_i times the others failing', () => {
    const p = { x1: 0.2, x2: 0.5, x3: 0.9 }
    const expected = 0.2 * 0.5 * 0.1 + 0.8 * 0.5 * 0.1 + 0.8 * 0.5 * 0.9
    expect(compileDdnnf(EXACTLY_ONE).evaluate(p)).toBeCloseTo(expected, 14)
  })

  it('agrees with enumeration for random formulas and probabilities (property)', () => {
    const names = ['a', 'b', 'c', 'd']
    const formula: fc.Arbitrary<Formula> = fc.letrec<{ f: Formula }>((tie) => ({
      f: fc.oneof(
        { depthSize: 'small', maxDepth: 4 },
        fc.constantFrom(...names).map((name): Formula => ({ kind: 'var', name })),
        tie('f').map((arg): Formula => ({ kind: 'not', arg })),
        fc.tuple(tie('f'), tie('f')).map(([l, r]): Formula => ({ kind: 'and', args: [l, r] })),
        fc.tuple(tie('f'), tie('f')).map(([l, r]): Formula => ({ kind: 'or', args: [l, r] })),
        fc.tuple(tie('f'), tie('f')).map(([left, right]): Formula => ({ kind: 'implies', left, right })),
        fc.tuple(tie('f'), tie('f')).map(([left, right]): Formula => ({ kind: 'iff', left, right })),
        fc.tuple(tie('f'), tie('f')).map(([left, right]): Formula => ({ kind: 'xor', left, right })),
      ),
    })).f
    fc.assert(
      fc.property(
        formula,
        fc.array(fc.double({ min: 0, max: 1, noNaN: true }), { minLength: 4, maxLength: 4 }),
        (f, ps) => {
          const p = Object.fromEntries(names.map((n, i) => [n, ps[i] as number]))
          const got = compileDdnnf(f).evaluate(p)
          expect(got).toBeCloseTo(bruteForce(f, p), 12)
          expect(got).toBeGreaterThanOrEqual(-1e-12)
          expect(got).toBeLessThanOrEqual(1 + 1e-12)
        },
      ),
    )
  })

  it('does not depend on the variable order', () => {
    const p = { x1: 0.2, x2: 0.5, x3: 0.9 }
    const a = compileDdnnf(EXACTLY_ONE, { order: ['x1', 'x2', 'x3'] }).evaluate(p)
    const b = compileDdnnf(EXACTLY_ONE, { order: ['x3', 'x1', 'x2'] }).evaluate(p)
    expect(a).toBeCloseTo(b, 14)
  })

  it('stays small for constraints with a compact diagram: exactly one of 14 has a linear number of nodes', () => {
    const vars = Array.from({ length: 14 }, (_, i) => `v${i}`)
    const pairs = vars.flatMap((a, i) => vars.slice(i + 1).map((b) => `(~${a} | ~${b})`))
    const c = compileDdnnf(`(${vars.join(' | ')}) & ${pairs.join(' & ')}`)
    expect(c.size).toBeLessThan(3 * vars.length)
    const p = Object.fromEntries(vars.map((v) => [v, 0.1]))
    expect(c.evaluate(p)).toBeCloseTo(14 * 0.1 * 0.9 ** 13, 12)
  })

  it('rejects a missing probability', () => {
    expect(() => compileDdnnf('x & y').evaluate({ x: 0.5 })).toThrow(/no probability for variable 'y'/)
  })
})

describe('weightedModelCount', () => {
  it("equals the sum over the formula's models, with tensors broadcast over a batch", () => {
    const f = parseFormula(EXACTLY_ONE)
    const ms = models(f, ['x1', 'x2', 'x3'])
    const p1 = [0.1, 0.5, 0.9]
    const p2 = [0.3, 0.5, 0.2]
    const p3 = [0.6, 0.5, 0.4]
    const got = toFlat(weightedModelCount(f, { x1: p1, x2: p2, x3: p3 }))
    for (const b of [0, 1, 2]) {
      const p = { x1: p1[b] as number, x2: p2[b] as number, x3: p3[b] as number }
      const viaModels = ms.reduce(
        (acc, m) => acc + (['x1', 'x2', 'x3'] as const).reduce((q, v) => q * (m[v] ? p[v] : 1 - p[v]), 1),
        0,
      )
      expect(got[b]).toBeCloseTo(viaModels, 12)
    }
  })

  it('broadcasts a scalar probability against a batch and returns a tensor for a constant formula', () => {
    expect(toArray(weightedModelCount('x | y', { x: 0.5, y: [0, 0.5, 1] }))).toEqual([0.5, 0.75, 1])
    expect(item(weightedModelCount('x | ~x', {}))).toBe(1)
  })

  it('is differentiable in the probabilities: autodiff agrees with the downward pass', () => {
    const c = compileDdnnf(EXACTLY_ONE)
    const p = { x1: 0.2, x2: 0.5, x3: 0.9 }
    const analytic = c.gradient(p)
    expect(analytic.value).toBeCloseTo(c.evaluate(p), 14)
    const g = grad((q: Record<string, Value>) => sum(c.evaluate(q)))({
      x1: tensor(p.x1),
      x2: tensor(p.x2),
      x3: tensor(p.x3),
    })
    for (const v of ['x1', 'x2', 'x3'] as const)
      expect(item(g[v] as Value)).toBeCloseTo(analytic.gradient[v] as number, 12)
  })

  it('has the gradient of finite differences (property)', () => {
    const c = compileDdnnf('(a & b) | (~a & c) | (b ^ c)')
    fc.assert(
      fc.property(
        fc.double({ min: 0.05, max: 0.95, noNaN: true }),
        fc.double({ min: 0.05, max: 0.95, noNaN: true }),
        fc.double({ min: 0.05, max: 0.95, noNaN: true }),
        (a, b, cc) => {
          const p = { a, b, c: cc }
          const g = c.gradient(p).gradient
          for (const v of ['a', 'b', 'c'] as const) {
            const h = 1e-6
            const up = c.evaluate({ ...p, [v]: p[v] + h })
            const dn = c.evaluate({ ...p, [v]: p[v] - h })
            expect((up - dn) / (2 * h)).toBeCloseTo(g[v] as number, 6)
          }
        },
      ),
    )
  })
})

describe('semanticLoss', () => {
  it('is minus the log of the count, and zero when the outputs satisfy the constraint with certainty', () => {
    const p = { x1: 0.2, x2: 0.5, x3: 0.9 }
    const count = compileDdnnf(EXACTLY_ONE).evaluate(p)
    expect(item(semanticLoss(EXACTLY_ONE, p))).toBeCloseTo(-Math.log(count), 12)
    expect(item(semanticLoss(EXACTLY_ONE, { x1: 1, x2: 0, x3: 0 }))).toBeCloseTo(0, 10)
  })

  it('does not underflow where the count itself would: 40 independent bits all forced true', () => {
    const vars = Array.from({ length: 40 }, (_, i) => `v${i}`)
    const probs = Object.fromEntries(vars.map((v) => [v, 1e-9]))
    // The count is 1e-360, below the smallest double; the loss is 40 * 9 * ln 10.
    expect(item(semanticLoss(vars.join(' & '), probs))).toBeCloseTo(40 * 9 * Math.LN10, 6)
  })

  it('is +infinity for an unsatisfiable constraint and has a finite gradient at one half', () => {
    expect(item(semanticLoss('x & ~x', { x: 0.5 }))).toBe(Number.POSITIVE_INFINITY)
    const g = grad((q: Record<string, Value>) => sum(semanticLoss('x ^ y', q)))({ x: tensor(0.5), y: tensor(0.5) })
    // The count is x(1-y)+(1-x)y; at one half the loss -log(0.5) has gradient 0 in each (symmetric, flat).
    expect(item(g['x'] as Value)).toBeCloseTo(0, 10)
    expect(item(g['y'] as Value)).toBeCloseTo(0, 10)
  })

  it('pushes the probabilities towards a satisfying assignment: its gradient descends the count', () => {
    const p = { x: 0.6, y: 0.2 }
    const g = grad((q: Record<string, Value>) => sum(semanticLoss('x ^ y', q)))({ x: tensor(p.x), y: tensor(p.y) })
    // Raising x raises the count (y is probably false): the loss falls, so d loss / dx is negative.
    expect(item(g['x'] as Value)).toBeLessThan(0)
  })

  it('agrees with the log of the count over a batch', () => {
    const batch = { x1: [0.2, 0.7], x2: [0.5, 0.1], x3: [0.9, 0.3] }
    const loss = toFlat(semanticLoss(EXACTLY_ONE, batch))
    const count = toFlat(weightedModelCount(EXACTLY_ONE, batch))
    for (const [i, v] of loss.entries()) expect(v).toBeCloseTo(-Math.log(count[i] as number), 12)
  })
})
