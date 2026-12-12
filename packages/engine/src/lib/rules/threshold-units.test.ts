import { describe, expect, it } from 'vitest'
import type { Literal } from './rule.ts'
import { subsetRules, substituteRules } from './threshold-units.ts'

type Assignment = readonly (0 | 1 | undefined)[]

/** The brute-force definition: partial assignments whose every completion makes the unit fire, and the minimal ones. */
function minimalGuarantees(
  weights: readonly number[],
  bias: number,
  negations: boolean,
  maxLiterals: number,
): string[] {
  const d = weights.length
  const assignments: Assignment[] = []
  const build = (prefix: (0 | 1 | undefined)[]): void => {
    if (prefix.length === d) {
      assignments.push(prefix)
      return
    }
    build([...prefix, undefined])
    build([...prefix, 1])
    if (negations) build([...prefix, 0])
  }
  build([])
  const guarantees = (a: Assignment): boolean => {
    const free = a.flatMap((v, j) => (v === undefined ? [j] : []))
    for (let mask = 0; mask < 1 << free.length; mask++) {
      let sum = bias
      a.forEach((v, j) => {
        const bit = v ?? (mask >> free.indexOf(j)) & 1
        sum += (weights[j] ?? 0) * bit
      })
      if (!(sum > 1e-12)) return false
    }
    return true
  }
  const good = assignments.filter(guarantees)
  const size = (a: Assignment): number => a.filter((v) => v !== undefined).length
  const minimal = good.filter(
    (a) =>
      size(a) <= maxLiterals &&
      !a.some((v, j) => v !== undefined && guarantees(a.map((u, i) => (i === j ? undefined : u)))),
  )
  return minimal.map((a) => a.map((v, j) => (v === undefined ? '' : `${j}=${v};`)).join('')).sort()
}

const keyOf = (rule: readonly Literal[]): string => rule.map((l) => `${l.feature}=${l.value};`).join('')

describe('subsetRules', () => {
  const cases: [number[], number][] = [
    [[0.7, -1.2, 2.1, 0.4, -0.5], -1.1],
    [[3, 2, -2, 1, -1], -2.5],
    [[1, 1, 1, -3, 0.5], -1.75],
    [[2, -2, 2, -2], -0.5],
  ]
  for (const negations of [false, true]) {
    for (const [index, [weights, bias]] of cases.entries()) {
      it(`returns exactly the minimal guaranteeing sets of the definition (case ${index}, negations ${negations})`, () => {
        const rules = subsetRules(weights, bias, { negations, maxLiterals: 5 })
        expect(rules.map(keyOf).sort()).toEqual(minimalGuarantees(weights, bias, negations, 5))
        // Each rule is made of equality literals on binary features.
        expect(rules.every((r) => r.every((l) => l.op === '==' && (l.value === 0 || l.value === 1)))).toBe(true)
      })
    }
  }

  it('keeps only the rules of at most maxLiterals literals', () => {
    const [weights, bias] = cases[0] as [number[], number]
    expect(subsetRules(weights, bias, { negations: true, maxLiterals: 2 }).map(keyOf).sort()).toEqual(
      minimalGuarantees(weights, bias, true, 2),
    )
  })

  it('gives the empty rule when the unit always fires and none when it cannot', () => {
    expect(subsetRules([1, -1], 1.5)).toEqual([[]])
    expect(subsetRules([1, 1], -2.5)).toEqual([])
  })

  it('is the example of the documentation: x0 with x1, whatever x2 is', () => {
    expect(subsetRules([3, 2, -2], -1.5).map(keyOf)).toEqual(['0=1;1=1;'])
    expect(subsetRules([3, 2, -2], -1.5, { negations: true }).map(keyOf)).toEqual(['0=1;1=1;', '0=1;2=0;', '1=1;2=0;'])
  })

  it('refuses weights that are not finite', () => {
    expect(() => subsetRules([1, Number.NaN], 0)).toThrow(/finite/)
  })
})

describe('substituteRules', () => {
  const fires = (feature: number): Literal => ({ feature, op: '==', value: 1 })
  const off = (feature: number): Literal => ({ feature, op: '==', value: 0 })

  it('replaces each hidden unit by each rule that makes it fire and takes every combination', () => {
    const composed = substituteRules([[fires(0), fires(1)]], [[[fires(0)]], [[fires(1)], [fires(2)]]])
    expect(composed.map(keyOf)).toEqual(['0=1;1=1;', '0=1;2=1;'])
  })

  it('drops combinations that contradict themselves, and rules another rule implies', () => {
    const composed = substituteRules(
      [[fires(0), fires(1)], [fires(0)]],
      [
        [[fires(0)], [off(2)]],
        [[fires(2)], [fires(3)]],
      ],
    )
    // Hidden 0 by x0 or by not x2; hidden 1 by x2 or x3. Not x2 with x2 contradicts, and every other combination of
    // the first rule contains the second rule's x0 or not x2, which is all that remains.
    expect(composed.map(keyOf).sort()).toEqual(['0=1;', '2=0;'])
  })

  it('composes the layers of a small network end to end', () => {
    // Hidden unit 0 fires on x0 AND x1 (weights 1, 1, bias -1.5), hidden unit 1 on x2 (weight 1, bias -0.5);
    // the output fires on hidden 0 OR hidden 1 (each alone, weights 1, 1, bias -0.5).
    const hidden = [subsetRules([1, 1], -1.5), subsetRules([1], -0.5).map((r) => r.map((l) => ({ ...l, feature: 2 })))]
    const out = subsetRules([1, 1], -0.5)
    expect(out.map(keyOf)).toEqual(['0=1;', '1=1;'])
    const composed = substituteRules(out, hidden)
    expect(composed.map(keyOf)).toEqual(['2=1;', '0=1;1=1;'])
  })

  it('refuses a hidden literal that is not a firing and a unit without rules', () => {
    expect(() => substituteRules([[off(0)]], [[[fires(0)]]])).toThrow(/only literals that a hidden unit fires/)
    expect(() => substituteRules([[fires(1)]], [[[fires(0)]]])).toThrow(/no rules for hidden unit 1/)
  })
})
