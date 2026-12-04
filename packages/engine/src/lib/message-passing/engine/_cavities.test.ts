// The belief of a variable and the belief without one edge, read in one pass: each is what its own pass gives, bit for bit.
import { describe, expect, it } from 'vitest'
import { key, normal } from '../../random/index.ts'
import { toArray } from '../../tensor/index.ts'
import * as M from '../index.ts'
import { beliefAndWithout, beliefWithout } from './_cavities.ts'

const operators = M.defaultOperators()

/** A variable of one family with `n` flat priors on it (so `n` edges), and random messages on its edges. */
function variableWith(kind: M.FamilySpec, n: number, seed: number): { g: M.CompiledGraph; messages: number[][] } {
  const family = M.familyOf(kind)
  const prior = (): M.FactorSpec => ({ operator: 'prior', args: ['x'], params: { eta: [...family.flat] } })
  const g = M.compileGraph(
    { variables: [{ name: 'x', family: kind }], factors: Array.from({ length: n }, prior) },
    operators,
  )
  return { g, messages: toArray(normal(key(seed), [n, family.size])) as number[][] }
}

describe('beliefAndWithout', () => {
  for (const [name, kind] of [
    ['gaussian', { kind: 'gaussian' }],
    ['gamma', { kind: 'gamma' }],
    ['multivariate Gaussian', { kind: 'gaussian-mv', size: 3 }],
  ] as const) {
    it(`is beliefOf and beliefWithout of the same messages for every edge of a ${name} variable`, () => {
      const { g, messages } = variableWith(kind, 37, 5)
      for (let e = 0; e < messages.length; e++) {
        const both = beliefAndWithout(g, messages, 0, e)
        expect(both.belief).toEqual(M.beliefOf(g, messages, 0))
        expect(both.without).toEqual(beliefWithout(g, messages, 0, e))
      }
    })
  }
})
