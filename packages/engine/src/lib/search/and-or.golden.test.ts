import { describe, expect, it } from 'vitest'
import { loadFixture } from '../../testing/golden.ts'
import { type AndOrProblem, andOrSearch, type ConditionalPlan } from './index.ts'

type Table = readonly (readonly [string, readonly number[]])[][]
type Plan = { readonly action?: string; readonly branches?: readonly (readonly [number, Plan])[] }

/** The port's plan (`{}` at a goal, else the action and a pair per result) in this library's shape. */
function planOf(p: Plan): ConditionalPlan<number, string> {
  if (p.action === undefined) return { kind: 'done' }
  const branches = (p.branches ?? []).map(([state, sub]) => ({ state, plan: planOf(sub) }))
  return { kind: 'act', action: p.action, branches }
}

describe('AND-OR search against aima-python', () => {
  for (const c of loadFixture('search/and_or').cases) {
    it(c.name, () => {
      const table = c.params['transitions'] as Table
      const goals = c.params['goals'] as number[]
      const problem: AndOrProblem<number, string> = {
        initial: c.params['initial'] as number,
        actions: (s) => (table[s] as Table[number]).map(([a]) => a),
        results: (s, a) => (table[s] as Table[number]).find(([name]) => name === a)?.[1] ?? [],
        isGoal: (s) => goals.includes(s),
      }
      const expected = c.params['plan'] as Plan | null
      const r = andOrSearch(problem)
      expect(r.status).toBe(expected === null ? 'failure' : 'solved')
      expect(r.plan).toEqual(expected === null ? null : planOf(expected))
    })
  }
})
