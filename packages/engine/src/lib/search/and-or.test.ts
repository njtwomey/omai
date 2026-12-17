import { describe, expect, it } from 'vitest'
import { vacuumWorld } from '../problems/index.ts'
import { iterate } from '../trace/index.ts'
import { type AndOrProblem, andOrSearch, andOrSearchAlgorithm, type ConditionalPlan, planToText } from './index.ts'

/** Whether following a plan from a state always ends at a goal, whatever the actions lead to. */
function reaches<S, A>(problem: AndOrProblem<S, A>, state: S, plan: ConditionalPlan<S, A>): boolean {
  if (plan.kind === 'done') return problem.isGoal(state)
  const results = problem.results(state, plan.action)
  return results.every(
    (s, i) =>
      plan.branches[i]?.state === s && reaches(problem, s, (plan.branches[i] as { plan: ConditionalPlan<S, A> }).plan),
  )
}

describe('AND-OR search', () => {
  it('finds the plan of the book for the erratic vacuum world', () => {
    const r = andOrSearch(vacuumWorld())
    expect(planToText(r.plan)).toBe('Suck; if 5: [Right; Suck] else: []')
    expect(r.status).toBe('solved')
  })

  it('plans for every start, and the plan always ends clean', () => {
    for (let start = 1; start <= 8; start++) {
      const world = vacuumWorld({ start })
      const r = andOrSearch(world)
      expect(r.plan && reaches(world, start, r.plan)).toBe(true)
    }
  })

  it('finds no plan without loops on a slippery floor', () => {
    const r = andOrSearch(vacuumWorld({ slippery: true, erratic: false }))
    expect([r.status, r.plan]).toEqual(['failure', null])
    expect(r.loops).toBeGreaterThan(0)
    expect(planToText(r.plan)).toBe('failure')
  })

  it('takes one state per step and reports each on the way', () => {
    const algorithm = andOrSearchAlgorithm(vacuumWorld())
    const steps = [...iterate(algorithm, { maxSteps: 100 })]
    expect(steps.at(-1)?.state.visited).toBe(steps.at(-1)?.t)
    expect(steps.at(-1)?.status).toBe('converged')
  })

  it('stops at its budget and rejects an action with no result', () => {
    expect(andOrSearch(vacuumWorld(), { maxVisits: 2 }).status).toBe('budget')
    const nowhere: AndOrProblem<number, string> = {
      initial: 0,
      actions: () => ['go'],
      results: () => [],
      isGoal: () => false,
    }
    expect(() => andOrSearch(nowhere)).toThrow(/nowhere/)
    expect(() => andOrSearch(vacuumWorld(), { maxVisits: 0 })).toThrow()
  })
})
