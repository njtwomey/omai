/**
 * The logic workloads: a Prolog program over a list of 1,600 items (one predicate builds it, another walks it) and the transitive
 * closure of a chain of 200 edges by Datalog.
 */
import type { Workload } from './types.ts'

const g = 'logic'

const listProgram = [
  'range(H, H, [H]) :- !.',
  'range(L, H, [L|T]) :- L < H, L1 is L + 1, range(L1, H, T).',
  'len([], 0).',
  'len([_|T], N) :- len(T, M), N is M + 1.',
].join('\n')

export const logicWorkloads: readonly Workload[] = [
  {
    id: 'logic/prolog-list-1600',
    group: g,
    title: 'a Prolog query that builds a list of 1,600 items with range and walks it with len',
    setup: async (use) => {
      const { consult, solve } = await use('logic')
      const program = consult(listProgram)
      return () => {
        const r = solve(program, 'range(1, 1600, L), len(L, N)')
        return { status: r.status, answers: r.answers.map((a) => a.text), steps: r.steps, inferences: r.inferences }
      }
    },
  },
  {
    id: 'logic/datalog-closure-200',
    group: g,
    title: 'the least model of the transitive closure of a chain of 200 edges (about 20,000 facts)',
    setup: async (use) => {
      const { leastModel } = await use('logic')
      const { arange, toFlat } = await use('tensor')
      const nodes = toFlat(arange(200))
      const edges = nodes.map((i) => `edge(n${i}, n${i + 1}).`)
      const rules = ['path(X, Y) :- edge(X, Y).', 'path(X, Z) :- edge(X, Y), path(Y, Z).']
      const program = [...edges, ...rules].join('\n')
      return () => leastModel(program)
    },
  },
]
