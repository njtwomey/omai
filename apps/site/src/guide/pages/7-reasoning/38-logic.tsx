import { cdcl } from 'omai-engine/logic'
import { randomKSat } from 'omai-engine/problems'
import { foldIn, key } from 'omai-engine/random'
import { arange, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, referenceLines } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Logic',
  lede: 'Formulas, satisfiability, and programs that are sets of facts and rules.',
  body: [
    '`omai-engine/logic` has propositional logic (formulas, normal forms, truth tables), SAT solvers (DPLL, CDCL with clause learning, WalkSAT), model counting and binary decision diagrams, first-order logic with unification and resolution, a Prolog interpreter, Datalog, answer-set programming and description logics.',
    'A random 3-SAT formula has n variables and m clauses of three literals each. With few clauses it is almost always satisfiable, with many almost never, and the change is sharp near m / n ≈ 4.27. Below, CDCL decides 30 random formulas at each ratio, for 20 and for 50 variables.',
  ],
  reading: [
    'The share of satisfiable formulas falls from 1 to 0 around the threshold (dashed), and the fall is steeper with more variables: in the limit it becomes a step. The formulas near the threshold are also the hardest for the solver.',
  ],
  api: ['logic', 'problems'],
  examples: ['logic/sat', 'logic/prolog'],
  next: [
    "Count CDCL's conflicts at each ratio (`result.stats.conflicts`) and find the peak.",
    'Use `dpll` instead and compare the time it takes near the threshold.',
    'Ask the Prolog interpreter for the members of a family tree.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const ratios = linspace(2, 7, 21)
  const trials = toFlat(arange(30))
  // The share of 30 random formulas that CDCL finds satisfiable.
  const shareSatisfiable = (n: number, ratio: number, r: number) => {
    const solved = trials.map((t) => cdcl(randomKSat(foldIn(key(n), r * 100 + t), n, ratio)))
    return solved.filter((s) => s.status === 'sat').length / trials.length
  }
  const curves = [20, 50].map((n) => ({
    x: ratios,
    y: toFlat(ratios).map((ratio, r) => shareSatisfiable(n, ratio, r)),
    name: `${n} variables`,
  }))
  const threshold = referenceLines({ x: [{ value: 4.27, label: 'threshold' }] }, { mode })
  return cartesian([lines(curves, { mode }), threshold], {
    mode,
    x: { label: 'clauses per variable' },
    y: { label: 'share satisfiable', limits: [0, 1] },
  })
}
// endregion
