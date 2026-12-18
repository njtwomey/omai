import { describe, expect, it } from 'vitest'
import * as P from '../index.ts'

const make = (kind: string): P.BayesNet => P.textbookNetworks.make({ kind })
const posterior = (bn: P.BayesNet, of: string, state: string, evidence: Record<string, string> = {}): number =>
  P.factorValues(P.variableElimination(bn, [of], { evidence }).posterior)[P.bayesNode(bn, of).states.indexOf(state)] ??
  Number.NaN

describe('textbook networks', () => {
  it('have the nodes and arcs their properties say', () => {
    for (const name of P.textbookNetworks.names) {
      const bn = make(name)
      const properties = P.textbookNetworks.properties({ kind: name })
      expect(bn.nodes).toHaveLength(properties.nodes)
      expect(P.dagEdges(bn)).toHaveLength(properties.arcs)
    }
  })

  it('give the worked answers of their books', () => {
    // Russell and Norvig: P(burglary | both neighbours call) = 0.284.
    expect(posterior(make('burglary'), 'burglary', 'yes', { johnCalls: 'yes', maryCalls: 'yes' })).toBeCloseTo(0.284, 3)
    // Russell and Norvig, section 14.5: P(rain | sprinkler on) = 0.3.
    expect(posterior(make('sprinkler'), 'rain', 'yes', { sprinkler: 'on' })).toBeCloseTo(0.3, 12)
    // Koller and Friedman, section 3.2: a strong letter has probability 50.2%, 38.9% for a weak student and 51.3%
    // for a weak student on an easy course.
    const student = make('student')
    expect(posterior(student, 'letter', 'strong')).toBeCloseTo(0.502, 3)
    expect(posterior(student, 'letter', 'strong', { intelligence: 'low' })).toBeCloseTo(0.389, 3)
    expect(posterior(student, 'letter', 'strong', { intelligence: 'low', difficulty: 'easy' })).toBeCloseTo(0.513, 3)
    // Lauritzen and Spiegelhalter's prior marginals: tuberculosis 1.04%, lung cancer 5.5%, bronchitis 45%.
    const asia = make('asia')
    expect(posterior(asia, 'tub', 'yes')).toBeCloseTo(0.0104, 12)
    expect(posterior(asia, 'lung', 'yes')).toBeCloseTo(0.055, 12)
    expect(posterior(asia, 'bronc', 'yes')).toBeCloseTo(0.45, 12)
  })

  it('the Sachs graph is acyclic over its eleven molecules', () => {
    const g = P.sachsStructure()
    expect(g.nodes).toHaveLength(11)
    expect(P.topologicalOrder(g.nodes)).toHaveLength(11)
    expect(P.dagEdges(g)).toHaveLength(17)
  })
})
