import fc from 'fast-check'
import { describe, expect, it } from 'vitest'
import { factorValues } from '../factor.ts'
import { enumerate } from '../inference/enumerate.ts'
import { fitPlateModel, groundPlateModel, type PlateObservation, type PlateVariable, plateModel } from './plates.ts'

const grade = (pass = 0.7): PlateVariable => ({
  name: 'grade',
  states: ['fail', 'pass'],
  plates: ['student', 'course'],
  parents: [],
  cpt: [1 - pass, pass],
})

const outcomeByCount = (cap = 2): PlateVariable => ({
  name: 'outcome',
  states: ['bad', 'good'],
  plates: ['course'],
  parents: [],
  aggregates: [{ aggregate: 'count', node: 'grade', state: 'pass', cap }],
  // Rows are the count 0, 1, ..., cap.
  cpt: [0.9, 0.1, 0.5, 0.5, 0.1, 0.9].slice(0, 2 * (cap + 1)),
})

const students = (n: number): string[] => Array.from({ length: n }, (_, i) => `s${i + 1}`)

describe('aggregate parents in plate models', () => {
  it('grounds a count aggregate as a deterministic node between the instances and the child', () => {
    const net = groundPlateModel(plateModel([grade(), outcomeByCount()]), {
      student: students(2),
      course: ['c1', 'c2'],
    })
    const names = net.nodes.map((n) => n.name)
    expect(names).toContain('count(grade)[c1]')
    expect(net.nodes).toHaveLength(4 + 2 + 2)
    const agg = net.nodes.find((n) => n.name === 'count(grade)[c1]')
    expect(agg?.parents).toEqual(['grade[s1,c1]', 'grade[s2,c1]'])
    expect(agg?.states).toEqual(['0', '1', '2'])
    // Rows (fail, fail), (fail, pass), (pass, fail), (pass, pass) give the counts 0, 1, 1, 2.
    expect(agg?.cpt).toEqual([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1])
    expect(net.nodes.find((n) => n.name === 'outcome[c2]')?.parents).toEqual(['count(grade)[c2]'])
  })

  it('has the binomial closed form for the child: P(good) = sum over counts of Binomial(n, p)(count) * P(good | count)', () => {
    const net = groundPlateModel(plateModel([grade(0.7), outcomeByCount()]), { student: students(3), course: ['c1'] })
    // Counts of 3 students, capped at 2: P(0) = 0.027, P(1) = 0.189, P(2 or 3) = 0.784.
    const good = factorValues(enumerate(net, ['outcome[c1]']))[1] ?? Number.NaN
    expect(good).toBeCloseTo(0.027 * 0.1 + 0.189 * 0.5 + 0.784 * 0.9, 12)
  })

  it('agrees with the closed form for random pass probabilities (property)', () => {
    fc.assert(
      fc.property(fc.double({ min: 0.01, max: 0.99, noNaN: true }), (p) => {
        const net = groundPlateModel(plateModel([grade(p), outcomeByCount()]), { student: students(2), course: ['c1'] })
        const good = factorValues(enumerate(net, ['outcome[c1]']))[1] ?? Number.NaN
        const closed = (1 - p) ** 2 * 0.1 + 2 * p * (1 - p) * 0.5 + p * p * 0.9
        expect(good).toBeCloseTo(closed, 10)
      }),
    )
  })

  it('takes the group from the relation of the aggregated variable, and an empty group counts zero', () => {
    const net = groundPlateModel(
      plateModel([grade(), outcomeByCount()]),
      { student: students(2), course: ['c1', 'c2', 'c3'] },
      {
        relations: {
          grade: [
            ['s1', 'c1'],
            ['s2', 'c1'],
            ['s1', 'c2'],
          ],
        },
      },
    )
    const parentsOf = (name: string): readonly string[] => net.nodes.find((n) => n.name === name)?.parents ?? []
    expect(parentsOf('count(grade)[c1]')).toEqual(['grade[s1,c1]', 'grade[s2,c1]'])
    expect(parentsOf('count(grade)[c2]')).toEqual(['grade[s1,c2]'])
    expect(parentsOf('count(grade)[c3]')).toEqual([])
    expect(net.nodes.find((n) => n.name === 'count(grade)[c3]')?.cpt).toEqual([1, 0, 0])
    expect(factorValues(enumerate(net, ['outcome[c3]']))[1]).toBeCloseTo(0.1, 12)
  })

  it('gives the mean, max and mode of a three-state group by the stated rules', () => {
    const level: PlateVariable = {
      name: 'level',
      states: ['lo', 'mid', 'hi'],
      plates: ['unit', 'part'],
      parents: [],
      cpt: [0.2, 0.3, 0.5],
    }
    const summary = (aggregate: 'mean' | 'max' | 'mode'): PlateVariable => ({
      name: 'summary',
      states: ['x', 'y'],
      plates: ['unit'],
      parents: [],
      aggregates: [{ aggregate, node: 'level' }],
      cpt: [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    })
    const table = (aggregate: 'mean' | 'max' | 'mode'): number[][] => {
      const net = groundPlateModel(plateModel([level, summary(aggregate)]), { unit: ['u'], part: ['a', 'b'] })
      const cpt = net.nodes.find((n) => n.name === `${aggregate}(level)[u]`)?.cpt ?? []
      // The state index each of the nine (first, second) rows picks.
      return [0, 1, 2].map((first) =>
        [0, 1, 2].map((second) => {
          const row = cpt.slice((first * 3 + second) * 3, (first * 3 + second) * 3 + 3)
          return row.indexOf(1)
        }),
      )
    }
    // Mean of (lo, hi) is the value 1, mid; of (lo, mid) 0.5, a tie that goes to lo; of (mid, hi) 1.5, a tie that goes to mid.
    expect(table('mean')).toEqual([
      [0, 0, 1],
      [0, 1, 1],
      [1, 1, 2],
    ])
    expect(table('max')).toEqual([
      [0, 1, 2],
      [1, 1, 2],
      [2, 2, 2],
    ])
    // Mode ties go to the lowest state.
    expect(table('mode')).toEqual([
      [0, 0, 0],
      [0, 1, 1],
      [0, 1, 2],
    ])
  })

  it('uses stated numeric values for the mean', () => {
    const level: PlateVariable = {
      name: 'level',
      states: ['a', 'b'],
      plates: ['unit', 'part'],
      parents: [],
      cpt: [0.5, 0.5],
    }
    const summary: PlateVariable = {
      name: 'summary',
      states: ['x', 'y'],
      plates: ['unit'],
      parents: [],
      aggregates: [{ aggregate: 'mean', node: 'level', values: [0, 10] }],
      cpt: [0.5, 0.5, 0.5, 0.5],
    }
    const net = groundPlateModel(plateModel([level, summary]), { unit: ['u'], part: ['p', 'q', 'r'] })
    const cpt = net.nodes.find((n) => n.name === 'mean(level)[u]')?.cpt ?? []
    // (a, a, b) has mean 3.33, nearest to a; (a, b, b) 6.67, nearest to b.
    expect(cpt.slice(1 * 2, 1 * 2 + 2)).toEqual([1, 0])
    expect(cpt.slice(3 * 2, 3 * 2 + 2)).toEqual([0, 1])
  })

  it('derives a noisy-OR child: P(true | k active causes) = 1 - (1 - leak)(1 - strength)^k', () => {
    const exposure: PlateVariable = {
      name: 'exposure',
      states: ['no', 'yes'],
      plates: ['person', 'source'],
      parents: [],
      cpt: [0.5, 0.5],
    }
    const ill: PlateVariable = {
      name: 'ill',
      states: ['no', 'yes'],
      plates: ['person'],
      parents: [],
      aggregates: [{ aggregate: 'noisyOr', node: 'exposure', strength: 0.4, leak: 0.1 }],
      cpt: [],
    }
    const net = groundPlateModel(plateModel([exposure, ill]), { person: ['p'], source: ['a', 'b'] })
    const node = net.nodes.find((n) => n.name === 'ill[p]')
    expect(node?.parents).toEqual(['exposure[p,a]', 'exposure[p,b]'])
    const expected = [0.9, 0.1, 0.54, 0.46, 0.54, 0.46, 0.324, 0.676]
    for (const [i, v] of expected.entries()) expect(node?.cpt[i]).toBeCloseTo(v, 12)
    expect(factorValues(enumerate(net, ['ill[p]']))[1]).toBeCloseTo(0.25 * 0.1 + 0.5 * 0.46 + 0.25 * 0.676, 12)
  })

  it('pools counts through the aggregate when fitting, and the aggregated variable pools as before', () => {
    const model = plateModel([grade(), outcomeByCount()])
    const elements = { student: students(2), course: ['c1', 'c2', 'c3', 'c4'] }
    const passes: Record<string, [boolean, boolean]> = {
      c1: [true, true],
      c2: [true, true],
      c3: [true, false],
      c4: [false, false],
    }
    const good: Record<string, boolean> = { c1: true, c2: true, c3: false, c4: false }
    const observations: PlateObservation[] = Object.entries(passes).flatMap(([course, ps]) => [
      ...ps.map(
        (pass, i): PlateObservation => ({
          variable: 'grade',
          index: { student: `s${i + 1}`, course },
          state: pass ? 'pass' : 'fail',
        }),
      ),
      { variable: 'outcome', index: { course }, state: good[course] ? 'good' : 'bad' },
    ])
    const fitted = fitPlateModel(model, elements, observations)
    expect(fitted.variables.find((v) => v.name === 'grade')?.cpt).toEqual([3 / 8, 5 / 8])
    // Count 0 (c4): bad. Count 1 (c3): bad. Count 2 (c1, c2): good.
    expect(fitted.variables.find((v) => v.name === 'outcome')?.cpt).toEqual([1, 0, 1, 0, 0, 1])
  })

  it('leaves a noisy-OR variable as it is when fitting', () => {
    const exposure: PlateVariable = {
      name: 'exposure',
      states: ['no', 'yes'],
      plates: ['p', 's'],
      parents: [],
      cpt: [0.5, 0.5],
    }
    const ill: PlateVariable = {
      name: 'ill',
      states: ['no', 'yes'],
      plates: ['p'],
      parents: [],
      aggregates: [{ aggregate: 'noisyOr', node: 'exposure', strength: 0.4 }],
      cpt: [],
    }
    const fitted = fitPlateModel(plateModel([exposure, ill]), { p: ['a'], s: ['x'] }, [
      { variable: 'ill', index: { p: 'a' }, state: 'yes' },
    ])
    expect(fitted.variables.find((v) => v.name === 'ill')?.cpt).toEqual([])
  })

  it('rejects an aggregated variable missing a plate of the child, a cycle through an aggregate, and a wrong CPT size', () => {
    const lone: PlateVariable = { name: 'lone', states: ['a', 'b'], plates: ['x'], parents: [], cpt: [0.5, 0.5] }
    const child: PlateVariable = {
      name: 'child',
      states: ['a', 'b'],
      plates: ['y'],
      parents: [],
      aggregates: [{ aggregate: 'mode', node: 'lone' }],
      cpt: [0.5, 0.5, 0.5, 0.5],
    }
    expect(() => plateModel([lone, child])).toThrow(/plate y/)
    const a: PlateVariable = {
      name: 'a',
      states: ['0', '1'],
      plates: ['x'],
      parents: [],
      aggregates: [{ aggregate: 'mode', node: 'b' }],
      cpt: [0.5, 0.5, 0.5, 0.5],
    }
    const b: PlateVariable = { ...a, name: 'b', aggregates: [{ aggregate: 'mode', node: 'a' }] }
    expect(() => plateModel([a, b])).toThrow(/cycle/)
    expect(() => plateModel([grade(), { ...outcomeByCount(), cpt: [0.5, 0.5] }])).toThrow(/needs 6 CPT entries/)
    expect(() => plateModel([{ ...outcomeByCount(), aggregates: [{ aggregate: 'mode', node: 'nobody' }] }])).toThrow(
      /unknown variable/,
    )
    const wide: PlateVariable = { ...grade(), parents: [] }
    expect(() =>
      plateModel([
        wide,
        { ...outcomeByCount(), aggregates: [{ aggregate: 'noisyOr', node: 'grade', strength: 1.5 }], cpt: [] },
      ]),
    ).toThrow(/strength/)
  })

  it('refuses a group whose aggregate table would be too large', () => {
    const model = plateModel([grade(), outcomeByCount()])
    expect(() => groundPlateModel(model, { student: students(18), course: ['c1'] })).toThrow(/rows/)
  })
})
