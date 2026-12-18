import { describe, expect, it } from 'vitest'
import { item, sum, toArray, toFlat } from '../tensor/index.ts'
import { MOLECULES } from './_molecules.ts'
import { smallMolecules } from './graphs.ts'
import { countFingerprints, moleculeGraph } from './molecules.ts'

describe('moleculeGraph', () => {
  it('has the atoms, bonds, formula, weight and rings of acetic acid and of benzene', () => {
    const acid = moleculeGraph('CC(=O)O')
    expect(acid.data.graphs[0]?.nNodes).toBe(4)
    expect(acid.data.graphs[0]?.edges.shape).toEqual([3, 2])
    expect(acid.truth.extra?.['formula']).toBe('C2H4O2')
    expect(acid.truth.extra?.['molecularWeight']).toBeCloseTo(60.052, 3)
    expect(acid.truth.extra?.['ringCount']).toBe(0)
    expect(toFlat(acid.data.graphLabels as never)).toEqual([0])

    const benzene = moleculeGraph('c1ccccc1')
    expect(benzene.data.graphs[0]?.nNodes).toBe(6)
    expect(benzene.data.graphs[0]?.edges.shape).toEqual([6, 2])
    expect(benzene.truth.extra?.['formula']).toBe('C6H6')
    expect(benzene.truth.extra?.['molecularWeight']).toBeCloseTo(78.114, 3)
    expect(benzene.truth.extra?.['ringCount']).toBe(1)
    expect(toFlat(benzene.data.graphLabels as never)).toEqual([1])
  })

  it('is the same graph and properties that smallMolecules has for each of its molecules', () => {
    const all = smallMolecules()
    for (const [i, m] of MOLECULES.entries()) {
      const one = moleculeGraph(m.smiles)
      const a = one.data.graphs[0]
      const b = all.data.graphs[i]
      expect(toFlat(a?.edges as never), m.name).toEqual(toFlat(b?.edges as never))
      expect(toFlat(a?.nodeFeatures as never), m.name).toEqual(toFlat(b?.nodeFeatures as never))
      expect((one.truth.extra ?? {})['formula'], m.name).toBe(((all.truth.extra ?? {})['formulas'] as string[])[i])
      expect((one.truth.extra ?? {})['molecularWeight'], m.name).toBe(
        ((all.truth.extra ?? {})['molecularWeights'] as number[])[i],
      )
      expect((one.truth.extra ?? {})['ringCount'], m.name).toBe(((all.truth.extra ?? {})['ringCounts'] as number[])[i])
    }
  })

  it('refuses a string with no atoms', () => {
    expect(() => moleculeGraph('')).toThrow()
  })
})

describe('countFingerprints', () => {
  const rows = (x: Parameters<typeof toArray>[0]): number[][] => toArray(x) as number[][]

  it('is the same for the same molecule written from different atoms', () => {
    const pairs = [
      ['CCO', 'OCC'],
      ['CC(=O)O', 'OC(C)=O'],
      ['c1ccccc1', 'c1cc(ccc1)'],
      ['CC(C)C', 'C(C)(C)C'],
    ] as const
    for (const [a, b] of pairs) {
      const [x, y] = rows(countFingerprints([a, b], { radius: 3, bits: 512 })) as [number[], number[]]
      expect(x, a).toEqual(y)
    }
  })

  it('counts every atom once at every radius, whatever the folding', () => {
    for (const radius of [0, 1, 2, 3]) {
      const fp = rows(
        countFingerprints(
          MOLECULES.map((m) => m.smiles),
          { radius, bits: 16 },
        ),
      )
      for (const [i, m] of MOLECULES.entries()) {
        const atoms = (fp[i] as number[]).reduce((a, b) => a + b, 0) / (radius + 1)
        const expected = moleculeGraph(m.smiles).data.graphs[0]?.nNodes
        expect(atoms, `${m.name} radius ${radius}`).toBe(expected)
      }
    }
    expect(item(sum(countFingerprints(['CCO'])))).toBe(9)
  })

  it('has at radius 0 one count per kind of atom: propane has two kinds, 2 and 1, and ethanol three', () => {
    const [propane, ethanol] = rows(countFingerprints(['CCC', 'CCO'], { radius: 0, bits: 4096 })) as [
      number[],
      number[],
    ]
    expect(propane.filter((v) => v > 0).sort()).toEqual([1, 2])
    expect(ethanol.filter((v) => v > 0)).toEqual([1, 1, 1])
  })

  it('gives every one of the small molecules its own fingerprint', () => {
    const fp = rows(
      countFingerprints(
        MOLECULES.map((m) => m.smiles),
        { radius: 2, bits: 4096 },
      ),
    )
    expect(new Set(fp.map((r) => r.join(','))).size).toBe(MOLECULES.length)
  })

  it('finds molecules that share neighbourhoods alike, and tells the aromatic ones from the rest by their nearest neighbour', () => {
    const tanimoto = (a: number[], b: number[]): number => {
      let low = 0
      let high = 0
      for (const [i, v] of a.entries()) {
        low += Math.min(v, b[i] as number)
        high += Math.max(v, b[i] as number)
      }
      return low / high
    }
    const [ethanol, propanol, benzene] = rows(countFingerprints(['CCO', 'CCCO', 'c1ccccc1'], { bits: 4096 })) as [
      number[],
      number[],
      number[],
    ]
    expect(tanimoto(ethanol, propanol)).toBeGreaterThan(tanimoto(ethanol, benzene) + 0.3)

    const fp = rows(
      countFingerprints(
        MOLECULES.map((m) => m.smiles),
        { bits: 4096 },
      ),
    )
    const label = toFlat(smallMolecules().data.graphLabels as never)
    let right = 0
    for (const [i, f] of fp.entries()) {
      let best = -1
      let nearest = 0
      for (const [j, g] of fp.entries()) {
        if (j === i) continue
        const s = tanimoto(f, g)
        if (s > best) {
          best = s
          nearest = j
        }
      }
      if (label[nearest] === label[i]) right++
    }
    const majority = Math.max(label.filter((v) => v === 1).length, label.filter((v) => v === 0).length) / label.length
    expect(right / fp.length).toBeGreaterThan(majority + 0.25)
  })

  it('refuses a negative radius and no bits', () => {
    expect(() => countFingerprints(['CC'], { radius: -1 })).toThrow()
    expect(() => countFingerprints(['CC'], { bits: 0 })).toThrow()
  })
})
