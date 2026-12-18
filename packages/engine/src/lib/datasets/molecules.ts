/**
 * Molecules from SMILES strings as data: one molecule as a graph with its exact properties (`moleculeGraph`, the same
 * graph `smallMolecules` has for each of its molecules) and count fingerprints that describe molecules by the atom
 * neighbourhoods they contain (`countFingerprints`, in the manner of Morgan or ECFP fingerprints), the vectors that
 * fingerprint-based property predictors and similarity searches work on.
 */

import { OmaiError } from '../base/index.ts'
import { type Generated, type GraphData, graphData } from '../data/index.ts'
import { oneHot, stack, sum, type Tensor, tensor, zeros } from '../tensor/index.ts'
import { formulaOf, MOLECULE_ELEMENTS, molecularWeightOf, moleculeRecord, parseSmiles } from './_molecules.ts'

/**
 * One molecule, read from a SMILES string (the organic subset: branches, rings, double, triple and aromatic bonds, no
 * charges or bracket atoms), as a heavy-atom graph: node labels are elements, edge labels bond types, node features the
 * element, the implicit hydrogens and aromaticity. The truth has the formula (with implicit hydrogens), the molecular
 * weight, the ring count (the cyclomatic number) and the element and bond names behind the labels.
 *
 * @param smiles - The SMILES string.
 * @returns The graph and its exact properties.
 * @throws OmaiError with code `value` for a string that is not in the supported subset.
 * @index function One molecule from SMILES as a graph, with formula, weight and ring count.
 * @example
 * ```ts
 * import { moleculeGraph } from 'omai-engine/datasets'
 * moleculeGraph('CC(=O)O').truth.extra?.['formula'] // => 'C2H4O2'
 * ```
 */
export function moleculeGraph(smiles: string): Generated<GraphData> {
  const p = parseSmiles(smiles)
  if (p.atoms.length === 0) throw new OmaiError('value', `moleculeGraph: no atoms in ${JSON.stringify(smiles)}`)
  const aromatic = p.aromatic.some(Boolean)
  return {
    data: graphData([moleculeRecord(p)], {
      graphLabels: [aromatic ? 1 : 0],
      classes: ['aliphatic', 'aromatic'],
      meta: {
        name: 'moleculeGraph',
        description: `The molecule ${smiles} as a heavy-atom graph.`,
        source: 'omai (SMILES)',
      },
    }),
    truth: {
      extra: {
        smiles,
        formula: formulaOf(p),
        molecularWeight: molecularWeightOf(p),
        ringCount: p.bonds.length - p.atoms.length + 1,
        hydrogens: [...p.hydrogens],
        elements: MOLECULE_ELEMENTS,
        bondTypes: ['single', 'double', 'triple', 'aromatic'],
      },
    },
  }
}

/** Options of {@link countFingerprints}. */
export interface FingerprintOptions {
  /** How many bonds out from each atom the neighbourhoods reach (default 2, the diameter-4 ECFP4). */
  readonly radius?: number
  /** The length of the folded fingerprint (default 2048). */
  readonly bits?: number
}

/** One 32-bit step of a hash (FNV-1a over small integers). */
function mix(h: number, v: number): number {
  return Math.imul((h ^ v) >>> 0, 16777619) >>> 0
}

/**
 * Count fingerprints of molecules: every atom gets an identifier from its element, number of heavy neighbours,
 * hydrogens and aromaticity, and at each of `radius` rounds the identifier is rebuilt from the atom's own and its
 * neighbours' (with the bond orders), so it names the neighbourhood out to that many bonds. Each identifier at each
 * radius adds one to a count at its place in a vector of `bits` (the identifier modulo `bits`). The numbering of
 * atoms in the SMILES does not matter: the same molecule written two ways gives the same fingerprint, and the counts
 * of a molecule sum to its atoms times `radius + 1`. Similar molecules share neighbourhoods and so counts.
 *
 * @param smiles - One SMILES string per molecule.
 * @param options - The radius and the length.
 * @returns The counts, `[molecules, bits]`.
 * @index function Morgan-style count fingerprints of molecules from SMILES.
 * @example
 * ```ts
 * import { countFingerprints } from 'omai-engine/datasets'
 * import { toFlat, sum, item } from 'omai-engine/tensor'
 * item(sum(countFingerprints(['CCO']))) // => 9
 * ```
 */
export function countFingerprints(smiles: readonly string[], options: FingerprintOptions = {}): Tensor {
  const radius = options.radius ?? 2
  const bits = options.bits ?? 2048
  if (!(radius >= 0 && Number.isInteger(radius)))
    throw new OmaiError('value', 'countFingerprints: radius must be a whole number')
  if (!(bits >= 1 && Number.isInteger(bits)))
    throw new OmaiError('value', 'countFingerprints: bits must be a positive whole number')
  const rows: Tensor[] = []
  for (const s of smiles) {
    const p = parseSmiles(s)
    const neighbours = p.atoms.map((): [number, number][] => [])
    for (const [a, b, order] of p.bonds) {
      neighbours[a]?.push([b, Math.round(order * 2)])
      neighbours[b]?.push([a, Math.round(order * 2)])
    }
    let ids = p.atoms.map((atom, i) => {
      let h = 2166136261
      for (const v of [
        MOLECULE_ELEMENTS.indexOf(atom),
        neighbours[i]?.length ?? 0,
        p.hydrogens[i] ?? 0,
        p.aromatic[i] === true ? 1 : 0,
      ])
        h = mix(h, v + 1)
      return h
    })
    // The place of every identifier at every radius in the vector, counted by one-hot rows.
    const places: number[] = []
    for (let r = 0; r <= radius; r++) {
      for (const id of ids) places.push((mix(id, r + 1) >>> 0) % bits)
      if (r === radius) break
      ids = ids.map((id, i) => {
        const around = (neighbours[i] ?? [])
          .map(([j, order]) => mix(mix(2166136261, order), ids[j] ?? 0))
          .sort((a, b) => a - b)
        return around.reduce((h, v) => mix(h, v), mix(2166136261, id))
      })
    }
    rows.push(sum(oneHot(tensor(places, { dtype: 'int32' }), bits), 0) as Tensor)
  }
  return rows.length === 0 ? zeros([0, bits]) : (stack(rows) as Tensor)
}
