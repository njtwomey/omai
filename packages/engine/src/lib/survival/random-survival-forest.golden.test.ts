import { describe, expect, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { key } from '../random/index.ts'
import { type Tensor, tensor, toArray, toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import {
  randomSurvivalForest,
  type SurvivalForestHyper,
  type SurvivalSplitRule,
  type SurvivalTree,
  survivalForestAlgorithm,
} from './random-survival-forest.ts'

// The forest is random through its bootstrap samples and its thresholds. The cases fix both: the oracle takes the
// bootstrap counts the engine draws for key 0 (checked below, so that a change of the generator is reported as such),
// every feature is tried and every distinct value is a threshold, and grows each tree from the definitions with
// statsmodels' log-rank test. Nodes where two features cut the node into the same events equally well leave the choice
// of the feature to a random order; the oracle marks them and their feature and threshold are not compared.
const MARKER = -999
const BIG = 1000

const withoutTied = (values: readonly number[], tied: readonly number[]): Tensor =>
  tensor(values.map((v, i) => (tied[i] === 1 ? 0 : v)))

describe('the random survival forest against exhaustive log-rank trees written out with statsmodels', () => {
  for (const c of loadFixture('survival/random_survival_forest').cases) {
    it(c.name, () => {
      const out = c.output as Readonly<Record<string, unknown>>
      const [x, time, event, counts, xq] = c.inputs.map((v) => decode(v) as Tensor) as [
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
      ]
      const p = c.params as { trees: number; minLeaf: number; maxDepth: number; splitRule: SurvivalSplitRule }
      const hyper: Partial<SurvivalForestHyper> = {
        trees: p.trees,
        mtry: 2,
        minLeaf: p.minLeaf,
        nsplit: 0,
        splitRule: p.splitRule,
        ...(p.maxDepth < BIG ? { maxDepth: p.maxDepth } : {}),
      }
      const data = { x, time, event }
      const run = runAlgorithm(survivalForestAlgorithm(data, hyper), { key: key(0), maxSteps: p.trees })
      expect(
        run.state.inBag.map((row) => Array.from(row)),
        'bootstrap counts of key 0 (regenerate the case)',
      ).toEqual(toArray(counts))
      const label = (name: string, b: number): string => `${c.name} tree ${b} ${name}`
      const { rtol, atol } = c
      for (const [b, tree] of run.state.trees.entries()) {
        const at = (name: string): unknown => out[`${name}${b}`]
        const tied = Array.from(toFlat(decode(at('tied')) as Tensor))
        const internal = tree.feature.map((f) => (f >= 0 ? 1 : 0))
        expectMatches(withoutTied(tree.feature, tied), at('feature'), rtol, atol, label('feature', b))
        expectMatches(withoutTied(tree.threshold, tied), at('threshold'), rtol, atol, label('threshold', b))
        for (const name of ['left', 'right', 'size', 'events', 'statistic', 'leafMortality'] as const) {
          const reference = name === 'leafMortality' ? 'mortality' : name
          expectMatches(
            tensor(Array.from(tree[name as keyof SurvivalTree] as number[])),
            at(reference),
            rtol,
            atol,
            label(name, b),
          )
        }
        const end = tree.leafHazard.map((h, i) => (internal[i] === 1 ? MARKER : (h[h.length - 1] ?? 0)))
        expectMatches(tensor(end), at('leafHazard'), rtol, atol, label('leafHazard', b))
      }
      const forest = randomSurvivalForest(hyper).fit(data, { key: key(0) })
      expect(forest.inBag.map((row) => Array.from(row))).toEqual(toArray(counts))
      const grid = Array.from(toFlat(decode(out['grid']) as Tensor))
      expectMatches(forest.cumulativeHazard(xq), out['hazard'], rtol, atol, `${c.name} cumulative hazard`)
      expectMatches(forest.survival(xq), out['survival'], rtol, atol, `${c.name} survival`)
      expectMatches(forest.cumulativeHazard(xq, grid), out['hazardGrid'], rtol, atol, `${c.name} hazard on a grid`)
      expectMatches(forest.mortality(xq), out['mortality'], rtol, atol, `${c.name} mortality`)
      const oob = Array.from(toFlat(forest.oobMortality()), (v) => (Number.isNaN(v) ? MARKER : v))
      expectMatches(tensor(oob), out['oobMortality'], rtol, atol, `${c.name} out-of-bag mortality`)
      expectMatches(forest.oobConcordance(), out['oobConcordance'], rtol, atol, `${c.name} out-of-bag concordance`)
    })
  }
})
