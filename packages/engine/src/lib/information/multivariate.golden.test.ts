import { describe, it } from 'vitest'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { stack, type Tensor, tensor, type Value } from '../tensor/index.ts'
import * as I from './index.ts'

type Params = Readonly<Record<string, unknown>>
type Call = (xs: readonly Tensor[], p: Params) => Value
const at = (xs: readonly Tensor[], i: number): Tensor => xs[i] as Tensor

function atoms(x: Tensor, p: Params): Value {
  const r = I.partialInformation(x, { measure: p['measure'] as I.PidMeasure })
  return tensor([r.redundancy, r.uniqueFirst, r.uniqueSecond, r.synergy])
}

const CALLS: Readonly<Record<string, Call>> = {
  totalCorrelation: (x, p) => I.totalCorrelation(at(x, 0), p),
  dualTotalCorrelation: (x, p) => I.dualTotalCorrelation(at(x, 0), p),
  oInformation: (x, p) => I.oInformation(at(x, 0), p),
  variationOfInformation: (x, p) => I.variationOfInformation(at(x, 0), p),
  specificInformation: (x) => stack([I.specificInformation(at(x, 0), 0), I.specificInformation(at(x, 0), 1)]),
  partialInformation: (x, p) => atoms(at(x, 0), p),
}

describe('information/multivariate against pyitlib, numpy and scipy.optimize', () => {
  for (const c of loadFixture('information/multivariate').cases) {
    it(c.name, () => {
      const call = CALLS[c.fn]
      if (call === undefined) throw new Error(`no function ${c.fn}`)
      expectMatches(
        call(
          c.inputs.map((x) => decode(x) as Tensor),
          c.params,
        ),
        c.output,
        c.rtol,
        c.atol,
        c.name,
      )
    })
  }
})
