import { goldenSuite, type Params } from '../../testing/suite.ts'
import { asTensor, type Tensor, toFlat } from '../tensor/index.ts'
import * as C from './index.ts'

const vec = (...parts: readonly (readonly number[])[]): Tensor => asTensor(parts.flat()) as Tensor

goldenSuite('policy trees and held-out checks of effect estimates', 'causal/policy', {
  policyTree: ([x, scores], p: Params) => {
    const tree = C.policyTree(x ?? [], scores ?? [], { depth: p['depth'] as number })
    return vec([tree.value])
  },
  calibrationTest: ([tau, effects]) => {
    const t = C.calibrationTest(tau ?? [], effects ?? [])
    return vec(
      [t.intercept.value, t.slope.value],
      [t.intercept.standardError ?? 0, t.slope.standardError ?? 0],
      [t.pValue, t.calibratedPValue],
    )
  },
  groupedEffects: ([tau, effects]) => {
    const g = C.groupedEffects(tau ?? [], effects ?? [])
    return vec(
      g.groups.flatMap((group) => [group.predicted, group.estimate.value, group.estimate.standardError ?? 0]),
      [g.calibrationR2],
    )
  },
  targetingCurve: ([tau, effects]) => {
    const c = C.targetingCurve(tau ?? [], effects ?? [], { replicates: 2 })
    return vec(toFlat(c.toc), [c.autoc.value, c.qini.value])
  },
  evaluatePolicy: ([actions, scores]) => {
    const e = C.evaluatePolicy(actions ?? [], scores ?? [])
    return vec([e.value, ...e.arms, e.gain].flatMap((v) => [v.value, v.standardError ?? 0]))
  },
})
