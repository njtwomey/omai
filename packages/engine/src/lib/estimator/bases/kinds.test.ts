import { describe, expect, it } from 'vitest'
import type { EstimatorKind } from '../estimator.ts'
import { kindProbes } from './kinds.ts'

// Every derived path of a kind predicts or maps every training row, so each is dear: a session that subscribes one scalar
// never computes it (rule R6), and 'all' records it on log-spaced steps.
describe('the derived paths of a kind', () => {
  const fitted = () => ({ estimator: 'x', kind: 'classifier' as const, params: {} })
  const kinds: readonly EstimatorKind[] = ['classifier', 'regressor', 'clusterer', 'transformer', 'outlier']
  it.each(kinds)('%s: every path is dear', (kind) => {
    const probes = kindProbes(kind, { data: { x: [[0, 0]] }, fitted })
    const costs = Object.values(probes).map((source) => (source as { readonly cost?: string }).cost)
    expect(costs.length).toBeGreaterThan(0)
    expect(costs.every((c) => c === 'dear')).toBe(true)
  })
})
