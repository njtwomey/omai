// The cells of the targets with thirty and fifty coordinates that two gaps of the suite were about (Pathfinder's history, the budget
// of the plain estimators), as the cells measure them.
import { describe, expect, it } from 'vitest'
import { type ViCell, viCell } from './vi-matrix.ts'
import { type ViSetting, viSettings } from './vi-settings.ts'
import { viTarget } from './vi-target-list.ts'

const setting = (name: string): ViSetting => {
  const s = viSettings('default').find((x) => x.name === name)
  if (s === undefined) throw new Error(`no setting ${name}`)
  return s
}

/** The cell of a target as the suite declares it, or at the plain budget of 1. */
const cell = (target: string, name: string, plain = false): ViCell => {
  const t = viTarget(target)
  return viCell(plain ? { ...t, budget: 1 } : t, setting(name))
}

describe('Pathfinder on many coordinates', () => {
  it('agrees on the fifty-dimensional Gaussian with the history that holds the coordinates', () => {
    const c = cell('gaussian-50d-autoregressive', 'method:pathfinder')
    expect(c.verdict).toBe('agrees')
    expect(c.sdRatioMin).toBeGreaterThan(0.5)
  })
})
