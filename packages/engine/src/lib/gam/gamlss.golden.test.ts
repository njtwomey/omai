import { describe, expect, it } from 'vitest'
import { extendedModelOf } from '../../testing/extended.ts'
import { decode, expectMatches, loadFixture } from '../../testing/golden.ts'
import { num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { toFlat } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { GAMLSS_DEFAULTS, type GamlssMode, gamlssAlgorithm } from './gamlss.ts'

// The GAMLSS families of the extended-family reference (gam/extended: numpy and scipy, with finite-difference derivatives
// of scipy's densities): the three algorithms, Newton on the joint problem and the Cole-Green and Rigby-Stasinopoulos
// cycles, reach the same penalised fit at a fixed smoothing parameter, and the Newton one the same REML selection.
const MODES: readonly GamlssMode[] = ['newton', 'cg', 'rs']
const cases = loadFixture('gam/extended').cases.filter((c) => String(c.params['family'] ?? '').startsWith('gamlss'))

describe('gamlssAlgorithm against the extended-family reference', () => {
  for (const c of cases) {
    const fixed = c.fn === 'extendedFixed'
    for (const mode of fixed ? MODES : (['newton'] as const)) {
      it(`${c.name} (${mode})`, () => {
        const inputs = c.inputs.map((x) => decode(x) as Tensor)
        const params = Object.fromEntries(Object.entries(c.params).map(([k, v]) => [k, decode(v)]))
        const model = extendedModelOf(inputs, params, true)
        const hyper = {
          ...GAMLSS_DEFAULTS,
          mode,
          method: fixed ? ('fixed' as const) : ('reml' as const),
          sp: fixed ? [Math.exp(num(params, 'logLambda'))] : undefined,
          aux: fixed ? Array.from(toFlat(params['aux'] as Tensor)) : undefined,
          tol: 1e-12,
          maxIterations: 400,
        }
        const { state } = runAlgorithm(gamlssAlgorithm(model, hyper), { maxSteps: 400 })
        expect(state.converged, str(params, 'family')).toBe(true)
        const got = fixed
          ? { coef: state.beta, logLik: [state.logLik], edf: [state.edf], criterion: [state.criterion] }
          : {
              logLambda: state.logLambda,
              aux: state.aux,
              criterion: [state.criterion],
              edf: [state.edf],
              logLik: [state.logLik],
            }
        for (const [key, expected] of Object.entries(c.output as Record<string, unknown>)) {
          const value = got[key as keyof typeof got] as readonly number[] | undefined
          if (value === undefined) throw new Error(`${c.name}: no output ${key}`)
          expectMatches(toTensor(value), expected, c.rtol, c.atol, `${c.name}/${key}`)
        }
      })
    }
  }
})

import { fromStorage } from '../tensor/index.ts'

const toTensor = (v: readonly number[]): Tensor => fromStorage(Float64Array.from(v), [v.length], 'float64') as Tensor
