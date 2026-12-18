/**
 * The table of the observability test of survival: one row per indexed algorithm and estimator, the exported stepped
 * algorithms and the one-call regressions that take a tracer. The data are twenty-four subjects, a quarter of them
 * censored, with two covariates. Not part of the public API: `lib/survival/observables.test.ts` reads it, with the
 * exemptions beside it.
 */

import { smoothSolverConfig } from '../lib/optim/index.ts'
import * as S from '../lib/survival/index.ts'
import { add, arange, cos, greater, mod, mul, sin, stack, where } from '../lib/tensor/index.ts'
import { estimatorCase, failureFixture, type ObservableCase, pathCase, solverCase } from '../lib/trace/index.ts'

const i = arange(24)
const time = add(mod(mul(i, 7), 24), 1)
const event = where(greater(mod(i, 4), 0), 1, 0)
const x = stack([sin(mul(i, 1.3)), cos(mul(i, 0.7))], 1)
const cause = mod(i, 3)
// The data checks take a covariate that is not a number: the likelihood is then lost from the first step.
const lost = mul(x, Number.NaN)
const stochastic = smoothSolverConfig({ kind: 'gradient' })
const data = { x, time, event }

// The counting estimate and the forest do a set amount of work: there is no objective and nothing stops on a test.
const counted = { R3: 'it takes one subject, or grows one tree, per step: nothing is optimised' }

/** The cases of survival. */
export const cases: readonly ObservableCase[] = [
  solverCase('kaplanMeierAlgorithm', () => S.kaplanMeierAlgorithm(time, event), { steps: 24, skip: counted }),
  solverCase('survivalForestAlgorithm', () => S.survivalForestAlgorithm({ x, time, event }, { trees: 5 }), {
    randomSteps: true,
    steps: 5,
    skip: counted,
  }),
  estimatorCase('coxRegression', () => S.coxRegression(), data),
  estimatorCase('coxRegression:late', () => S.coxRegression(), {
    ...data,
    entry: where(greater(mod(i, 3), 0), 0, mul(time, 0.5)),
  }),
  estimatorCase('randomSurvivalForest', () => S.randomSurvivalForest({ trees: 5 }), data, {
    randomSteps: true,
    skip: counted,
  }),
  solverCase('coxAlgorithm', () => S.coxAlgorithm(S.coxData(time, event, x)), {
    steps: 40,
    failure: failureFixture(() => S.coxAlgorithm(S.coxData(time, event, lost))),
  }),
  solverCase('aftAlgorithm', () => S.aftAlgorithm(S.aftData(time, event, x)), {
    steps: 60,
    failure: failureFixture(() => S.aftAlgorithm(S.aftData(time, event, lost))),
  }),
  solverCase('coxAlgorithm:gradient', () => S.coxAlgorithm(S.coxData(time, event, x), { solver: stochastic }), {
    steps: 40,
  }),
  pathCase('coxPh', (tracer, policy) => S.coxPh(S.coxData(time, event, x), {}, { tracer, policy })),
  pathCase('aft', (tracer, policy) => S.aft(S.aftData(time, event, x), {}, { tracer, policy })),
  pathCase('coxPath', (tracer, policy) => S.coxPath(S.coxData(time, event, x), { nLambda: 6, tracer, policy })),
  pathCase('cvCoxPath', (tracer, policy) =>
    S.cvCoxPath(S.coxData(time, event, x), { nLambda: 6, folds: 3, tracer, policy }),
  ),
  pathCase('fineGray', (tracer, policy) => S.fineGray(S.fineGrayData(time, cause, x), {}, { tracer, policy })),
  pathCase('discreteHazard', (tracer, policy) =>
    S.discreteHazard(S.personPeriod(time, event, x, [0, 6, 12, 18, 24]), {}, { tracer, policy }),
  ),
]

/** Indexed methods of survival with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
