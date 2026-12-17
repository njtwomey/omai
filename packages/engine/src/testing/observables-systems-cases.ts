/**
 * The table of the observability test of systems: the simulation of a response and the search for the peak gain, on
 * systems of one or two states, with the one-call forms. Not part of the public API: `lib/systems/observables.test.ts`
 * reads it, with the exemptions beside it.
 */

import * as systems from '../lib/systems/index.ts'
import { failureFixture, type ObservableCase, pathCase, simulationCase, solverCase } from '../lib/trace/index.ts'

const oscillator = () => systems.tf([1], [1, 0.2, 1])
const twoOutputs = () =>
  systems.ss(
    [
      [0, 1],
      [-1, -1],
    ],
    [[0], [1]],
    [
      [1, 0],
      [0, 1],
    ],
    [[0], [0]],
  )
const inputs = [1, 1, 1, 1]
const times = [0, 1, 2, 3]

export const cases: readonly ObservableCase[] = [
  simulationCase('lsimAlgorithm', () => systems.lsimAlgorithm(twoOutputs(), inputs, times).algorithm, {
    failure: failureFixture(() => systems.lsimAlgorithm(oscillator(), [1, Number.NaN, 1, 1], times).algorithm),
  }),
  solverCase('hinfNormAlgorithm', () => systems.hinfNormAlgorithm(oscillator())),

  pathCase('lsim', (tracer, policy) => systems.lsim(oscillator(), inputs, times, { tracer, policy })),
  pathCase('stepInfo', (tracer, policy) => systems.stepInfo(oscillator(), { tracer, policy, n: 20 })),
  pathCase('hinfNorm', (tracer, policy) => systems.hinfNorm(oscillator(), { tracer, policy })),
]

export const notCovered: Readonly<Record<string, string>> = {}
