/**
 * The table of the observability test of signal: one row per indexed algorithm and the one-call filters and
 * decompositions that take a tracer. The data are a short record of two tones, a second record to filter against and two
 * small images. Not part of the public API: `lib/signal/observables.test.ts` reads it, with the exemptions beside it.
 */

import { key } from '../lib/random/index.ts'
import * as S from '../lib/signal/index.ts'
import { add, arange, div, equal, full, mul, reshape, sin, toFlat, where } from '../lib/tensor/index.ts'
import { failureFixture, type ObservableCase, onlineCase, pathCase, solverCase } from '../lib/trace/index.ts'

const i = arange(64)
const x = toFlat(add(sin(div(i, 2)), sin(div(i, 11))))
const d = toFlat(sin(div(i, 2)))
const huge = toFlat(mul(add(sin(div(i, 2)), 2), 1e200))
const frame = (shift: number) => reshape(sin(div(add(arange(64), shift), 3)), [8, 8])
const flat = full([8, 8], Number.NaN)
// Two markers, in opposite corners.
const corners = arange(64)
const markers = reshape(add(where(equal(corners, 0), 1, 0), where(equal(corners, 63), 2, 0)), [8, 8])

// A table filled row by row, a flood by level and a merge of edges: a set amount of work, with no objective.
const counted = { R3: 'it does a set amount of work, one part per step: nothing is optimised' }

// The updates are iterated to a fixed point and no objective is evaluated: the change of the iterate is what is tested.
const fixedPoint = { 'R3.objective': 'it iterates its update equations to a fixed point and evaluates no objective' }

/** The cases of signal. */
export const cases: readonly ObservableCase[] = [
  onlineCase('adaptiveFilterAlgorithm:lms', () => S.adaptiveFilterAlgorithm('lms', x, d, { taps: 4 }), {
    steps: 64,
    failure: failureFixture(() => S.adaptiveFilterAlgorithm('lms', x, d, { taps: 4, mu: 1e30 })),
  }),
  onlineCase('adaptiveFilterAlgorithm:rls', () => S.adaptiveFilterAlgorithm('rls', x, d, { taps: 4 }), { steps: 64 }),
  solverCase('dtwAlgorithm', () => S.dtwAlgorithm(x, d), {
    steps: 64,
    skip: counted,
    failure: failureFixture(() => S.dtwAlgorithm(toFlat(mul(arange(64), Number.NaN)), d)),
  }),
  solverCase('emdAlgorithm', () => S.emdAlgorithm(x, { maxImfs: 2 }), { steps: 200, skip: counted }),
  solverCase('eemdAlgorithm', () => S.eemdAlgorithm(x, { key: key(1), trials: 3, maxImfs: 2 }), {
    steps: 3,
    skip: counted,
  }),
  solverCase('ceemdanAlgorithm', () => S.ceemdanAlgorithm(x, { key: key(1), trials: 3, maxImfs: 2 }), {
    steps: 3,
    skip: counted,
  }),
  solverCase('vmdAlgorithm', () => S.vmdAlgorithm(x, { k: 2 }), {
    steps: 200,
    skip: fixedPoint,
    failure: failureFixture(() => S.vmdAlgorithm(huge, { k: 2 })),
  }),
  solverCase('hornSchunckAlgorithm', () => S.image.hornSchunckAlgorithm(frame(0), frame(0.3)), {
    steps: 60,
    skip: fixedPoint,
    failure: failureFixture(() => S.image.hornSchunckAlgorithm(flat, frame(0.3))),
  }),
  solverCase('lttbAlgorithm', () => S.lttbAlgorithm(i, x, 12), { steps: 12, skip: counted }),
  solverCase('watershedAlgorithm', () => S.image.watershedAlgorithm(frame(0), markers, { levels: 4 }), {
    steps: 4,
    skip: counted,
  }),
  solverCase('felzenszwalbAlgorithm', () => S.image.felzenszwalbAlgorithm(frame(0), { minSize: 4 }), {
    steps: 500,
    skip: counted,
  }),
  pathCase('adaptiveFilter', (tracer, policy) => S.adaptiveFilter('nlms', x, d, { taps: 4, tracer, policy })),
  pathCase('vmd', (tracer, policy) => S.vmd(x, { k: 2, tracer, policy })),
  pathCase('hornSchunck', (tracer, policy) =>
    S.image.hornSchunck(frame(0), frame(0.3), { maxIter: 20, tracer, policy }),
  ),
]

/** Indexed methods of signal with no case, and why. */
export const notCovered: Readonly<Record<string, string>> = {}
