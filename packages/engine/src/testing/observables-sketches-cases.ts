/**
 * The table of the observability test of sketches: the streaming summaries as stepped algorithms, one item of the stream
 * per step. A sketch descends no objective and has no stop test (it ends with its stream), so each is a simulation. The
 * streams are tiny, and the failures are values that are not numbers where a sketch orders its values. Not part of the
 * public API: `lib/sketches/observables.test.ts` reads it, with the exemptions beside it.
 */

import { key } from '../lib/random/index.ts'
import * as sketches from '../lib/sketches/index.ts'
import { arange, full, mod, mul, toFlat } from '../lib/tensor/index.ts'
import { failureFixture, type ObservableCase, simulationCase } from '../lib/trace/index.ts'

const stream = toFlat(mod(mul(arange(60), 37), 23))
const lost = toFlat(full([4], Number.NaN))
const steps = 80

const table: ObservableCase[] = [
  simulationCase('bloomFilterAlgorithm', () => sketches.bloomFilterAlgorithm({ items: stream, bits: 64, hashes: 3 }), {
    steps,
  }),
  simulationCase('countMinAlgorithm', () => sketches.countMinAlgorithm({ items: stream, width: 16, depth: 3 }), {
    steps,
  }),
  simulationCase('cuckooFilterAlgorithm', () => sketches.cuckooFilterAlgorithm({ items: stream, capacity: 64 }), {
    steps,
  }),
  simulationCase('cuckooFilterAlgorithm:full', () => sketches.cuckooFilterAlgorithm({ items: stream, capacity: 8 }), {
    steps,
  }),
  simulationCase('gkSummaryAlgorithm', () => sketches.gkSummaryAlgorithm({ epsilon: 0.1, items: stream }), {
    steps,
    failure: failureFixture(() => sketches.gkSummaryAlgorithm({ epsilon: 0.1, items: lost })),
  }),
  simulationCase('hyperLogLogAlgorithm', () => sketches.hyperLogLogAlgorithm({ items: stream, precision: 4 }), {
    steps,
  }),
  simulationCase('kllSketchAlgorithm', () => sketches.kllSketchAlgorithm({ k: 8, key: key(0), items: stream }), {
    steps,
    failure: failureFixture(() => sketches.kllSketchAlgorithm({ k: 8, key: key(0), items: lost })),
  }),
  simulationCase('p2Algorithm', () => sketches.p2Algorithm({ p: 0.5, items: stream }), {
    steps,
    failure: failureFixture(() => sketches.p2Algorithm({ p: 0.5, items: lost })),
  }),
  simulationCase('reservoirAlgorithm', () => sketches.reservoirAlgorithm({ length: 60, k: 5 }), {
    randomSteps: true,
    steps,
  }),
  simulationCase('skipListAlgorithm', () => sketches.skipListAlgorithm({ keys: stream }), { randomSteps: true, steps }),
  simulationCase('spaceSavingAlgorithm', () => sketches.spaceSavingAlgorithm({ items: stream, k: 4 }), { steps }),
]

/** The cases, one per method or configuration. */
export const cases: readonly ObservableCase[] = table

/** Exports with no case, and why: none of sketches's indexed methods is left out. */
export const notCovered: Readonly<Record<string, string>> = {}
