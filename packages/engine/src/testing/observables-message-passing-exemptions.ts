/**
 * The exemptions of the observability test of message-passing: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [
    {
      rule: 'R1.never-emitted',
      why: 'day one: declared and never emitted (O-F06)',
      cases: [
        'epMethod',
        'vmpMethod',
        'bpMethod',
        'powerEpMethod',
        'alphaEpMethod',
        'numericEpMethod',
        'ecMethod',
        'stochasticEpMethod',
        'regionBpMethod',
        'ampMethod',
      ],
    },
  ],
  floors: [
    ['messagePassingAlgorithm', 2, 0, 0, 0],
    ['epAlgorithm', 2, 0, 0, 0],
    ['bpAlgorithm', 2, 0, 0, 0],
    ['vmpAlgorithm', 2, 0, 0, 0],
    ['powerEpAlgorithm', 2, 0, 0, 0],
    ['alphaEpAlgorithm', 2, 0, 0, 0],
    ['numericEpAlgorithm', 2, 0, 0, 0],
    ['ecAlgorithm', 2, 0, 0, 0],
    ['stochasticEpAlgorithm', 1, 0, 0, 0],
    ['stochasticVmpAlgorithm', 2, 0, 0, 0],
    ['structuredVmpAlgorithm', 1, 0, 0, 0],
    ['regionBpAlgorithm', 2, 0, 0, 0],
    ['ampAlgorithm', 1, 0, 0, 0],
    ['trueskillThroughTimeAlgorithm', 1, 0, 0, 0],
    ['epMethod', 2, 0, 0, 2],
    ['vmpMethod', 2, 0, 0, 2],
    ['bpMethod', 2, 0, 0, 2],
    ['powerEpMethod', 2, 0, 0, 2],
    ['alphaEpMethod', 2, 0, 0, 2],
    ['numericEpMethod', 2, 0, 0, 2],
    ['ecMethod', 2, 0, 0, 2],
    ['stochasticEpMethod', 1, 0, 0, 0],
    ['regionBpMethod', 2, 0, 0, 1],
    ['ampMethod', 1, 0, 0, 0],
    ['trueskillThroughTime', 2, 0, 0, 0],
    ['runAnytime', 2, 0, 0, 0],
  ],
}
