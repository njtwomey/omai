/**
 * The exemptions of the observability test of agents: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['banditAlgorithm', 0, 0, 2, 0],
    ['successiveEliminationAlgorithm', 0, 0, 4, 2],
    ['medianEliminationAlgorithm', 0, 0, 2, 2],
    ['lucbAlgorithm', 0, 0, 4, 1],
    ['trackAndStopAlgorithm', 0, 0, 2, 1],
    ['tabularAdversarialImitation', 2, 0, 2, 0],
    ['gittinsAlgorithm', 1, 0, 4, 0],
    ['maxEntIrlAlgorithm', 1, 0, 2, 0],
    ['tabularIqlAlgorithm', 1, 0, 1, 0],
    ['grpoAlgorithm', 2, 0, 2, 0],
    ['daggerAlgorithm', 3, 0, 0, 0],
    ['alphaZeroAlgorithm', 4, 0, 0, 0],
    ['fictitiousSelfPlayAlgorithm', 2, 0, 0, 0],
    ['selfPlayAlgorithm', 1, 0, 0, 0],
    ['offlineAlgorithm', 2, 0, 0, 0],
    ['offlineAlgorithm:cql', 3, 0, 0, 0],
    ['offlineAlgorithm:bcq', 4, 0, 0, 0],
    ['offlineAlgorithm:iql', 4, 0, 0, 0],
    ['offlineAlgorithm:td3bc', 3, 0, 0, 0],
    ['offlineAlgorithm:decisionTransformer', 2, 0, 0, 0],
    ['fitDynamicsEnsemble', 1, 0, 0, 0],
    ['dynamicsEnsemble', 1, 0, 0, 0],
    ['preferenceRewardModel', 2, 0, 2, 1],
    ['preferencePolicy', 4, 0, 2, 1],
    ['preferencePolicy:grpo', 4, 0, 2, 1],
    ['gittinsIndex', 1, 0, 4, 0],
    ['runBandit', 0, 0, 2, 0],
    ['runBestArm', 0, 0, 4, 1],
    ['tabularIql', 1, 0, 1, 0],
    ['maxEntIrl', 1, 0, 2, 0],
    ['dagger', 3, 0, 0, 0],
    ['alphaZero', 4, 0, 0, 0],
    ['selfPlay', 1, 0, 0, 0],
    ['fictitiousSelfPlay', 2, 0, 0, 0],
    ['trainOffline', 2, 0, 0, 0],
  ],
}
