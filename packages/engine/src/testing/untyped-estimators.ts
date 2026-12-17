/**
 * The estimators of the agent index that do not list typed channels yet, as `<folder>/<name>`: the ratchet of
 * `lib/learn/bases/channels.ratchet.test.ts`. Names only leave this list (run the test with `OMAI_OBSERVABLES=shrink`);
 * a new estimator lists its channels from the start.
 */

export const untyped: readonly string[] = [
  'agents/fitDynamicsEnsemble',
  'agents/preferenceRewardModel',
  'covariance/mEstimatorScatter',
  'covariance/tylerScatter',
  'decomposition/convolutionalDictionaryMethod',
  'embedding/node2vecEmbedding',
  'embedding/poincareEmbedding',
  'fields/fitFieldMethod',
  'fields/fitNerfMethod',
  'fields/fitSplatsMethod',
  'learn/columnTransformer',
  'learn/preprocessing/smotenc',
  'learn/preprocessing/svmSmote',
  'nn/esnFit',
  'nn/variational/lastLayerLaplace',
  'optim/hutchinsonDiagonal',
  'pgm/structured/generalCrfOracle',
  'pgm/structured/graphOracle',
  'pgm/structured/hiddenStateOracle',
  'pgm/structured/partialLabelOracle',
  'pgm/structured/semiMarkovOracle',
  'probprog/variational/estimators/cuboElbo',
  'probprog/variational/estimators/discreteElbo',
  'probprog/variational/estimators/dregElbo',
  'probprog/variational/estimators/fDivergenceElbo',
  'probprog/variational/estimators/forwardKlElbo',
  'probprog/variational/estimators/relaxedElbo',
  'probprog/variational/estimators/stlElbo',
  'probprog/variational/estimators/straightThroughElbo',
  'probprog/variational/estimators/tailAdaptiveElbo',
  'probprog/variational/estimators/traceEnumElbo',
  'probprog/variational/estimators/traceGraphElbo',
  'probprog/variational/estimators/vimcoElbo',
  'stats/noiseContrastiveEstimation',
  'stats/rankingNce',
]
