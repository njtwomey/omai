/**
 * The pages of this app that show something of each direction of the EP suite (`epDirections` in
 * omai-engine/probprog/ep, by its id): the coverage page links them under each direction. The engine names the
 * directions; which pages show them is the app's to say.
 */
export const DIRECTION_PAGES: Readonly<Record<string, readonly string[]>> = {
  kalman: ['ep-program-tracker', 'ep-program-kalman'],
  switching: ['ep-program-changepoint', 'ep-program-changepoint-extended'],
  volatility: ['ep-log-scale'],
  'count-models': ['ep-poisson-log', 'ep-program-zero-inflated', 'ep-hurdle-poisson'],
  ranking: ['ep-skill-difference', 'ep-program-skills', 'ep-skill-draws'],
  'mixed-membership': ['ep-gate-weight-dirichlet', 'ep-topic-model'],
  'mixture-regression': ['ep-gate', 'ep-gate-random', 'ep-mixture-regression'],
  multiclass: ['ep-softmax-regression', 'ep-softmax-regression-learned'],
  bnn: ['ep-tanh'],
  'sparse-recovery': ['ep-spike-and-slab', 'ep-program-sparse'],
  spatial: ['ep-program-cox', 'ep-gp-probit'],
  nonparametric: ['ep-stick-breaking'],
  'measurement-error': ['ep-ordered-pair'],
  calibration: ['ep-coverage'],
}
