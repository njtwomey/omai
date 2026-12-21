import type { PageRef } from '../shell/PrevNext.tsx'
import type { TocNode } from '../shell/toc.ts'
import { EXAMPLES, type ExampleEntry } from './live.tsx'

/**
 * The families of examples: one per engine domain an example's model lives in (`examples/<family>/`), in the order of
 * the Guide's tour. A family not listed here still shows, after these, titled by its folder.
 */
const KNOWN: readonly { readonly id: string; readonly title: string; readonly blurb: string }[] = [
  { id: 'trace', title: 'Runs and sessions', blurb: 'A run kept as a tape: paused, rewound, probed at any step.' },
  { id: 'estimator', title: 'Your own model', blurb: 'An estimator written from scratch on the library’s protocol.' },
  { id: 'learn', title: 'Validation', blurb: 'Cross-validation and model selection, fold by fold.' },
  { id: 'metrics', title: 'Metrics', blurb: 'Curves and tables that judge a classifier.' },
  { id: 'autodiff', title: 'Automatic differentiation', blurb: 'Gradients, Hessians and what they buy an optimiser.' },
  { id: 'optim', title: 'Optimisation', blurb: 'Solvers and optimisers on the same problem, side by side.' },
  { id: 'linear', title: 'Linear models', blurb: 'Least squares and generalised linear models.' },
  { id: 'trees', title: 'Decision trees', blurb: 'Trees grown one node per step, and the regions they cut.' },
  { id: 'ensembles', title: 'Ensembles', blurb: 'Forests, boosting and Bayesian trees.' },
  {
    id: 'svm',
    title: 'Support vector machines',
    blurb: 'Classification, regression and anomaly detection with kernels and margins.',
  },
  { id: 'mixture', title: 'Mixtures and clustering', blurb: 'Gaussian mixtures fitted by EM, step by step.' },
  { id: 'cluster', title: 'Clustering', blurb: 'Groups found without labels.' },
  { id: 'decomposition', title: 'Decomposition', blurb: 'Principal components and other linear factorisations.' },
  { id: 'manifold', title: 'Manifolds and embeddings', blurb: 'High-dimensional data placed on a plane.' },
  { id: 'gp', title: 'Gaussian processes', blurb: 'Functions with uncertainty, and kernels learned by gradient.' },
  { id: 'gam', title: 'Additive models', blurb: 'Sums of smooth functions, one per feature.' },
  { id: 'networks', title: 'Neural networks', blurb: 'Networks trained and watched, with and without labels.' },
  { id: 'anomaly', title: 'Anomaly detection', blurb: 'Rows that do not belong.' },
  { id: 'timeseries', title: 'Time series', blurb: 'Forecasts, backtests and change points.' },
  { id: 'survival', title: 'Survival', blurb: 'Time to an event, with censoring and late entry.' },
  { id: 'vision', title: 'Vision', blurb: 'Images as tensors: edges found stage by stage.' },
  { id: 'graph', title: 'Graphs', blurb: 'Communities found in a graph, sweep by sweep.' },
  { id: 'recommenders', title: 'Recommenders', blurb: 'What to suggest from what people used.' },
  { id: 'dists', title: 'Distributions', blurb: 'Densities, and maps between them that keep them exact.' },
  { id: 'sampling', title: 'Sampling', blurb: 'Markov chain Monte Carlo on hard densities.' },
  { id: 'probprog', title: 'Probabilistic programs', blurb: 'Models written as programs, and their posteriors.' },
  { id: 'pgm', title: 'Bayesian networks', blurb: 'Inference in a network of tables, exact and by sampling.' },
  { id: 'information', title: 'Information', blurb: 'Entropy, and the codes that approach it.' },
  { id: 'search', title: 'Search', blurb: 'Mazes, A* and motion planning.' },
  { id: 'rl', title: 'Reinforcement learning', blurb: 'Agents that learn from reward.' },
  { id: 'agents', title: 'Bandits and agents', blurb: 'Which arm to pull, and how regret grows.' },
  { id: 'games', title: 'Games', blurb: 'Several players learning, and how far they are from equilibrium.' },
  { id: 'dynamics', title: 'Dynamics', blurb: 'Differential equations, chaos and filtering.' },
  { id: 'logic', title: 'Logic', blurb: 'Satisfiability and logic programs, with their search traced.' },
  {
    id: 'causal',
    title: 'Causal inference',
    blurb: 'Effects of a treatment from data where it was not assigned at random.',
  },
  { id: 'fairness', title: 'Fairness', blurb: 'How a model treats groups, and how to make it treat them alike.' },
  { id: 'signal', title: 'Signals', blurb: 'Frequencies, filters and transforms.' },
  { id: 'fields', title: 'Neural fields', blurb: 'Signals stored in the weights of a network.' },
]

/** A family of examples. */
export interface Family {
  readonly id: string
  readonly title: string
  readonly blurb: string
  readonly path: string
  readonly examples: readonly ExampleEntry[]
}

const familyOf = (e: ExampleEntry): string => e.name.split('/')[0] ?? e.name

const ids = [...new Set(EXAMPLES.map(familyOf))]

/** Every family that has examples, in the tour's order, then any others by name. */
export const FAMILIES: readonly Family[] = [
  ...KNOWN.filter((k) => ids.includes(k.id)),
  ...ids
    .filter((id) => !KNOWN.some((k) => k.id === id))
    .sort()
    .map((id) => ({ id, title: id, blurb: '' })),
].map((f) => ({
  ...f,
  path: `/examples/${f.id}`,
  examples: EXAMPLES.filter((e) => familyOf(e) === f.id).sort((a, b) => a.name.localeCompare(b.name)),
}))

/** The page of an example. */
export const examplePath = (e: ExampleEntry): string => `/examples/${e.name}`

/** The Examples section's front page, first in reading order. */
export const EXAMPLES_HOME: PageRef = { title: 'Examples', path: '/examples' }

/** The contents as the folders: a family folder with its examples. */
export const EXAMPLES_TOC: readonly TocNode[] = FAMILIES.map((f) => ({
  id: f.id,
  title: f.title,
  path: f.path,
  children: f.examples.map((e) => ({ id: e.name, title: e.title, path: examplePath(e) })),
}))

/** The examples by task (`classification`, `regression`, ...), for a view across families. */
export const TASKS: readonly { readonly task: string; readonly examples: readonly ExampleEntry[] }[] = [
  ...new Set(EXAMPLES.flatMap((e) => (e.task === undefined || e.task === null ? [] : [e.task]))),
]
  .sort()
  .map((task) => ({ task, examples: EXAMPLES.filter((e) => e.task === task) }))
