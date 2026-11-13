/** The learning path is an editorial plan. Only entries with a route are presented as runnable. */
export interface Lesson {
  readonly id: string
  readonly number: number
  readonly title: string
  readonly objective: string
  readonly prerequisites: readonly number[]
  readonly inferenceMethod: 'EP' | 'route to verify'
  readonly validationReference: 'recorded EP and exact grid' | 'EP and exact conjugate' | 'EP and independent quadrature' | 'EP and analytic truncation' | 'EP only' | 'existing model story' | 'pending'
  readonly playbackModes: readonly ('operation' | 'factor' | 'evidence' | 'worker result')[]
  readonly status: 'chapter lab' | 'existing model' | 'planned'
  readonly sourceModel?: string
  readonly route?: string
  readonly legacyRoute?: string
}

const lessonId = (title: string): string => title.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')

const chapters = [
  ['The individual operations', 'A probability distribution as a message', 'Multiplying information', 'Removing information: the cavity', 'Applying a factor: the tilted distribution', 'Moment matching', 'Constructing the outgoing message', 'One complete EP update', 'Exact Beta–Bernoulli updating', 'Exact Gamma–Poisson updating', 'Dirichlet–categorical updating'],
  ['Factors and inference control', 'Affine Gaussian factors', 'A nonlinear likelihood', 'Inequalities and truncation', 'Ordinal observations', 'Discrete gates and switches', 'Joint multivariate messages', 'Conjugate-pair fusion', 'Fractional and power EP', 'Damping, schedules and convergence', 'Multiple EP fixed points'],
  ['Learning unknown quantities', 'Is this coin fair?', 'Learning as evidence arrives', 'Which alternative is better?', 'Learning the probabilities of a die', 'Measuring an unknown quantity', 'What if measurement noise is unknown?', 'Combining several imperfect sensors', 'How frequently does something happen?', 'Why are there so many zeros?', 'How long until failure?'],
  ['Relationships and prediction', 'Bayesian linear regression', 'Multiple regression', 'Correlated predictors', 'Changing observation noise', 'Regression with corrupted data', 'Logistic regression', 'Probit regression', 'Multiclass classification', 'Ordinal regression', 'Regression with detection limits'],
  ['Hierarchies and correlation', 'Complete pooling versus no pooling', 'Eight schools', 'Groups with different slopes', 'How people rate things', 'Who is better?', 'A/B testing across populations', 'Uncertain population hyperparameters', 'Correlated outcomes', 'Learning covariance matrices', 'Joint multivariate regression'],
  ['Hidden explanations and mixtures', 'Is the machine faulty?', 'Which observations are outliers?', 'Discovering two populations', 'Clustering in multiple dimensions', 'Old Faithful', 'Label switching and multiple modes', 'Mixtures of regressions', 'Breaking a stick', 'How many components are needed?', 'Learning component means and precision together'],
  ['Functions and latent geometry', 'Polynomial regression', 'Bayesian spline regression', 'A single nonlinear neuron', 'Functions from a Gaussian process', 'Gaussian process regression', 'Learning kernel hyperparameters', 'Gaussian process classification', 'Random Fourier features', 'Finding hidden coordinates', 'Learning a multidimensional latent manifold'],
  ['Time and hidden state', 'A hidden random walk', 'When did the rate change?', 'Finding multiple regime changes', 'Hidden Markov model', 'Filtering versus smoothing', 'Local-linear-trend model', 'Tracking position and velocity', 'Forecasting future motion', 'Tracking through missing readings', 'Switching motion regimes'],
  ['Structure and inference methods', 'Growing a Bayesian tree', 'All possible trees', 'Bayesian tree model averaging', 'Which features matter?', 'Inference in a single nonlinear neuron', 'A Bayesian neural network', 'A recommendation model', 'Probabilistic matrix factorisation', 'Mixture-of-experts prediction', 'Same model, different inference algorithms'],
  ['Composite probabilistic systems', 'Robust multi-sensor fusion', 'Reliability across a fleet', 'Dynamic skill ranking', 'A changing recommendation system', 'Clusters moving through time', 'Change points in a dynamic system', 'Tracking with uncertain motion modes', 'Learning the dynamics of an unknown system', 'Predictive maintenance across many machines', 'Decisions from uncertain forecasts'],
] as const

const existing: Readonly<Record<number, string>> = {
  21: 'is-this-coin-fair', 23: 'which-button-wins', 25: 'combining-two-measurements', 27: 'combining-two-measurements', 29: 'too-many-zeros', 30: 'how-long-until-it-fails',
  31: 'bayesian-linear-regression', 36: 'logistic-regression', 42: 'eight-schools', 44: 'how-people-rate-things', 45: 'who-is-better',
  53: 'gaussian-mixtures', 55: 'two-humps', 58: 'stick-breaking', 64: 'functions-from-a-process', 67: 'where-is-the-boundary', 69: 'finding-hidden-coordinates',
  72: 'when-did-the-rate-change', 77: 'where-is-it-going', 81: 'trees-one-split-at-a-time', 86: 'bayesian-neural-network',
}

const firstObjectives = [
  'Read a Gaussian site in natural and moment parameters.',
  'Multiply Gaussian sites by adding natural parameters.',
  'Recover the cavity by removing one site.',
  'Apply a non-Gaussian factor to the cavity.',
  'Project a tilted density by matching mean and variance.',
  'Construct the replacement site from the projection and cavity.',
  'Follow every factor update in a recorded EP sweep.',
  'Update an unknown probability from Bernoulli observations.',
  'Update an unknown event rate from Poisson counts.',
  'Update a joint categorical probability vector.',
] as const

export const CURRICULUM: readonly { readonly title: string; readonly lessons: readonly Lesson[] }[] = chapters.map((chapter, index) => {
  const lessons = chapter.slice(1).map((title, offset) => {
    const number = index * 10 + offset + 1
    const legacyRoute = number <= 7 ? `/lab/ep/${number}` : number <= 10 ? `/lab/conjugate/${number}` : number <= 14 ? `/lab/factor/${number}` : number === 15 ? '/lab/gate/15' : number === 16 ? '/lab/joint/16' : number === 17 ? '/lab/pair/17' : number <= 20 ? `/lab/control/${number}` : number <= 23 ? `/lab/evidence/${number}` : number === 24 ? '/lab/die/24' : number <= 28 ? `/lab/measurement/${number}` : number <= 30 ? `/lab/advanced/${number}` : number <= 35 ? `/lab/regression/${number}` : number <= 40 ? `/lab/classification/${number}` : number === 41 ? '/lab/pooling/41' : number === 42 ? '/lab/schools/42' : number === 43 ? '/lab/hierarchy/43' : number === 44 ? '/lab/hierarchy/44' : number === 45 ? '/lab/hierarchy/45' : number === 46 ? '/lab/hierarchy/46' : number === 47 ? '/lab/hierarchy/47' : number === 48 ? '/lab/hierarchy/48' : number === 49 ? '/lab/hierarchy/49' : number === 50 ? '/lab/hierarchy/50' : number === 51 ? '/lab/latent/51' : number === 52 ? '/lab/latent/52' : number === 53 ? '/lab/latent/53' : number === 54 ? '/lab/latent/54' : number === 55 ? '/lab/latent/55' : number === 56 ? '/lab/latent/56' : number === 57 ? '/lab/latent/57' : number === 58 ? '/lab/latent/58' : number === 59 ? '/lab/latent/59' : number === 60 ? '/lab/latent/60' : number === 61 ? '/lab/functions/61' : number === 62 ? '/lab/functions/62' : number === 63 ? '/lab/functions/63' : number === 64 ? '/lab/functions/64' : number === 65 ? '/lab/functions/65' : number === 66 ? '/lab/functions/66' : number === 67 ? '/lab/functions/67' : number === 68 ? '/lab/functions/68' : number === 69 ? '/lab/functions/69' : number === 71 ? '/lab/time/71' : undefined
    const id = lessonId(title)
    const route = legacyRoute === undefined ? undefined : `/lesson/${id}`
    const sourceModel = existing[number]
    const status = route !== undefined ? 'chapter lab' : sourceModel === undefined ? 'planned' : 'existing model'
    return {
      id, number, title, objective: firstObjectives[number - 1] ?? (number === 11 ? 'Propagate Gaussian uncertainty through an affine observation factor.' : number === 12 ? 'Compare a sigmoid likelihood and its posterior with the EP Gaussian.' : number === 13 ? 'Update a Gaussian from a hard inequality and inspect truncation error.' : number === 14 ? 'Learn from an ordered category bounded by two noisy cut points.' : number === 15 ? 'Infer a hidden source through a discrete observation gate.' : number === 16 ? 'Retain posterior covariance in a vector-valued Gaussian message.' : number === 17 ? 'Fuse the mean and precision of a Gaussian observation model.' : number === 18 ? 'Change the alpha divergence while holding an ambiguous posterior fixed.' : number === 19 ? 'Compare recorded belief-change traces under schedules and damping.' : number === 20 ? 'Inspect how initial site messages affect converged EP beliefs.' : number === 21 ? 'Quantify whether a coin bias lies inside a fair-enough band.' : number === 22 ? 'Follow a posterior through an early streak and later reversal.' : number === 23 ? 'Infer two rates and integrate the chance that one exceeds the other.' : number === 24 ? 'See how categorical evidence changes a joint probability vector and predictions.' : title),
      prerequisites: number === 1 ? [] : [number - 1],
      inferenceMethod: route === undefined ? 'route to verify' : 'EP',
      validationReference: number <= 7 ? 'recorded EP and exact grid' : number <= 10 ? 'EP and exact conjugate' : number === 13 ? 'EP and analytic truncation' : number === 15 || number === 16 || number === 17 || number >= 21 && number <= 28 || number >= 31 && number <= 34 ? 'EP and exact conjugate' : number <= 20 || number === 29 || number === 30 || number === 35 ? 'EP and independent quadrature' : number <= 69 || number === 71 ? 'EP only' : sourceModel === undefined ? 'pending' : 'existing model story',
      playbackModes: number <= 7 ? ['operation', 'factor'] : number <= 10 ? ['evidence'] : number <= 20 ? ['worker result'] : number <= 28 || number >= 31 && number <= 68 ? ['evidence'] : number === 69 ? ['sweep'] : number === 71 ? ['evidence'] : number <= 30 ? ['worker result'] : sourceModel === undefined ? [] : ['worker result'],
      status,
      ...(sourceModel === undefined ? {} : { sourceModel }),
      ...(route === undefined ? {} : { route }),
      ...(legacyRoute === undefined ? {} : { legacyRoute }),
    } as Lesson
  })
  const fullBayes: Lesson = {
    id: 'fully-bayesian-linear-regression', number: 31.5, title: 'Fully Bayesian linear regression',
    objective: 'Infer a line, observation variance, coefficient variance, and hyperprior scales through EP.', prerequisites: [31],
    inferenceMethod: 'EP', validationReference: 'EP only', playbackModes: ['evidence'], status: 'chapter lab',
    route: '/lesson/fully-bayesian-linear-regression', legacyRoute: '/lab/regression/31-unknown',
  }
  const learnedCorruption: Lesson = {
    id: 'learning-the-corruption-rate', number: 35.5, title: 'Learning the corruption rate',
    objective: 'Infer a shared beta-distributed corruption probability alongside regression coefficients.', prerequisites: [35],
    inferenceMethod: 'EP', validationReference: 'EP only', playbackModes: ['evidence'], status: 'chapter lab',
    route: '/lesson/learning-the-corruption-rate', legacyRoute: '/lab/regression/35-learned',
  }
  return { title: chapter[0], lessons: index === 3 ? [lessons[0]!, fullBayes, ...lessons.slice(1, 5), learnedCorruption, ...lessons.slice(5)] : lessons }
})

const routed = CURRICULUM.flatMap(chapter => chapter.lessons).filter((lesson): lesson is Lesson & { route: string; legacyRoute: string } => lesson.route !== undefined && lesson.legacyRoute !== undefined)
export function canonicalLessonPath(path: string): string { return routed.find(lesson => lesson.legacyRoute === path)?.route ?? path }
export function legacyLessonPath(path: string): string { return routed.find(lesson => lesson.route === path)?.legacyRoute ?? path }

/** Direct navigation through the runnable lessons, without repeating a shared route. */
export function adjacentRunnable(route: string): { prev?: Lesson; next?: Lesson } {
  const seen = new Set<string>()
  const runnable = CURRICULUM.flatMap(chapter => chapter.lessons).filter(lesson => {
    if (lesson.route === undefined || seen.has(lesson.route)) return false
    seen.add(lesson.route)
    return true
  })
  const at = runnable.findIndex(lesson => lesson.route === route)
  return at < 0 ? {} : { ...(at > 0 ? { prev: runnable[at - 1] } : {}), ...(at < runnable.length - 1 ? { next: runnable[at + 1] } : {}) }
}
