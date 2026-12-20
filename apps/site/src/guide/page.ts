/**
 * What a Guide page declares about itself, and the parts the pages sit in. A page is a file under
 * `pages/<N-part>/<NN-slug>.tsx` that exports `recipe` (this metadata, read without loading the page's code) and either
 * `figure(mode)` (a chart option) or a default component, with the code that runs inside `// region` blocks so the page
 * shows it.
 */

/** A Guide page's metadata: its text, and where to go from it. */
export interface GuidePage {
  readonly title: string
  /** One or two sentences under the title. */
  readonly lede: string
  /** The paragraphs before the figure; text in backticks is set as code. */
  readonly body: readonly string[]
  /** What to read in the figure, after it. */
  readonly reading?: readonly string[]
  /** Engine folders the page uses, as docs paths under `lib/` (`tensor`, `learn/model-selection`). */
  readonly api: readonly string[]
  /** Examples that go further, by name (`svm/classification`). */
  readonly examples: readonly string[]
  /** What to change or try next. */
  readonly next: readonly string[]
}

/** A part of the Guide: one folder of pages. */
export interface Part {
  readonly id: string
  readonly title: string
  readonly blurb: string
}

/** The parts, by folder name without its number. Parts 1 to 3 are a ladder; parts 4 to 8 a tour of the domains. */
export const PARTS: readonly Part[] = [
  { id: 'start', title: 'Start', blurb: 'Tensors, random keys and datasets that carry their truth.' },
  { id: 'fit-and-watch', title: 'Fit and watch', blurb: 'Fit a model, watch it train, step through it, check it.' },
  { id: 'under-the-hood', title: 'Under the hood', blurb: 'Gradients, solvers, and a model of your own.' },
  { id: 'learning-from-data', title: 'Learning from data', blurb: 'The model families, one page each.' },
  {
    id: 'probability',
    title: 'Probability and inference',
    blurb: 'Distributions, samplers and probabilistic programs.',
  },
  { id: 'decisions', title: 'Decisions and agents', blurb: 'Search, environments, reinforcement learning and games.' },
  { id: 'reasoning', title: 'Reasoning and trust', blurb: 'Logic, symbolic maths, causes, fairness and explanations.' },
  { id: 'signals', title: 'Signals and fields', blurb: 'Signal processing and fields over space.' },
]
