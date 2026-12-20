/**
 * A recipe: one file `recipes/<section>/<NN-slug>.tsx` answering one question about omai-render ("How do I take a
 * number on a log scale?"). It exports `recipe` (this metadata) and, as its default export, the live example; the
 * gallery's pages, its contents and the code shown beside the example (the file's own source) are generated from the
 * files. Toy data only: model demonstrations are the encyclopedia's.
 */
export interface Recipe {
  /** The card's and the contents' name, e.g. 'Number field'. */
  readonly title: string
  /** The question the page answers. */
  readonly question: string
  /** One to three sentences under the question; `code` in backticks is set as code. */
  readonly explain: string
  /**
   * What the page draws, for the coverage test (`coverage.test.ts`): the exposition record kinds it shows
   * (`'groupReport'`, `'featureAttributions'`), and the views it uses beyond the kind's standard one by component name
   * (`'WaterfallView'`, `'ForcePlotView'`). Every record kind the engine declares must be named by some recipe, so a new
   * kind (and its view) cannot go undisplayed; list what the page really draws, not what it could.
   */
  readonly shows?: readonly string[]
}

/** A section of the gallery: a folder of recipes. */
export interface Section {
  readonly id: string
  readonly title: string
  readonly blurb: string
}

/**
 * Titles and descriptions of the sections by folder name, in the order the gallery shows them: omai-render's own
 * structure (the render reference). A recipe's folder is its section, whether or not it is listed here (a folder's
 * `_section.ts` exporting `section: { title, blurb }` names it too); unlisted sections follow in folder order.
 */
export const SECTIONS: readonly Section[] = [
  {
    id: 'charts',
    title: 'Charts',
    blurb:
      'Curves, scatter plots, bars, areas, heatmaps and matrices; histograms, densities and box plots; multivariate charts, hierarchies, parts of a whole, calendars and candles; and fields: smooth grids, contours, decision regions and vector fields.',
  },
  {
    id: 'panels',
    title: 'Panels',
    blurb:
      'The session panels that draw a record probed at the viewed step, and the views of every exposition record: specialised panels, explanations, trust and fairness, model selection, steps of an algorithm, evaluation and tuning, and the template of a whole method page.',
  },
  {
    id: 'layouts',
    title: 'Layouts',
    blurb: 'Grids of axes, shared axes, marginals, box and data aspects, small multiples.',
  },
  { id: 'axes', title: 'Axes', blurb: 'Ranges and their policies, log, time and twin axes, ticks.' },
  {
    id: 'interaction',
    title: 'Interaction',
    blurb: 'Dragging and adding points, constraints, probes, brushes and linked figures.',
  },
  {
    id: 'animation',
    title: 'Animation',
    blurb: 'The player: precomputed timelines, live algorithms, sessions and comparisons.',
  },
  {
    id: 'controls',
    title: 'Controls',
    blurb: 'Number fields, cycling selects, toggles, seeds, panels, and controls generated from spaces and datasets.',
  },
  {
    id: 'scenes',
    title: 'Scenes',
    blurb:
      'Scenes and diagrams: graph layouts, graphical models, computation graphs, architectures, automata and search trees; grid worlds, mazes and ray casting; and three-d.',
  },
  {
    id: 'maths',
    title: 'Maths',
    blurb: 'TeX, the shared macros, equations bound to parameters and figures of calculus.',
  },
  {
    id: 'theme',
    title: 'Theme',
    blurb: 'The tab10 slots, sequential and diverging ramps, colour vision, light and dark.',
  },
  {
    id: 'export',
    title: 'Export',
    blurb:
      'What a page runs on and what it gives back: sessions in a Web Worker, the page exported as an image, a recording or a tape file that reproduces it, and one run told in several pages.',
  },
]
