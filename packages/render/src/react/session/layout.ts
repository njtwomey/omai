/**
 * The vocabulary of session layouts: the kinds of panel a page declares over a session's tape. What the tape logs and
 * what a page shows are separate; the layout alone decides what is drawn, and every panel reads one shared step cursor.
 * Over a comparison of several variants the same layout serves: panels of the tape (`curves`, `sweep`) overlay the
 * variants, one colour each, and the rest are drawn once per variant, side by side.
 *
 * @index structure Every panel kind a layout can declare: `{ kind: 'curves', paths: ['loss'] }`
 */

import type { Json } from 'omai-engine/base'
import type { MatrixMark } from '../../views/matrix-marks.ts'
import type { Viewport } from '../../views/zoom.ts'

/**
 * Where a channel of the rows panel is read at the viewed step: a derived path (probed with `args`) or a tensor path of
 * the tape (the latest full value at or before the step).
 */
export interface RowSource {
  readonly path: string
  readonly args?: Json
}

/** A line the estimates are judged against: a constant (`value`) or a path of the tape (`path`), drawn dashed. */
export interface TruthLine {
  readonly value?: number
  readonly path?: string
  readonly label?: string
}

/** A band around a scalar path, between two other paths (a metric with its lower and upper bounds). */
export interface BandSpec {
  readonly path: string
  readonly lower: string
  readonly upper: string
  readonly name?: string
}

/** A reference slope for a log-log chart, drawn through the first curve's first point (`through` overrides). */
export interface ReferenceSlope {
  readonly slope: number
  readonly label?: string
  readonly through?: readonly [number, number]
}

/** Events of the tape as vertical marks: the steps at which a scalar path was logged with a non-zero value. */
export interface EventMarks {
  readonly path: string
  readonly label?: string
}

/**
 * What a small-multiples panel repeats its panel over: the variants of a comparison (`variants`: one cell each, curves
 * included), the paths of a curves panel (`paths`: one chart per path), or the values of one probe argument (`args`:
 * the layers of a network, the classes of a problem; the panel's probe is asked with `{ ...args, [key]: value }`).
 */
export type Facet =
  | { readonly by: 'variants' }
  | { readonly by: 'paths' }
  | { readonly by: 'args'; readonly key: string; readonly values: readonly Json[]; readonly labels?: readonly string[] }

/**
 * One panel of a layout. Panels of the tape (`curves`, `series`, `sweep`) scrub the cursor on click; panels of a step
 * (`rows`, `probe`, `tensor`, `trajectory`, `field`, `strip`, `table`, `images`, `graph`, `points`, `scene`) follow it.
 *
 * The vocabulary is closed (R3 of the render programme): the generic kinds ({@link GenericPanel}: `figure`, `curves`,
 * `series`, `sweep`, `trajectory`, `tensor`, `probe`, `projection`, `multiples`, `inner`, `tape`) compose
 * anything, and the kinds that draw one record kind or read model paths ({@link FrozenPanel}) are frozen: they keep
 * working, take no new options, and no kind of their sort is added. A new figure is a `figure` panel (a builder the page
 * registers by name), and a record is drawn by its view through a `probe` panel.
 */
export type Panel =
  /**
   * A figure the page builds (the generic panel): `name` picks a builder from `SessionPanels`' `figures` prop, a
   * function from what the viewed step shows (the step, the tape, the state, probes, the panel's figure) to a figure
   * spec or a scene, or a `FigureClock` of its own. It plays on the page's clock and link store (hover, brush, zoom and
   * seek shared with every figure there) and exports headless like any panel. `args` reach the builder (a small-multiples
   * facet over `args` sets them per cell); `reads` lists the derived paths it probes, so a tape file stores them;
   * `hold` fixes the figure's fitted scales over the run so far, so the axes stay still while it plays.
   */
  | {
      readonly kind: 'figure'
      readonly name: string
      readonly args?: Json
      readonly reads?: readonly { readonly path: string; readonly args?: Json }[]
      readonly hold?: boolean
      /** The x scale whose values are steps of the run: a click on a panel on it moves the step cursor there. */
      readonly seek?: string
      readonly title?: string
    }
  /** Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel. The training rows with the probe overlay at the viewed step (sessions on a dataset only). */
  | {
      readonly kind: 'rows'
      /**
       * `assignments` and centres (`model/assignments`, `model/centres`); `components` those with each component's 1σ
       * and 2σ ellipses (`model/params` with covariances); `fit` the 1-D fit (`model/predictions`); `band` the 1-D fit
       * with its predictive band (`model/predictive`: mean, lower, upper per row); `surface` the decision surface
       * (`model/decision-surface`); `experts` a 1-D mixture of experts: rows coloured by their most responsible expert
       * (`model/assignments`), one thin line per expert in its colour (`model/experts`: `{ lines }`, expert by row) and
       * the mixture's own line, bolder (`model/predictions`).
       */
      readonly overlay?: 'assignments' | 'components' | 'fit' | 'band' | 'surface' | 'experts'
      /**
       * A number per row as colour along a ramp, with a colour bar (`diverging`: a ramp centred on zero, for weights,
       * attributions and residuals; `range` fixes the ends; `label` titles the bar). The class shows as marker shape.
       */
      readonly values?: RowSource & {
        readonly label?: string
        readonly diverging?: boolean
        readonly range?: readonly [number, number]
      }
      /** A number per row as marker size (`range` in pixels, default 4 to 16). */
      readonly size?: RowSource & { readonly range?: readonly [number, number] }
      /**
       * A category per row (`null` for none) or `{ sets: { name: [rows] } }`, each category a hollow marker shape named
       * in the legend (`names` renames): labelled against unlabelled, flagged, chosen at step k, a witness.
       */
      readonly marks?: RowSource & { readonly names?: Readonly<Record<string, string>> }
      /** Regions of the plane: boxes (`{ lower, upper }`, open sides `null`) or ellipses (`{ centre, radii, angle }`). */
      readonly regions?: RowSource
      /**
       * One chosen row (`{ row, neighbours?, path?, radius?, point? }`) ringed, with thin lines to its neighbours, a
       * bold path through rows, a circle of a radius around it and a related point joined by a dashed line.
       */
      readonly focus?: RowSource
      readonly title?: string
    }
  /** A derived path at the viewed step: an exposition record is drawn by its view, anything else as JSON. */
  | { readonly kind: 'probe'; readonly path: string; readonly args?: Json; readonly title?: string }
  /** Scalar paths of the tape as curves on one chart, against the step. */
  | {
      readonly kind: 'curves'
      readonly paths: readonly string[]
      /**
       * The variants of a comparison are repeats of one thing: each one a faint curve, the mean across them in bold
       * (one colour per path instead of per variant).
       */
      readonly runs?: boolean
      /** Bands (and, nested, fans) between a lower and an upper path, in the colour of the path's curve. */
      readonly bands?: readonly BandSpec[]
      /** A dashed line to compare against: a constant or a path. */
      readonly truth?: TruthLine
      /** Logarithmic axes (non-positive points are left out). */
      readonly log?: 'x' | 'y' | 'xy'
      /** Reference slopes on log-log axes. */
      readonly slopes?: readonly ReferenceSlope[]
      /** Vertical marks where scalar paths fired: planted changes, alarms, restarts. */
      readonly events?: readonly EventMarks[]
      /** Fix the vertical axis to `[low, high]` (small multiples share one across their cells). */
      readonly yLimits?: readonly [number, number]
      readonly title?: string
    }
  /**
   * Each element of a tensor path as a curve, against the step or against a scalar path (`x`, the time an equation has
   * reached, say): the paths of a process, the weights of a mixture, the components of a state. Up to `max` elements
   * (default 32), named by `names` or their index.
   */
  | {
      readonly kind: 'series'
      readonly path: string
      readonly x?: string
      readonly names?: readonly string[]
      readonly max?: number
      readonly title?: string
    }
  /**
   * Two elements (`dims`, default the first two) of tensor paths as paths in the plane up to the viewed step, each
   * ending in its current point: a chain's draws, an equation's phase portrait, a filter's estimate against the truth.
   * `over` draws a probed surface (a `decisionSurface` record with `values`: a target density, an objective) as
   * contours beneath; `ellipse` names a covariance tensor path drawn as the 1σ ellipse at the first path's current
   * point; `trail` keeps only the last so many points; `points` draws the paths as points instead of lines.
   */
  | {
      readonly kind: 'trajectory'
      readonly paths: readonly string[]
      readonly dims?: readonly [number, number]
      readonly over?: { readonly path: string; readonly args?: Json }
      readonly ellipse?: string
      readonly trail?: number
      readonly points?: boolean
      readonly title?: string
    }
  /**
   * A sweep: a metric logged once per trial of a study (`path`) against the knob each trial set (`over`, a scalar path
   * logged at the same step; default the step itself), each point a trial, those after the viewed step faint and the
   * viewed one ringed; a click scrubs to the nearest trial's step.
   */
  | {
      readonly kind: 'sweep'
      readonly path: string
      readonly over?: string
      /** Logarithmic axes (non-positive trials are left out). */
      readonly log?: 'x' | 'y' | 'xy'
      /** A dashed horizontal line to compare against (`value`); with `intervals`, the truth: a value or a path. */
      readonly truth?: TruthLine
      /** Reference slopes on log-log axes. */
      readonly slopes?: readonly ReferenceSlope[]
      /**
       * An interval strip instead: `path` is each trial's estimate and the bounds are two paths logged at the same
       * steps; every trial a horizontal bar, the misses of `truth` (a constant or a path) in red.
       */
      readonly intervals?: { readonly lower: string; readonly upper: string }
      readonly title?: string
    }
  /**
   * A tensor path at the viewed step as a heatmap (a matrix being factorised, a transition matrix, an image). Given
   * `rowLabels`, `colLabels` or marks it is drawn as labelled cells with the values written in: `marks` are fixed
   * (a boundary between users and items), `marksPath` is a probe at the viewed step returning marks (the cell just
   * updated, the observed entries): a cell or a row or a column outlined, a dashed boundary between two rows or two
   * columns.
   */
  | {
      readonly kind: 'tensor'
      readonly path: string
      readonly rowLabels?: readonly string[]
      readonly colLabels?: readonly string[]
      readonly marks?: readonly MatrixMark[]
      readonly marksPath?: string
      readonly marksArgs?: Json
      readonly title?: string
    }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A vector field probed at the viewed step (a `vectorField` record: a flow, a score field, a phase portrait with
   * nullclines and classified fixed points) drawn as arrows or streamlines, and, with `trajectory`, tensor paths of the
   * tape over it up to the viewed step, each ending in its current point.
   */
  | {
      readonly kind: 'field'
      readonly path: string
      readonly args?: Json
      readonly style?: 'arrows' | 'streamlines' | 'both'
      readonly trajectory?: {
        readonly paths: readonly string[]
        readonly dims?: readonly [number, number]
        readonly trail?: number
        readonly points?: boolean
      }
      readonly title?: string
    }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A position-aligned strip probed at the viewed step (a `strip` record): tokens on x, a row of cells per track beneath
   * them (probabilities, an attention row, gates, the states of a trellis), tags, the chosen path and marks.
   */
  | { readonly kind: 'strip'; readonly path: string; readonly args?: Json; readonly title?: string }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A small table probed at the viewed step (a `markedTable` record): cells tinted by status, the decision outlined.
   */
  | { readonly kind: 'table'; readonly path: string; readonly args?: Json; readonly title?: string }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * Many small images probed at the viewed step (an `imageSteps` record; the latest step at or before the viewed one):
   * a row per group with its name, and a caption under each image when the step has them.
   */
  | {
      readonly kind: 'images'
      readonly path: string
      readonly args?: Json
      /** The most images drawn per group (default 12). */
      readonly columns?: number
      readonly title?: string
    }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A graph probed at the viewed step (a `structureSteps` record): the same nodes and edges, each node's colour, size,
   * label and position and each edge's width, label and dash read from the latest recorded step at or before the viewed
   * one.
   */
  | {
      readonly kind: 'graph'
      readonly path: string
      readonly args?: Json
      readonly layout?: 'force' | 'circular'
      readonly title?: string
    }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A point set probed at the viewed step (a `pointsSteps` record): the points of every step up to it, or the set at it,
   * on axes that hold still over the whole run; in three dimensions a cloud to orbit.
   */
  | {
      readonly kind: 'points'
      readonly path: string
      readonly args?: Json
      /**
       * What colours the points: `groups` (a class each), `values` (the record's per-point `values` along a ramp, with
       * a colour bar) or `none` (default: groups when the record has them, else values).
       */
      readonly colour?: 'groups' | 'values' | 'none'
      /** Fade a trail: points this many recorded steps old (or older) are drawn at a tenth of the opacity. */
      readonly fade?: number
      /** The viewpoint a three-dimensional cloud starts from (buttons choose others): `iso` (default), `front`, `side`, `top`. */
      readonly camera?: 'iso' | 'front' | 'side' | 'top'
      readonly title?: string
    }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A scene probed at the viewed step (a `sceneSteps` record): the latest recorded scene at or before it, with its
   * caption (agents on a plane, a plant and its horizon, a drawing being built).
   */
  | { readonly kind: 'scene'; readonly path: string; readonly args?: Json; readonly title?: string }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A zoomable picture of a grid: the panel probes `path` with `args` extended by `view` (`{ x: [low, high], y: [low,
   * high] }`, the viewport being drawn) and `size` (`[columns, rows]` of the raster wanted), and draws the
   * `decisionSurface` with `values` it returns (a fractal's escape times, a field). The wheel, dragging and pinching
   * pan and zoom; the picture is asked for again once the gesture has stopped. A minimap of the `domain` shows the
   * viewport, and the value under the cursor is read out.
   */
  | {
      readonly kind: 'zoom'
      readonly path: string
      readonly args?: Json
      /** The viewport the panel starts on and returns to on reset. */
      readonly view: Viewport
      /** The whole picture, which the viewport never leaves (default `view`). */
      readonly domain?: Viewport
      /** The raster asked of the probe, as `[columns, rows]` (default 220 by 160). */
      readonly resolution?: readonly [number, number]
      /** The values mapped to the ends of the colour ramp (default the minimap's own range). */
      readonly range?: readonly [number, number]
      readonly title?: string
    }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A slice through a loss landscape probed at the viewed step (a `landscapeSlice` record): the loss along one
   * direction through the iterate as a curve with the optimiser's iterates and the Armijo and Wolfe lines on it, or
   * over a plane as contours (or a surface to orbit) with the path of the iterates drawn over them.
   */
  | {
      readonly kind: 'landscape'
      readonly path: string
      readonly args?: Json
      readonly surface?: boolean
      readonly title?: string
    }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * The region of absolute stability of an ODE method probed at the viewed step (a `stabilityRegion` record): the
   * region of the complex plane where `|R(z)| <= 1` filled, with its boundary, and the eigenvalues times the step size
   * marked inside or outside it.
   */
  | { readonly kind: 'stability'; readonly path: string; readonly args?: Json; readonly title?: string }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A fitted equation probed at the viewed step (an `equationFit` record): the expression typeset beside the true one
   * with each coefficient coloured by its error and listed with its status in words, the fit against the truth, and
   * the residual in a strip beneath.
   */
  | { readonly kind: 'equation'; readonly path: string; readonly args?: Json; readonly title?: string }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * An audio clip probed at the viewed step (an `audio` record): the waveform above its spectrogram, with a playhead
   * at the time the step stands at (the record's `frames`). Clicking the picture moves the step cursor; the button
   * plays the clip through WebAudio from the playhead and the cursor follows the sound.
   */
  | { readonly kind: 'audio'; readonly path: string; readonly args?: Json; readonly title?: string }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * A transcript probed at the viewed step (a `transcript` record): the tokens so far in turns by role, tinted by the
   * weights of a track (an attention head; buttons choose among several), the token the step emitted outlined and
   * marked, and the heaviest tokens named beneath.
   */
  | { readonly kind: 'transcript'; readonly path: string; readonly args?: Json; readonly title?: string }
  /**
   * Frozen (R3): no new options or kinds of this sort; a new figure is a `figure` panel.
   * Samples of a generative model probed at the viewed step (a `sampleGrid` record: small images or text from fixed
   * noise at recorded steps): the grid of the latest recorded step at or before it, with, when `filmstrip` is more than
   * zero, a row per earlier step (log-spaced) beneath, so the samples are seen to sharpen.
   */
  | {
      readonly kind: 'samples'
      readonly path: string
      readonly args?: Json
      /** Rows of earlier steps in the filmstrip (default 4; zero for none). */
      readonly filmstrip?: number
      readonly title?: string
    }
  /**
   * Small multiples: one panel spec repeated over a facet (see {@link Facet}) in a grid of titled cells, all under the
   * one step cursor, with the vertical axes of curves shared across the cells (`shared`, default true) so the cells
   * can be compared by eye.
   */
  | {
      readonly kind: 'multiples'
      /** The panel in every cell (not itself small multiples or an inner session). */
      readonly panel: Exclude<Panel, { readonly kind: 'multiples' | 'inner' }>
      readonly over: Facet
      /** Cells per row (default 3). */
      readonly columns?: number
      /** Share the vertical axis of curves across the cells (default true). */
      readonly shared?: boolean
      readonly title?: string
    }
  /**
   * A session inside a step of the outer one (an optimiser inside a training step, the inner loop of a meta-learner):
   * the page registers it by `name` (`SessionPanels`' `inner` prop: the inner method and how its options come from the
   * outer run), the panel runs it for the viewed outer step and draws `layout` over it, with its own cursor and a
   * slider (`own`, the default) or following the outer cursor (`outer`: one inner run, made at the end of the outer
   * run so far, whose step is the outer step).
   */
  | {
      readonly kind: 'inner'
      readonly name: string
      readonly args?: Json
      readonly follow?: 'own' | 'outer'
      readonly layout: readonly Panel[]
      readonly title?: string
    }
  /** One of the method's projections of the tape so far; hidden while it has nothing to project. */
  | { readonly kind: 'projection'; readonly name: string; readonly title?: string }
  /** The generic view of everything the tape holds, for debugging. */
  | { readonly kind: 'tape' }

/**
 * The panel kinds frozen by R3 of the render programme: each draws one record kind with its view, or reads paths that
 * a few estimators name (`rows`). They keep working and take no new options; nothing of their sort is added. A new
 * figure is a `figure` panel; a record is drawn by its view through a `probe` panel.
 */
export const FROZEN_PANEL_KINDS = [
  'rows',
  'field',
  'strip',
  'table',
  'images',
  'graph',
  'points',
  'scene',
  'zoom',
  'landscape',
  'stability',
  'equation',
  'audio',
  'transcript',
  'samples',
] as const

/** A frozen panel kind (see {@link FROZEN_PANEL_KINDS}). */
export type FrozenPanelKind = (typeof FROZEN_PANEL_KINDS)[number]

/** A panel of a frozen kind: kept working, closed to new options and new kinds of its sort (R3). */
export type FrozenPanel = Extract<Panel, { readonly kind: FrozenPanelKind }>

/**
 * A panel of a generic kind: the generic `figure`, the channels of the tape (`curves`, `series`, `sweep`,
 * `trajectory`, `tensor`), a record through its view (`probe`, `projection`), and the panels that hold panels
 * (`multiples`, `inner`) or the tape (`tape`).
 */
export type GenericPanel = Exclude<Panel, { readonly kind: FrozenPanelKind }>

/**
 * A key moment of a narrative page: a step (`at`: a number, `'start'` or `'end'` for the head of a finished run), or
 * the steps at which an event of the contract fired (`event`; every firing, or only the `nth`, counted from 0, or the
 * `'last'`). The step-through of a page moves the cursor from one moment to the next.
 */
export type Moment =
  | { readonly at: number | 'start' | 'end'; readonly label?: string }
  | { readonly event: string; readonly nth?: number | 'last'; readonly label?: string }

/**
 * One page of a narrative: a text block and a layout of panels over the narrative's session (the one tape every page
 * reads, each subscribing to its own paths), with the moments the page is about.
 */
export interface NarrativePage {
  readonly id: string
  /** The page's name in the switcher. */
  readonly title: string
  /** The text above the panels: paragraphs separated by a blank line, `code` in backticks, **bold**. */
  readonly text: string
  readonly layout: readonly Panel[]
  /** The steps the page is about, for the step-through. */
  readonly moments?: readonly Moment[]
}

/**
 * A narrative: one session told in several pages, ordered. A page switch keeps the step cursor.
 *
 * @index structure A session told in pages: `{ pages: [{ id, title, text, layout }] }`
 */
export interface Narrative {
  readonly title?: string
  readonly pages: readonly NarrativePage[]
}
