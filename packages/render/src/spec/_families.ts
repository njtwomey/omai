/**
 * One figure per family of marks, scales and guides of the figure spec, on toy data (internal): what the reference
 * pictures (`references.test.ts›) draw with both backends, so a change to how any family is drawn shows as a changed
 * picture. Each is small and fixed: no randomness, no clock.
 */

import { figure } from '../figure/figure.ts'
import type { ColourMode } from '../theme/tokens.ts'
import { cellMark, histogramMark } from './derived.ts'
import {
  areaMark,
  barMark,
  contourMark,
  errorBarMark,
  type FigureSpec,
  fieldMark,
  figureSpec,
  lineMark,
  pointMark,
  rectMark,
  ruleMark,
  spanMark,
  textMark,
  vectorMark,
} from './spec.ts'

const xs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
const wave = (f: (x: number) => number): number[] => xs.map(f)
const grid = (n: number, f: (x: number, y: number) => number): number[][] =>
  xs.slice(0, n).map((r) => xs.slice(0, n).map((c) => f((c / (n - 1)) * 4 - 2, (r / (n - 1)) * 4 - 2)))

/**
 * The figures by family name in a colour mode: the light ones are the references of stage 1, the dark ones those of
 * stage 4 (the default mode).
 */
export function families(mode: ColourMode): Readonly<Record<string, () => FigureSpec>> {
  const page = figure({ width: 560, aspect: 1.6, mode })
  return {
    // Stacked areas, a step line with markers, and a dashed line: the line family.
    areas: () =>
      figureSpec({
        figure: page,
        title: 'areas and steps',
        scales: { y: { kind: 'linear', label: 'value' } },
        panels: [
          {
            id: 'p',
            marks: [
              areaMark({ y: wave((x) => 1 + Math.sin(x / 2)), stack: 's', key: 'first' }),
              areaMark({ y: wave((x) => 1 + Math.cos(x / 3)), stack: 's', key: 'second' }),
              lineMark({ y: wave((x) => 4.5 - x / 4), step: 'end', markers: true, key: 'steps' }),
              lineMark({ y: wave(() => 2), dash: 'dashed', colour: 'muted' }),
            ],
          },
        ],
      }),
    // Grouped bars with error bars and labels over categories; stacked horizontal bars beside them.
    bars: () =>
      figureSpec({
        figure: page,
        scales: { y: { kind: 'linear', label: 'count' }, value: { kind: 'linear' } },
        panels: [
          {
            id: 'grouped',
            title: 'grouped',
            marks: [
              barMark({ at: ['a', 'b', 'c'], value: [3, 5, 2], key: '2023', labels: true }),
              barMark({
                at: ['a', 'b', 'c'],
                value: [4, 3, 6],
                key: '2024',
                errors: { lower: [3.5, 2.6, 5.4], upper: [4.5, 3.4, 6.6] },
              }),
            ],
          },
          {
            id: 'stacked',
            col: 1,
            title: 'stacked',
            x: 'value',
            y: 'groups',
            marks: [
              barMark({ at: ['x', 'y'], value: [2, 3], horizontal: true, stack: 't', key: '2023' }),
              barMark({ at: ['x', 'y'], value: [1, -1], horizontal: true, stack: 't', key: '2024' }),
            ],
          },
        ],
      }),
    // A histogram with a span, a rule and a text annotation.
    histogram: () =>
      figureSpec({
        figure: page,
        scales: { x: { kind: 'linear', label: 'value' }, y: { kind: 'linear', label: 'count' } },
        panels: [
          {
            id: 'p',
            marks: [
              spanMark({ x: [2, 4], key: 'window' }),
              histogramMark([0.5, 1, 1.5, 2, 2.2, 2.5, 3, 3.1, 3.3, 4, 4.5, 5, 6.5], { bins: 6, key: 'values' }),
              ruleMark({ x: 3, dash: 'solid', colour: 'fg' }),
              textMark({ x: [3], y: [4], text: ['mode'], anchor: 'start', offset: [6, 0] }),
            ],
          },
        ],
      }),
    // Points sized, shaped and coloured on a diverging scale; error bars in both directions; the legend on the right.
    points: () =>
      figureSpec({
        figure: page,
        legend: { position: 'right' },
        scales: { colour: { kind: 'diverging', label: 'change' }, size: { kind: 'size', range: [5, 18] } },
        panels: [
          {
            id: 'p',
            marks: [
              errorBarMark({ at: [1, 3, 5], lower: [0.5, 1.5, 2], upper: [1.5, 2.5, 4] }),
              errorBarMark({ at: [3.5], lower: [2], upper: [4], horizontal: true }),
              pointMark({ x: [1, 3, 5], y: [1, 2, 3], key: 'estimate', shape: 'diamond', size: 9 }),
              pointMark({ x: [2, 4, 6], y: [3, 1, 2], values: [-2, 0.5, 2], sizes: [1, 2, 3] }),
              pointMark({ x: [2, 3, 4, 5], y: [0.5, 3.5, 3, 0.5], shapes: ['a', 'b', 'a', 'b'], key: 'shaped' }),
            ],
          },
        ],
      }),
    // A diverging field and contours sharing one colour scale (one bar for the figure), and a vector field.
    fields: () =>
      figureSpec({
        figure: figure({ width: 640, aspect: 2, mode }),
        scales: { colour: { kind: 'diverging', label: 'z' } },
        panels: [
          {
            id: 'field',
            title: 'field',
            marks: [fieldMark({ x: [-2, 2], y: [-2, 2], values: grid(10, (x, y) => x * y) })],
          },
          {
            id: 'contours',
            col: 1,
            title: 'contours and arrows',
            marks: [
              contourMark({
                x: [-2, 2],
                y: [-2, 2],
                values: grid(10, (x, y) => x * y),
                levels: [-2, -1, 0, 1, 2],
                colourScale: 'colour',
              }),
              vectorMark({
                x: [-1.5, -0.5, 0.5, 1.5, -1, 1],
                y: [-1.5, 0.5, -0.5, 1.5, 1, -1],
                u: [1, 0, -1, 0, 0.5, -0.5],
                v: [0, 1, 0, -1, 0.5, 0.5],
              }),
            ],
          },
        ],
      }),
    // A time axis, a log axis and a secondary axis.
    axes: () =>
      figureSpec({
        figure: page,
        scales: {
          t: { kind: 'time', label: 'date' },
          loss: { kind: 'log', label: 'loss' },
          rate: { kind: 'linear', label: 'rate', format: 'percent' },
        },
        panels: [
          {
            id: 'p',
            x: 't',
            y: 'loss',
            y2: 'rate',
            marks: [
              lineMark({
                x: xs.map((d) => Date.UTC(2024, 0, 1 + 7 * d)),
                y: wave((x) => 10 ** (1 - x / 3)),
                key: 'loss',
              }),
              lineMark({
                x: xs.map((d) => Date.UTC(2024, 0, 1 + 7 * d)),
                y: wave((x) => x / 20),
                key: 'rate',
                secondary: true,
              }),
            ],
          },
        ],
      }),
    // Marginals: a scatter with histograms above and beside it on shared scales, a text cell, the legend below, equal aspect.
    layout: () =>
      figureSpec({
        figure: figure({ width: 520, height: 520, mode }),
        rows: 2,
        cols: 2,
        widths: [4, 1],
        heights: [1, 4],
        wspace: 6,
        hspace: 6,
        legend: { position: 'bottom' },
        scales: {
          x: { kind: 'linear', label: 'x' },
          y: { kind: 'linear', label: 'y' },
          n: { kind: 'linear', show: false },
          m: { kind: 'linear', show: false },
        },
        panels: [
          {
            id: 'top',
            row: 0,
            col: 0,
            y: 'n',
            marks: [histogramMark([1, 2, 2, 3, 3, 3, 4, 4, 5], { bins: 5, key: 'x' })],
          },
          {
            id: 'side',
            row: 1,
            col: 1,
            x: 'm',
            marks: [histogramMark([1, 1, 2, 2, 2, 3, 4], { bins: 4, horizontal: true, key: 'y' })],
          },
          {
            id: 'main',
            row: 1,
            col: 0,
            aspect: 'equal',
            marks: [pointMark({ x: [1, 2, 2, 3, 3, 3, 4, 4, 5], y: [1, 1, 2, 2, 2, 3, 4, 3, 2], key: 'points' })],
          },
        ],
        texts: [{ id: 'note', row: 0, col: 1, text: 'n = 9', size: 11 }],
      }),
    // Cells with written values on two band scales, row 0 at the top: a confusion matrix.
    cells: () =>
      figureSpec({
        figure: figure({ width: 480, height: 400, mode }),
        scales: {
          x: { kind: 'band', domain: ['cat', 'dog', 'fox'], label: 'predicted' },
          y: { kind: 'band', domain: ['cat', 'dog', 'fox'], label: 'true', reverse: true },
          colour: { kind: 'sequential', ramp: 'blues', domain: [0, 9] },
        },
        panels: [
          {
            id: 'p',
            marks: [
              cellMark([
                [5, 1, 0],
                [2, 7, 1],
                [0, 1, Number.NaN],
              ]),
            ],
          },
        ],
      }),
    // The boundaries: gaps at NaN and infinities, an empty mark, a line leaving fixed limits (clipped), rectangles
    // reaching outside, and a log axis over values with non-positive ones.
    boundaries: () =>
      figureSpec({
        figure: page,
        scales: { x: { kind: 'linear', domain: [0, 6] }, y: { kind: 'linear', domain: [-1, 1] }, l: { kind: 'log' } },
        panels: [
          {
            id: 'clip',
            marks: [
              lineMark({
                x: [0, 1, 2, 3, 4, 5, 6, 7],
                y: [0, 0.5, Number.NaN, 2, -0.5, Number.POSITIVE_INFINITY, 0.2, 0.4],
                key: 'gaps',
              }),
              rectMark({ x0: [5], x1: [8], y0: [-2], y1: [0.5], key: 'outside' }),
              pointMark({ x: [], y: [], key: 'empty' }),
            ],
          },
          { id: 'log', col: 1, y: 'l', x: 'i', marks: [lineMark({ y: [0, -1, 10, 100, 1000], key: 'positive part' })] },
        ],
      }),
  }
}

/** The figures by family name, light (the references of stage 1). */
export const FAMILIES: Readonly<Record<string, () => FigureSpec>> = families('light')
