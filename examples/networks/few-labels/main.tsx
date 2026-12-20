/**
 * Example "Two moons from six labels": a network that learns from rows without a label, with three
 * of the library's ways of using them side by side, each run as a session and watched as it trains.
 *
 * Two moons of 300 rows, of which six carry their class (three a moon) and the rest -1. The same
 * network is trained three ways (`semiSupervisedClassifier`, its `method` slot): on the six labels
 * alone (the supervised baseline the docs ask to compare with), with virtual adversarial training
 * (VAT), and with FixMatch. Each session is stepped to the end and the model of every 50th step is
 * read back (`fittedAt`) and scored on 1000 fresh rows the fit never saw, so the curves are held-out
 * accuracy over training. The tape gives each method's own view of itself: the mean confidence of
 * its answers on the unlabelled rows. The dataset carries its truth, the class of every row, so the
 * labels of the 294 rows the methods were not told can be checked too.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import type { DecisionSurface } from 'omai-engine/exposition'
import { semiSupervisedClassifier } from 'omai-engine/networks'
import { key, permutation } from 'omai-engine/random'
import {
  arange,
  asTensor,
  concat,
  equal,
  expandDims,
  full,
  item,
  logicalAnd,
  mean,
  nonzero,
  scatter,
  slice,
  sum,
  take,
  toFlat,
} from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import { figure } from 'omai-render/figure'
import { stillOf } from 'omai-render/views'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Outcome } from '../../_shared/contract.ts'
import { Figure, Panel, panelFigure } from '../../_shared/figure.tsx'

export const meta: ExampleModule['meta'] = {
  title: 'Two moons from six labels',
  summary:
    'Semi-supervised networks (supervised baseline, VAT, FixMatch) as sessions: held-out accuracy and confidence by step.',
  readme: false,
  alt: 'The decision surface of a network trained with virtual adversarial training from six labels, the held-out accuracy of three methods by step, and their confidence on the unlabelled rows by step',
}

const N = 300
const EVERY = 50
const METHODS = ['supervised', 'vat', 'fixMatch'] as const

interface Result {
  readonly surface: DecisionSurface
  readonly steps: number[]
  /** Held-out accuracy at every 50th step, by method. */
  readonly accuracy: Readonly<Record<string, number[]>>
  /** The mean confidence on the unlabelled reference rows at every step, by method. */
  readonly confidence: Readonly<Record<string, number[]>>
}

export function run(): Outcome<Result> {
  const { data } = generate(moons, { knobs: { n: N, noise: 0.1 }, key: key(1) })
  const held = generate(moons, { knobs: { n: 1000, noise: 0.1 }, key: key(101) }).data
  const y = asTensor(data.y ?? [])
  // three rows of each class, taken in a random order, keep their label; the rest get -1
  const order = asTensor(permutation(key(8), N))
  const shuffled = take(y, order)
  const firstOf = (c: number) => {
    const [rows] = nonzero(equal(shuffled, c))
    if (rows === undefined) throw new Error('few-labels: no row of a class')
    return take(order, slice(rows, [0], [3]))
  }
  const labelled = concat([firstOf(0), firstOf(1)], 0)
  const partial = scatter(full([N], -1), expandDims(labelled, 1), take(y, labelled))
  const train = { x: data.x, y: partial }
  const hidden = equal(partial, -1)

  const accuracy: Record<string, number[]> = {}
  const confidence: Record<string, number[]> = {}
  const transduced: Record<string, number> = {}
  const sessions: Record<string, ReturnType<typeof session>> = {}
  // one session per method: the same network, data and key, only the use of the unlabelled rows differs
  const session = (kind: string) =>
    semiSupervisedClassifier({ method: { kind } })
      .withObservables({ fit: { 'semi/confidence': true, 'semi/used': true } })
      .session(train, { key: key(1) })
  let steps: number[] = []
  for (const kind of METHODS) {
    const s = session(kind)
    s.advance()
    sessions[kind] = s
    // the model of every 50th step, scored on rows it never saw
    steps = toFlat(arange(0, s.t + 1, EVERY))
    accuracy[kind] = steps.map((t) => item(mean(equal(s.fittedAt(t).predict(held.x), asTensor(held.y ?? [])))))
    const last = s.fittedAt(s.t)
    confidence[kind] = toFlat(last.observed['semi/confidence'].values)
    // the labels it gave the rows it was not told, against their true class
    const right = equal(asTensor(last.transduction), y)
    transduced[kind] = item(sum(logicalAnd(right, hidden))) / item(sum(hidden))
  }
  const vat = sessions['vat']
  if (vat === undefined) throw new Error('few-labels: no VAT session')
  const surface = vat.probe(vat.t, 'model/decision-surface', { resolution: 60 })
  const fmt = (v: number | undefined): string => (v ?? Number.NaN).toFixed(3)
  const notes = [
    `six labels among ${N} rows; ${vat.t} steps each (${METHODS.map((m) => sessions[m]?.status).join(', ')})`,
    `held-out accuracy at the end: ${METHODS.map((m) => `${m} ${fmt(accuracy[m]?.at(-1))}`).join(', ')}`,
    `labels given to the ${N - 6} unlabelled rows, right against the truth: ` +
      METHODS.map((m) => `${m} ${fmt(transduced[m])}`).join(', '),
    `mean confidence on the unlabelled rows at the end: ` +
      METHODS.map((m) => `${m} ${fmt(confidence[m]?.at(-1))}`).join(', '),
  ]
  // the tape is that of a plain fit of VAT: a session's tape also holds a checkpoint of the
  // weights every ten steps (15 MB for one of these runs)
  const fit = semiSupervisedClassifier({ method: { kind: 'vat' } })
    .withObservables({ fit: { 'semi/confidence': true, 'semi/used': true } })
    .fit(train, { key: key(1) })
  return { result: { surface, steps, accuracy, confidence }, tapes: { vat: fit.run }, notes }
}

const COLOURS: Readonly<Record<string, string>> = { supervised: 'muted', vat: 'tab0', fixMatch: 'tab3' }

/** A panel's figure, 340 high, with room on the left for the tick labels. */
function frame(width: number, mode: Mode) {
  return figure({ width, height: 340, mode, padding: { top: 30, right: 14, bottom: 46, left: 56 } })
}

export function View({ result, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const surface = stillOf(result.surface, { mode, figure: panelFigure(360, 340, mode) })
  const held = METHODS.map((m) => ({
    x: result.steps,
    y: result.accuracy[m] ?? [],
    name: m,
    colour: COLOURS[m] ?? 'tab5',
    width: 2,
  }))
  const accuracy = cartesian([lines(held, { mode })], {
    mode,
    figure: frame(340, mode),
    x: { label: 'training step' },
    y: { label: 'accuracy on 1000 fresh rows', limits: [0.5, 1] },
    legend: true,
  })
  const sure = METHODS.map((m) => {
    const values = result.confidence[m] ?? []
    return { x: values.map((_, t) => t), y: values, name: m, colour: COLOURS[m] ?? 'tab5' }
  })
  const confidence = cartesian([lines(sure, { mode })], {
    mode,
    figure: frame(340, mode),
    x: { label: 'training step' },
    y: { label: 'mean confidence, unlabelled rows', limits: [0.5, 1] },
    legend: true,
  })
  return (
    <Figure width={1040} height={370} title={meta.alt} mode={mode}>
      <Panel x={0} width={360} height={340} title="VAT at the end" still={surface} />
      <Panel x={360} width={340} height={340} title="held-out accuracy, by step" still={accuracy} />
      <Panel x={700} width={340} height={340} title="how sure each one is, by step" still={confidence} />
    </Figure>
  )
}
