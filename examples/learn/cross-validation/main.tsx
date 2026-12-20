/**
 * Example "Cross-validation, fold by fold" (in the index, not in the README): a small network cross-validated on five
 * folds, with each fold's own training kept. The network is given the curves to record (`withObservables`), each fold's
 * held-out rows are also watched as it trains (`validateOnHeldOut`), and `series` reads every fold's curve back as one
 * tensor with the axes fold and step. Left, the training loss of each fold; right, the loss on its held-out rows.
 */
import { generate } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { crossValidate } from 'omai-engine/learn/model-selection'
import { mlpClassifier } from 'omai-engine/networks'
import { key } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { recorder } from 'omai-engine/trace'
import { cartesian, lines } from 'omai-render/charts'
import { figure } from 'omai-render/figure'
import type { Mode } from '../../_shared/colours.ts'
import type { ExampleModule, Outcome } from '../../_shared/contract.ts'
import { Figure, Panel } from '../../_shared/figure.tsx'

export const meta: ExampleModule['meta'] = {
  title: 'Cross-validation, fold by fold',
  summary: 'A network cross-validated on five folds: the training and held-out loss of every fold, read off the tape.',
  readme: false,
  alt: 'The training loss and the held-out loss of a small network on each of five cross-validation folds, by epoch',
}

interface Result {
  /** The training loss of each fold, by epoch. */
  readonly train: number[][]
  /** The loss on each fold's held-out rows, by epoch. */
  readonly heldOut: number[][]
  readonly accuracy: number[]
}

export function run(): Outcome<Result> {
  const { data } = generate(moons, { knobs: { n: 200, noise: 0.25 }, key: key(0) })
  // what to record is said on the model: its training loss and the loss on the rows it is validated on
  const net = mlpClassifier({ hidden: [16], epochs: 60, learningRate: 0.03 }).withObservables({
    fit: { 'train/loss': true, 'eval/loss': true },
  })
  // the tape keeps the cross-validation, each fold, and each fold's fit with its curves
  const tape = recorder()
  const cv = crossValidate(net, data, {
    cv: 5,
    tracer: tape,
    scoring: ['accuracy'],
    validateOnHeldOut: true,
    key: key(1),
  })
  // one tensor per curve, axes ['fold', 'step'], padded with NaN where a fold stopped early
  const train = toArray(cv.series('train/loss').values) as number[][]
  const heldOut = toArray(cv.series('eval/loss').values) as number[][]
  const accuracy = [...(cv.testScores['accuracy'] ?? [])]
  const last = heldOut.map((r) => r.at(-1) ?? Number.NaN)
  const notes = [
    `held-out accuracy by fold ${accuracy.map((a) => a.toFixed(3)).join(', ')}; mean ${(cv.mean['accuracy'] ?? 0).toFixed(3)}`,
    `held-out loss at the last epoch by fold ${last.map((v) => v.toFixed(3)).join(', ')}`,
  ]
  return { result: { train, heldOut, accuracy }, tapes: { run: tape.run() }, notes }
}

function foldCurves(curves: number[][], label: string, mode: Mode, limits: [number, number]): unknown {
  const epochs = curves[0]?.length ?? 0
  return cartesian(
    [
      lines(
        curves.map((y, i) => ({
          x: y.map((_, t) => t + 1),
          y,
          name: `fold ${i + 1}`,
        })),
      ),
    ],
    {
      mode,
      figure: figure({ width: 360, height: 320, padding: { top: 30, right: 14, bottom: 46, left: 60 } }),
      x: { label: 'epoch', limits: [1, epochs] },
      y: { label, limits },
      legend: true,
    },
  )
}

export function View({ result, mode = 'light' }: { result: Result; at?: number; mode?: Mode }) {
  const all = [...result.train.flat(), ...result.heldOut.flat()].filter((v) => Number.isFinite(v))
  const limits: [number, number] = [0, Math.max(...all) * 1.05]
  return (
    <Figure width={740} height={350} title={meta.alt} mode={mode}>
      <Panel
        x={0}
        width={370}
        height={320}
        title="training loss, by fold"
        still={foldCurves(result.train, 'loss', mode, limits)}
      />
      <Panel
        x={370}
        width={370}
        height={320}
        title="loss on the held-out rows, by fold"
        still={foldCurves(result.heldOut, 'loss', mode, limits)}
      />
    </Figure>
  )
}
