// Non-maximum suppression, soft NMS, anchor matching and the box overlaps, pinned bit for bit: they computed the whole IoU matrix of
// the boxes (through the pairwise metrics) and now compute the overlaps they need, when they need them. The pins were taken from the
// code before the change; the keep sets are also compared with a plain greedy suppression over the full matrix.
import { afterAll, describe, expect, it } from 'vitest'
import { hashOf, tapePin, trajectoryPin, valuesPin } from '../../testing/pins.ts'
import {
  boxIouAt,
  completeBoxIou,
  detectionMeanAveragePrecision,
  distanceBoxIou,
  generalizedBoxIou,
  boxIou as pairwiseIou,
} from '../metrics/index.ts'
import { key, uniform } from '../random/index.ts'
import { toFlat } from '../tensor/index.ts'
import * as V from './index.ts'

const PINS: Record<string, string> = {
  'nms/0': '0fa48257e56725d9',
  'nms/0.1': '2c2a073a760a896a',
  'nms/0.3': '6f31e9dd66adf07f',
  'nms/0.5': '58cd3419cb20a24d',
  'nms/0.7': 'd931a7279f010e89',
  'nms/0.95': '90b4a04bfa95e207',
  'nms/1': '90b4a04bfa95e207',
  'nms/edge/0': '[0,2,3,5,6,7]',
  'nms/edge/0.3': '[0,2,3,5,6,7]',
  'nms/edge/0.5': '[0,1,2,3,5,6,7]',
  'nms/edge/0.99': '[0,1,2,3,5,6,7]',
  'batchedNms/0.3': 'a7160d2ca01b89bc',
  'batchedNms/0.6': '5644c310350bb932',
  'softNms/gaussian': 'fa23de95ee6e4ef9',
  'softNms/gaussian/top': '9b3c9a392812471f',
  'softNms/gaussian/states': '60 completed 83d52c8330a1d5e7',
  'softNms/gaussian/tape': '60 completed 9c8ca3e1b55ef56f',
  'softNms/linear': '685960324b3d112c',
  'softNms/linear/top': '5b18b1443376f354',
  'softNms/linear/states': '60 completed df51ab7d220c7bf9',
  'softNms/linear/tape': '60 completed 690e005e88df96be',
  'softNms/edge': '38ded5439f793229',
  'matchAnchors/default': '39317db34f560669',
  'matchAnchors/low-quality': '1c37c8f1468ccc53',
  'matchAnchors/thresholds': 'd81548ac4e8705fc',
  'matchAnchors/edge': '6368f95330a71ab5',
  boxIou: '53b6f4afe72e11fb',
  generalizedBoxIou: '56fd0e307c880fe2',
  distanceBoxIou: '87a3a3b756bc19b7',
  completeBoxIou: '0332d81a34f0410e',
  'map/coco': 'ee1040ce8177f742',
  'map/voc': '18474eb25f703a3a',
  'map/voc2007': '366db5b65081bfe8',
}

const unset: string[] = []

/** Compare a pin with the value taken from the code before the speed fix (an unset pin fails at the end and prints its value). */
function expectPin(name: string, actual: string): void {
  const want = PINS[name]
  if (want === undefined) unset.push(`  '${name}': '${actual}',`)
  else expect(actual, name).toBe(want)
}

afterAll(() => {
  if (unset.length > 0) throw new Error(`unset pins\n${unset.join('\n')}`)
})

/** `n` boxes with integer corners on an 80 x 80 canvas (so overlaps tie and thresholds are met exactly). */
function boxes(seed: number, n: number): number[][] {
  const u = toFlat(uniform(key(seed), [n, 4]))
  return Array.from({ length: n }, (_, i) => {
    const x = Math.floor((u[4 * i] ?? 0) * 80)
    const y = Math.floor((u[4 * i + 1] ?? 0) * 80)
    return [x, y, x + 4 + Math.floor((u[4 * i + 2] ?? 0) * 30), y + 4 + Math.floor((u[4 * i + 3] ?? 0) * 30)]
  })
}

/** Scores in steps of 0.05, so many are equal. */
function scores(seed: number, n: number): number[] {
  return toFlat(uniform(key(seed), [n])).map((v) => Math.round(v * 20) / 20)
}

const B = boxes(1, 400)
const S = scores(2, 400)
const THRESHOLDS = [0, 0.1, 0.3, 0.5, 0.7, 0.95, 1]
// Boxes of zero area (an IoU of 0 / 0), copies of one box, and pairs overlapping by exactly one half.
const EDGE = [
  [0, 0, 10, 10],
  [0, 0, 10, 20],
  [5, 5, 5, 5],
  [5, 5, 5, 5],
  [0, 0, 10, 10],
  [3, 3, 3, 9],
  [10, 0, 20, 10],
  [0, 10, 10, 20],
]
const EDGE_SCORES = [0.9, 0.9, 0.9, 0.8, 0.7, 0.7, 0.6, 0.5]

/** Greedy suppression over the full IoU matrix of the pairwise metric: what nms did before. */
function reference(b: readonly number[][], s: readonly number[], threshold: number): number[] {
  const iou = toFlat(pairwiseIou(b, b))
  const order = s.map((_, i) => i).sort((p, q) => (s[q] ?? 0) - (s[p] ?? 0) || p - q)
  const removed = new Set<number>()
  const keep: number[] = []
  for (const i of order) {
    if (removed.has(i)) continue
    keep.push(i)
    for (let j = 0; j < b.length; j++) if ((iou[i * b.length + j] ?? 0) > threshold) removed.add(j)
  }
  return keep
}

describe('non-maximum suppression keeps what it kept', () => {
  it('hard suppression at several thresholds', () => {
    for (const t of THRESHOLDS) {
      const keep = V.nms(B, S, t)
      expect(keep, `threshold ${t}`).toEqual(reference(B, S, t))
      expectPin(`nms/${t}`, hashOf(JSON.stringify(keep)))
    }
  })

  it('equal scores, zero-area boxes, copies and overlaps of exactly one half', () => {
    for (const t of [0, 0.3, 0.5, 0.99]) {
      const keep = V.nms(EDGE, EDGE_SCORES, t)
      expect(keep, `threshold ${t}`).toEqual(reference(EDGE, EDGE_SCORES, t))
      expectPin(`nms/edge/${t}`, JSON.stringify(keep))
    }
    expect(V.nms(B, new Array<number>(400).fill(0.5), 0.5)).toEqual(reference(B, new Array<number>(400).fill(0.5), 0.5))
    expect(V.nms([], [], 0.5)).toEqual([])
    expect(V.nms([[0, 0, 1, 1]], [0.3], 0.5)).toEqual([0])
  })

  it('per class', () => {
    const classes = B.map((_, i) => i % 3)
    for (const t of [0.3, 0.6]) expectPin(`batchedNms/${t}`, hashOf(JSON.stringify(V.batchedNms(B, S, classes, t))))
  })

  it('soft suppression, both decays, as a result, as states and as a tape', () => {
    const b = B.slice(0, 120)
    const s = S.slice(0, 120)
    for (const method of ['gaussian', 'linear'] as const) {
      expectPin(`softNms/${method}`, hashOf(JSON.stringify(V.softNms(b, s, { method }))))
      expectPin(
        `softNms/${method}/top`,
        hashOf(JSON.stringify(V.softNms(b, s, { method, topK: 15, scoreThreshold: 0.1 }))),
      )
      expectPin(`softNms/${method}/states`, trajectoryPin(V.softNmsAlgorithm(b, s, { method }), 60))
      expectPin(`softNms/${method}/tape`, tapePin(V.softNmsAlgorithm(b, s, { method }), 60))
    }
    expectPin(
      'softNms/edge',
      hashOf(JSON.stringify(V.softNms(EDGE, EDGE_SCORES, { method: 'linear', iouThreshold: 0.4 }))),
    )
  })

  it('matching anchors to targets', () => {
    const targets = B.slice(0, 12)
    const anchors = boxes(5, 150)
    expectPin('matchAnchors/default', hashOf(JSON.stringify(V.matchAnchors(targets, anchors))))
    expectPin(
      'matchAnchors/low-quality',
      hashOf(JSON.stringify(V.matchAnchors(targets, anchors, { allowLowQuality: true }))),
    )
    expectPin(
      'matchAnchors/thresholds',
      hashOf(
        JSON.stringify(
          V.matchAnchors(targets, anchors, { highThreshold: 0.4, lowThreshold: 0.1, allowLowQuality: true }),
        ),
      ),
    )
    expectPin(
      'matchAnchors/edge',
      hashOf(JSON.stringify(V.matchAnchors(EDGE.slice(0, 2), EDGE, { lowThreshold: 0.2 }))),
    )
  })
})

describe('the pairwise box overlaps keep their values', () => {
  it('one overlap from flat boxes is an entry of the pairwise matrix', () => {
    const a = boxes(11, 9)
    const c = [...boxes(12, 7), ...EDGE]
    const m = toFlat(pairwiseIou(a, c))
    const fa = Float64Array.from(a.flat())
    const fc = Float64Array.from(c.flat())
    for (let i = 0; i < a.length; i++)
      for (let j = 0; j < c.length; j++) expect(Object.is(boxIouAt(fa, i, fc, j), m[i * c.length + j])).toBe(true)
  })

  it('IoU, generalised, distance and complete IoU of two sets', () => {
    const a = [...boxes(7, 30), ...EDGE]
    const c = [...boxes(8, 40), ...EDGE]
    expectPin('boxIou', valuesPin([pairwiseIou(a, c)]))
    expectPin('generalizedBoxIou', valuesPin([generalizedBoxIou(a, c)]))
    expectPin('distanceBoxIou', valuesPin([distanceBoxIou(a, c)]))
    expectPin('completeBoxIou', valuesPin([completeBoxIou(a, c)]))
  })

  it('mean average precision under COCO and VOC', () => {
    const images = Array.from({ length: 6 }, (_, im) => {
      const gt = boxes(20 + im, 7)
      const dt = [...gt.map((g) => g.map((v, k) => v + (k % 2 === 0 ? 1 : -1))), ...boxes(40 + im, 9)]
      const labels = toFlat(uniform(key(60 + im), [16])).map((v) => Math.floor(v * 3))
      return {
        preds: { boxes: dt, scores: scores(80 + im, 16), labels },
        targets: {
          boxes: gt,
          labels: labels.slice(0, 7),
          iscrowd: [0, 0, 0, 0, 0, 0, im % 2],
          difficult: [0, 0, 0, 0, 0, 0, 1],
        },
      }
    })
    const preds = images.map((i) => i.preds)
    const targets = images.map((i) => i.targets)
    expectPin('map/coco', hashOf(JSON.stringify(detectionMeanAveragePrecision(preds, targets).breakdown)))
    expectPin(
      'map/voc',
      hashOf(JSON.stringify(detectionMeanAveragePrecision(preds, targets, { protocol: 'voc' }).breakdown)),
    )
    expectPin(
      'map/voc2007',
      hashOf(
        JSON.stringify(
          detectionMeanAveragePrecision(preds, targets, { protocol: 'voc2007', iouThreshold: 0.4 }).breakdown,
        ),
      ),
    )
  })
})
