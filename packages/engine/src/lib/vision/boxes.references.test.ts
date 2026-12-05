// Non-maximum suppression, soft NMS, anchor matching, the box overlaps and detection mAP against plain references: greedy suppression
// over the full overlap matrix, a double loop for soft NMS and for the matcher, the overlap formulas written out for each pair, and
// the PASCAL VOC evaluation written as voc_eval does it. The torchvision, OpenCV and pycocotools values are held in the golden tests.
import { describe, expect, it } from 'vitest'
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
import { runAlgorithm } from '../trace/index.ts'
import * as V from './index.ts'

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

/** The intersection, union and enclosing area of two boxes, by the plain formulas. */
function areas(a: readonly number[], b: readonly number[]): { inter: number; union: number; encl: number } {
  const [ax1, ay1, ax2, ay2] = a as [number, number, number, number]
  const [bx1, by1, bx2, by2] = b as [number, number, number, number]
  const inter =
    Math.max(0, Math.min(ax2, bx2) - Math.max(ax1, bx1)) * Math.max(0, Math.min(ay2, by2) - Math.max(ay1, by1))
  const union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
  const encl = (Math.max(ax2, bx2) - Math.min(ax1, bx1)) * (Math.max(ay2, by2) - Math.min(ay1, by1))
  return { inter, union, encl }
}
const iouOf = (a: readonly number[], b: readonly number[]): number => {
  const { inter, union } = areas(a, b)
  return inter / union
}

/** Greedy suppression over the full IoU matrix of the pairwise metric. */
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

describe('non-maximum suppression', () => {
  it('hard suppression at several thresholds is the greedy suppression over the full matrix', () => {
    for (const t of THRESHOLDS) expect(V.nms(B, S, t), `threshold ${t}`).toEqual(reference(B, S, t))
  })

  it('what is kept is by decreasing score, no two kept boxes overlap beyond the threshold, and every removed box is covered', () => {
    for (const t of [0.3, 0.5, 0.7]) {
      const keep = V.nms(B, S, t)
      for (let i = 1; i < keep.length; i++)
        expect(S[keep[i] as number] as number).toBeLessThanOrEqual(S[keep[i - 1] as number] as number)
      for (const i of keep)
        for (const j of keep) if (i !== j) expect(iouOf(B[i] as number[], B[j] as number[])).toBeLessThanOrEqual(t)
      const kept = new Set(keep)
      for (let j = 0; j < B.length; j++) {
        if (kept.has(j)) continue
        expect(
          keep.some((i) => (S[i] as number) >= (S[j] as number) && iouOf(B[i] as number[], B[j] as number[]) > t),
          `box ${j}`,
        ).toBe(true)
      }
    }
  })

  it('equal scores, zero-area boxes, copies and overlaps of exactly one half', () => {
    for (const t of [0, 0.3, 0.5, 0.99])
      expect(V.nms(EDGE, EDGE_SCORES, t), `threshold ${t}`).toEqual(reference(EDGE, EDGE_SCORES, t))
    // Two boxes overlapping by exactly one half are both kept at a threshold of one half (the test is strict) and not below it.
    expect(V.nms(EDGE.slice(0, 2), [0.9, 0.8], 0.5)).toEqual([0, 1])
    expect(V.nms(EDGE.slice(0, 2), [0.9, 0.8], 0.4)).toEqual([0])
    const flat = Array.from({ length: 400 }, () => 0.5)
    expect(V.nms(B, flat, 0.5)).toEqual(reference(B, flat, 0.5))
    expect(V.nms([], [], 0.5)).toEqual([])
    expect(V.nms([[0, 0, 1, 1]], [0.3], 0.5)).toEqual([0])
  })

  it('per class is suppression within each class alone', () => {
    const classes = B.map((_, i) => i % 3)
    for (const t of [0.3, 0.6]) {
      const want: number[] = []
      for (const c of [0, 1, 2]) {
        const members = classes.flatMap((k, i) => (k === c ? [i] : []))
        const kept = reference(
          members.map((i) => B[i] as number[]),
          members.map((i) => S[i] as number),
          t,
        )
        want.push(...kept.map((k) => members[k] as number))
      }
      expect([...V.batchedNms(B, S, classes, t)].sort((a, b) => a - b)).toEqual(want.sort((a, b) => a - b))
    }
  })
})

/** Soft NMS as OpenCV does it, written as a double loop with scores kept in single precision. */
function softReference(
  b: readonly number[][],
  s: readonly number[],
  o: { method?: 'gaussian' | 'linear'; sigma?: number; iouThreshold?: number; scoreThreshold?: number; topK?: number },
): { indices: number[]; scores: number[] } {
  const f = Math.fround
  const sigma = f(o.sigma ?? 0.5)
  const thr = f(o.iouThreshold ?? 0.3)
  const floor = f(o.scoreThreshold ?? 0.001)
  const score = s.map((v) => f(v))
  const live = new Set(s.keys())
  const indices: number[] = []
  const kept: number[] = []
  const iou = toFlat(pairwiseIou(b, b))
  const limit = o.topK === undefined || o.topK === 0 ? b.length : o.topK
  while (live.size > 0 && indices.length < limit) {
    let best = -1
    for (const i of live)
      if (
        best < 0 ||
        (score[i] as number) > (score[best] as number) ||
        ((score[i] as number) === (score[best] as number) && i < best)
      )
        best = i
    if ((score[best] as number) < floor) break
    live.delete(best)
    indices.push(best)
    kept.push(score[best] as number)
    for (const j of live) {
      if ((score[j] as number) < floor) continue
      const overlap = f(1 - f(1 - (iou[best * b.length + j] as number)))
      if (o.method === 'linear') {
        if (overlap > thr) score[j] = f((score[j] as number) * f(1 - overlap))
      } else score[j] = f((score[j] as number) * f(Math.exp(f(-f(overlap * overlap) / sigma))))
    }
  }
  return { indices, scores: kept }
}

describe('soft non-maximum suppression', () => {
  const b = B.slice(0, 120)
  const s = S.slice(0, 120)

  it.each(['gaussian', 'linear'] as const)(
    "%s decay: the kept indices and their scores are the double loop's",
    (method) => {
      for (const options of [
        { method },
        { method, topK: 15, scoreThreshold: 0.1 },
        { method, sigma: 0.3, iouThreshold: 0.5 },
      ]) {
        const got = V.softNms(b, s, options)
        const want = softReference(b, s, options)
        expect(got.indices, JSON.stringify(options)).toEqual(want.indices)
        for (const [i, v] of want.scores.entries()) expect(got.scores[i] as number).toBeCloseTo(v, 6)
      }
    },
  )

  it('a stepped run keeps one box per step, and the first k steps are the first k of the whole run', () => {
    for (const method of ['gaussian', 'linear'] as const) {
      const whole = V.softNms(b, s, { method })
      for (const steps of [1, 5, 30]) {
        const partial = runAlgorithm(V.softNmsAlgorithm(b, s, { method }), { maxSteps: steps }).state
        expect(partial.indices.length).toBe(steps)
        expect(partial.indices).toEqual(whole.indices.slice(0, steps))
      }
    }
  })

  it('zero-area boxes, copies and equal scores with linear decay and a threshold of 0.4', () => {
    const options = { method: 'linear', iouThreshold: 0.4 } as const
    const got = V.softNms(EDGE, EDGE_SCORES, options)
    const want = softReference(EDGE, EDGE_SCORES, options)
    expect(got.indices).toEqual(want.indices)
    for (const [i, v] of want.scores.entries()) expect(got.scores[i] as number).toBeCloseTo(v, 6)
  })
})

describe('matching anchors to targets', () => {
  /** Each anchor takes its best target (the first on ties) at or above the high threshold, -1 below the low one and -2 between. */
  function matcher(
    targets: readonly number[][],
    anchors: readonly number[][],
    o: { highThreshold?: number; lowThreshold?: number; allowLowQuality?: boolean },
  ): number[] {
    const high = o.highThreshold ?? 0.7
    const low = o.lowThreshold ?? 0.3
    const iou = targets.map((t) => anchors.map((a) => iouOf(t, a)))
    const best = anchors.map((_, j) =>
      iou.reduce((k, row, i) => ((row[j] as number) > ((iou[k] as number[])[j] as number) ? i : k), 0),
    )
    const out = best.map((k, j) => {
      const v = (iou[k] as number[])[j] as number
      return v < low ? -1 : v < high ? -2 : k
    })
    if (o.allowLowQuality)
      for (const row of iou) {
        const top = Math.max(...row)
        for (const [j, v] of row.entries()) if (v === top) out[j] = best[j] as number
      }
    return out
  }

  it('default thresholds, low-quality matches, other thresholds and degenerate boxes', () => {
    const targets = B.slice(0, 12)
    const anchors = boxes(5, 150)
    for (const o of [{}, { allowLowQuality: true }, { highThreshold: 0.4, lowThreshold: 0.1, allowLowQuality: true }])
      expect(V.matchAnchors(targets, anchors, o), JSON.stringify(o)).toEqual(matcher(targets, anchors, o))
    const edge = { lowThreshold: 0.2 }
    expect(V.matchAnchors(EDGE.slice(0, 2), EDGE, edge)).toEqual(matcher(EDGE.slice(0, 2), EDGE, edge))
  })

  it('an anchor equal to a target matches it, a far one matches nothing', () => {
    expect(
      V.matchAnchors(
        [[0, 0, 10, 10]],
        [
          [0, 0, 10, 10],
          [5, 5, 15, 15],
          [40, 40, 50, 50],
        ],
      ),
    ).toEqual([0, -1, -1])
  })
})

describe('the pairwise box overlaps', () => {
  it('one overlap from flat boxes is an entry of the pairwise matrix', () => {
    const a = boxes(11, 9)
    const c = [...boxes(12, 7), ...EDGE]
    const m = toFlat(pairwiseIou(a, c))
    const fa = Float64Array.from(a.flat())
    const fc = Float64Array.from(c.flat())
    for (let i = 0; i < a.length; i++)
      for (let j = 0; j < c.length; j++) expect(Object.is(boxIouAt(fa, i, fc, j), m[i * c.length + j])).toBe(true)
  })

  it('IoU, generalised, distance and complete IoU of two sets are the formulas', () => {
    const a = [...boxes(7, 30), ...EDGE]
    const c = [...boxes(8, 40), ...EDGE]
    const eps = 1e-7
    const close = (got: number, want: number, label: string): void => {
      if (Number.isNaN(want)) expect(got, label).toBeNaN()
      else expect(Math.abs(got - want), label).toBeLessThan(1e-9)
    }
    const iou = toFlat(pairwiseIou(a, c))
    const giou = toFlat(generalizedBoxIou(a, c))
    const diou = toFlat(distanceBoxIou(a, c))
    const ciou = toFlat(completeBoxIou(a, c))
    for (const [i, p] of a.entries())
      for (const [j, q] of c.entries()) {
        const k = i * c.length + j
        const { inter, union, encl } = areas(p, q)
        const base = inter / union
        close(iou[k] as number, base, `iou ${i},${j}`)
        close(giou[k] as number, base - (encl - union) / encl, `giou ${i},${j}`)
        const dx = ((p[0] as number) + (p[2] as number) - (q[0] as number) - (q[2] as number)) / 2
        const dy = ((p[1] as number) + (p[3] as number) - (q[1] as number) - (q[3] as number)) / 2
        const diag =
          (Math.max(p[2] as number, q[2] as number) - Math.min(p[0] as number, q[0] as number)) ** 2 +
          (Math.max(p[3] as number, q[3] as number) - Math.min(p[1] as number, q[1] as number)) ** 2
        const distance = base - (dx * dx + dy * dy) / (diag + eps)
        close(diou[k] as number, distance, `diou ${i},${j}`)
        const v =
          (4 / Math.PI ** 2) *
          (Math.atan(((q[2] as number) - (q[0] as number)) / ((q[3] as number) - (q[1] as number))) -
            Math.atan(((p[2] as number) - (p[0] as number)) / ((p[3] as number) - (p[1] as number)))) **
            2
        const alpha = v / (1 - base + v + eps)
        close(ciou[k] as number, distance - alpha * v, `ciou ${i},${j}`)
      }
  })

  it('identical boxes have every overlap at 1, and disjoint ones an IoU of 0 and a negative generalised IoU', () => {
    const one = [[0, 0, 4, 4]]
    for (const f of [pairwiseIou, generalizedBoxIou, distanceBoxIou, completeBoxIou])
      expect(toFlat(f(one, one))[0]).toBeCloseTo(1, 6)
    const far = [[10, 10, 14, 14]]
    expect(toFlat(pairwiseIou(one, far))[0]).toBe(0)
    expect(toFlat(generalizedBoxIou(one, far))[0] as number).toBeLessThan(0)
  })
})

describe('mean average precision', () => {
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

  /** voc_eval: detections by decreasing score, each takes its best ground truth of the class; difficult ones are ignored. */
  function voc(threshold: number, elevenPoint: boolean): { map: number; perClass: Record<string, number> } {
    const perClass: Record<string, number> = {}
    for (const cls of [0, 1, 2]) {
      const gts = images.map((im) =>
        im.targets.boxes.flatMap((box, i) =>
          im.targets.labels[i] === cls ? [{ box, difficult: im.targets.difficult[i] === 1, taken: false }] : [],
        ),
      )
      const npos = gts.flat().filter((g) => !g.difficult).length
      const dets = images.flatMap((im, image) =>
        im.preds.boxes.flatMap((box, i) =>
          im.preds.labels[i] === cls ? [{ image, box, score: im.preds.scores[i] as number }] : [],
        ),
      )
      dets.sort((p, q) => q.score - p.score)
      const tp: number[] = []
      const fp: number[] = []
      for (const d of dets) {
        let best = -1
        let top = -1
        for (const [g, gt] of (gts[d.image] as { box: number[] }[]).entries()) {
          const o = iouOf(d.box, gt.box)
          if (o > top) {
            top = o
            best = g
          }
        }
        const gt = (gts[d.image] as { difficult: boolean; taken: boolean }[])[best]
        if (gt !== undefined && top > threshold) {
          if (gt.difficult) continue
          if (!gt.taken) {
            gt.taken = true
            tp.push(1)
            fp.push(0)
          } else {
            tp.push(0)
            fp.push(1)
          }
        } else {
          tp.push(0)
          fp.push(1)
        }
      }
      let ctp = 0
      let cfp = 0
      const rec: number[] = []
      const prec: number[] = []
      for (const [i, t] of tp.entries()) {
        ctp += t
        cfp += fp[i] as number
        rec.push(ctp / npos)
        prec.push(ctp / (ctp + cfp))
      }
      let ap = 0
      if (elevenPoint) {
        for (let k = 0; k <= 10; k++) {
          let p = 0
          for (const [i, r] of rec.entries()) if (r >= k * 0.1 - 1e-12) p = Math.max(p, prec[i] as number)
          ap += p / 11
        }
      } else {
        const mrec = [0, ...rec, 1]
        const mpre = [0, ...prec, 0]
        for (let i = mpre.length - 1; i > 0; i--) mpre[i - 1] = Math.max(mpre[i - 1] as number, mpre[i] as number)
        for (let i = 1; i < mrec.length; i++)
          if (mrec[i] !== mrec[i - 1]) ap += ((mrec[i] as number) - (mrec[i - 1] as number)) * (mpre[i] as number)
      }
      perClass[String(cls)] = ap
    }
    const values = Object.values(perClass)
    return { map: values.reduce((a, b) => a + b, 0) / values.length, perClass }
  }

  it.each([
    ['voc', 0.5, false],
    ['voc2007', 0.4, true],
  ] as const)("%s: the per-class APs and their mean are voc_eval's", (protocol, iouThreshold, elevenPoint) => {
    const got = detectionMeanAveragePrecision(preds, targets, { protocol, iouThreshold }).breakdown as Record<
      string,
      number
    >
    const want = voc(iouThreshold, elevenPoint)
    for (const [cls, ap] of Object.entries(want.perClass)) expect(got[cls] as number, `class ${cls}`).toBeCloseTo(ap, 9)
    expect(got['map'] as number).toBeCloseTo(want.map, 9)
  })

  it('perfect detections score 1 under every protocol, and wrong-class or displaced ones score 0', () => {
    const gt = [
      [0, 0, 10, 10],
      [20, 20, 40, 45],
    ]
    const perfect = [{ boxes: gt, scores: [0.9, 0.8], labels: [0, 1] }]
    const truth = [{ boxes: gt, labels: [0, 1] }]
    for (const protocol of ['coco', 'voc', 'voc2007'] as const)
      expect(detectionMeanAveragePrecision(perfect, truth, { protocol }).estimate.value, protocol).toBeCloseTo(1, 9)
    const wrongClass = [{ boxes: gt, scores: [0.9, 0.8], labels: [1, 0] }]
    expect(detectionMeanAveragePrecision(wrongClass, truth, { protocol: 'voc' }).estimate.value).toBe(0)
    const displaced = [{ boxes: gt.map((g) => g.map((v) => v + 30)), scores: [0.9, 0.8], labels: [0, 1] }]
    expect(detectionMeanAveragePrecision(displaced, truth, { protocol: 'coco' }).estimate.value).toBe(0)
  })

  it('a false positive ahead of the true positive halves the average precision of a one-object class', () => {
    const truth = [{ boxes: [[0, 0, 10, 10]], labels: [0] }]
    const ahead = [
      {
        boxes: [
          [50, 50, 60, 60],
          [0, 0, 10, 10],
        ],
        scores: [0.9, 0.8],
        labels: [0, 0],
      },
    ]
    for (const protocol of ['voc', 'coco'] as const)
      expect(detectionMeanAveragePrecision(ahead, truth, { protocol }).estimate.value, protocol).toBeCloseTo(0.5, 9)
    // The 11-point rule takes the best precision at every recall level: 1/2 at all eleven.
    expect(detectionMeanAveragePrecision(ahead, truth, { protocol: 'voc2007' }).estimate.value).toBeCloseTo(0.5, 9)
  })
})
