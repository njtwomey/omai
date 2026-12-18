/**
 * The table of the observability test of vision: one row per indexed algorithm and one for each function that runs one of
 * them in a single call. The images are a few pixels, the point sets a few dozen, and the failures hold a value that is not
 * a number. The patch estimator is held to its typed channels by `lib/vision/channels.test.ts`. Not part of the public
 * API: `lib/vision/observables.test.ts` reads it, with the exemptions beside it.
 */

import { asGenerated, images as imageData } from '../lib/data/index.ts'
import { key } from '../lib/random/index.ts'
import { fromStorage } from '../lib/tensor/index.ts'
import {
  failureFixture,
  type ObservableCase,
  pathCase,
  runAlgorithm,
  simulationCase,
  solverCase,
} from '../lib/trace/index.ts'
import * as vision from '../lib/vision/index.ts'

const nan = Number.NaN

const grid = (rows: number, cols: number, f: (i: number, j: number) => number): number[][] =>
  Array.from({ length: rows }, (_, i) => Array.from({ length: cols }, (_, j) => f(i, j)))

const halves = grid(12, 12, (_, j) => (j < 6 ? 0.1 : 0.9))
const lostHalves = grid(12, 12, (i, j) => (i === 3 && j === 4 ? nan : j < 6 ? 0.1 : 0.9))
const textured = grid(6, 8, (i, j) => (i * j) % 3)
const lostTextured = grid(6, 8, (i, j) => (i === 2 && j === 2 ? nan : (i * j) % 3))
const pictures = (value: number) =>
  asGenerated(
    imageData([grid(8, 8, (i, j) => (i === 3 && j === 4 ? value : j < 4 ? 0.1 : 0.9))], { boxes: [[[4, 0, 8, 8]]] }),
  )
const blob = grid(20, 20, (i, j) => (i >= 12 && i < 16 && j >= 10 && j < 14 ? 1 : 0))
const lostBlob = grid(20, 20, (i, j) => (i === 8 && j === 9 ? nan : i >= 12 && i < 16 && j >= 10 && j < 14 ? 1 : 0))
const still = grid(2, 2, () => 0.2)
const moved = grid(2, 2, (i, j) => (i === 0 && j === 1 ? 0.9 : 0.2))
const lost = grid(2, 2, (i, j) => (i === 0 && j === 1 ? nan : 0.2))
const frames = [still, still, moved]
const lostFrames = [still, lost, moved]
const boxes = [
  [0, 0, 10, 10],
  [1, 1, 11, 11],
  [20, 20, 30, 30],
]
const scores = [0.9, 0.85, 0.7]
const curve = [
  [0, 0],
  [1, 0.1],
  [2, 0],
  [2, 2],
  [0, 2],
]
const edgeImage = grid(12, 12, (i, j) => (j === 5 || i === 8 ? 1 : 0))
const points = [
  [0, 0],
  [4, 0],
  [2, 1],
  [1, 3],
]
const seeds = [
  [0, 0],
  [11, 0],
] as [number, number][]
const boxFrames = [0, 1, 2, 3].map((t) => [[10 + 2 * t, 10, 30 + 2 * t, 30]])
const wave = (dx: number): number[][] => grid(24, 24, (i, j) => Math.sin((j - dx) / 3) * Math.cos(i / 4))
const waves = [wave(0), wave(0.5), wave(1)]
const contour = Array.from({ length: 12 }, (_, i) => {
  const a = (2 * Math.PI * i) / 12
  return [6 + 4 * Math.cos(a), 6 + 4 * Math.sin(a)]
})
const positives = [grid(2, 2, (_, j) => j), grid(2, 2, (i, j) => (j === 0 ? 0.1 * (1 - i) : 0.9 + 0.1 * i))]
const negatives = [grid(2, 2, (_, j) => 1 - j), grid(2, 2, (i, j) => [0.5, 0.5, 0.4, 0.6][2 * i + j] as number)]

const K = [
  [200, 0, 0],
  [0, 200, 0],
  [0, 0, 1],
]
const cloud = Array.from({ length: 12 }, (_, i) => [(i % 4) - 1.5, Math.floor(i / 4) - 1, 5 + (i % 3)])
const poses = [
  { rvec: [0, 0, 0], tvec: [0, 0, 0] },
  { rvec: [0, 0.1, 0], tvec: [-1, 0, 0] },
  { rvec: [0.05, -0.1, 0], tvec: [0.5, 0.2, 0.1] },
] as never[]
const observations = poses.map((p) => vision.projectPoints(cloud, p, K))
const scene = {
  poses: poses as never,
  points: cloud.map(([a, b, c]) => [(a as number) + 0.1, (b as number) - 0.1, (c as number) + 0.2]),
  observations,
}
const lostScene = { ...scene, points: scene.points.map((p, i) => (i === 0 ? [nan, 0, 5] : p)) }
const board = Array.from({ length: 20 }, (_, i) => [i % 5, Math.floor(i / 5), 0])
const views = [
  { rvec: [0.2, 0.1, 0], tvec: [-2, -1.5, 8] },
  { rvec: [-0.1, 0.3, 0.1], tvec: [-2, -2, 9] },
  { rvec: [0.3, -0.2, 0.2], tvec: [-1.5, -1, 7] },
] as never[]
const boards = views.map(() => board)
const seen = views.map((v) => vision.projectPoints(board, v, K))
const view = (i: number) => vision.projectPoints(cloud, poses[i] as never, K)
const [left, right] = [view(0), view(1)]

const lines = vision.houghLineAlgorithm(edgeImage)
const votes = fromStorage(
  runAlgorithm(lines.algorithm, { maxSteps: 200 }).state.accumulator,
  [...lines.geometry.shape],
  'float64',
)

/**
 * The rows.
 *
 * @returns One case per method and configuration.
 */
export const cases: readonly ObservableCase[] = [
  simulationCase('runningAverageAlgorithm', () => vision.runningAverageAlgorithm(frames), {
    failure: failureFixture(() => vision.runningAverageAlgorithm(lostFrames)),
  }),
  simulationCase('mixtureBackgroundAlgorithm', () => vision.mixtureBackgroundAlgorithm(frames), {
    failure: failureFixture(() => vision.mixtureBackgroundAlgorithm(lostFrames)),
  }),
  simulationCase('softNmsAlgorithm', () => vision.softNmsAlgorithm(boxes, scores), {
    failure: failureFixture(() => vision.softNmsAlgorithm(boxes, [0.9, nan, 0.7])),
  }),
  solverCase('calibrationAlgorithm', () => vision.calibrationAlgorithm(boards, seen, { fixK3: true })),
  simulationCase('floodFillAlgorithm', () => vision.floodFillAlgorithm(textured, [0, 0], 0.5)),
  simulationCase('approxPolyDPAlgorithm', () => vision.approxPolyDPAlgorithm(curve, 0.5, true), {
    failure: failureFixture(() => vision.approxPolyDPAlgorithm([...curve, [nan, 1]], 0.5, true)),
  }),
  simulationCase('anisotropicDiffusionAlgorithm', () => vision.anisotropicDiffusionAlgorithm(halves), {
    steps: 5,
    failure: failureFixture(() => vision.anisotropicDiffusionAlgorithm(lostHalves)),
  }),
  simulationCase('inpaintAlgorithm', () => vision.inpaintAlgorithm([[0, 9, 2]], [[0, 1, 0]]), {
    steps: 50,
    failure: failureFixture(() => vision.inpaintAlgorithm([[nan, 9, 2]], [[0, 1, 0]])),
  }),
  simulationCase('cannyAlgorithm', () => vision.cannyAlgorithm(halves), {
    steps: 50,
    failure: failureFixture(() => vision.cannyAlgorithm(lostHalves)),
  }),
  simulationCase('houghLineAlgorithm', () => vision.houghLineAlgorithm(edgeImage).algorithm, { steps: 200 }),
  simulationCase('houghPeaksAlgorithm', () => vision.houghPeaksAlgorithm(votes, lines.geometry)),
  simulationCase('minEnclosingCircleAlgorithm', () => vision.minEnclosingCircleAlgorithm(points), {
    failure: failureFixture(() => vision.minEnclosingCircleAlgorithm([...points, [nan, 1]])),
  }),
  solverCase('grabCutAlgorithm', () => vision.grabCutAlgorithm(halves, [2, 2, 8, 8]), {
    steps: 5,
    failure: failureFixture(() => vision.grabCutAlgorithm(lostHalves, [2, 2, 8, 8])),
  }),
  simulationCase('adaBoostAlgorithm', () => vision.adaBoostAlgorithm(positives, negatives), { steps: 3 }),
  simulationCase('seamCarveAlgorithm', () => vision.seamCarveAlgorithm(textured, [5, 6]), {
    failure: failureFixture(() => vision.seamCarveAlgorithm(lostTextured, [5, 6])),
  }),
  simulationCase('slicAlgorithm', () => vision.slicAlgorithm(halves, { nSegments: 4 }), {
    steps: 5,
    failure: failureFixture(() => vision.slicAlgorithm(lostHalves, { nSegments: 4 })),
  }),
  simulationCase('regionGrowingAlgorithm', () => vision.regionGrowingAlgorithm(halves, seeds), {
    steps: 2000,
    failure: failureFixture(() => vision.regionGrowingAlgorithm(lostHalves, seeds)),
  }),
  simulationCase(
    'meanShiftSegmentationAlgorithm',
    () => vision.meanShiftSegmentationAlgorithm(halves, { spatialRadius: 2 }),
    {
      steps: 20,
      failure: failureFixture(() => vision.meanShiftSegmentationAlgorithm(lostHalves, { spatialRadius: 2 })),
    },
  ),
  simulationCase('essentialRansacAlgorithm', () => vision.essentialRansacAlgorithm(left, right, K), {
    randomSteps: true,
    steps: 30,
  }),
  solverCase('bundleAdjustmentAlgorithm', () => vision.bundleAdjustmentAlgorithm(scene, K), {
    failure: failureFixture(() => vision.bundleAdjustmentAlgorithm(lostScene, K)),
  }),
  solverCase('activeContourAlgorithm', () => vision.activeContourAlgorithm(halves, contour), {
    skip: { 'R3.objective': 'the contour is moved by a semi-implicit step: its energy is not computed' },
    failure: failureFixture(() => vision.activeContourAlgorithm(lostHalves, contour)),
  }),
  simulationCase('sortAlgorithm', () => vision.sortAlgorithm(boxFrames), { steps: 4 }),
  solverCase('meanShiftAlgorithm', () => vision.meanShiftAlgorithm(blob, [6, 8, 6, 6]), {
    failure: failureFixture(() => vision.meanShiftAlgorithm(lostBlob, [6, 8, 6, 6])),
  }),
  solverCase('camShiftAlgorithm', () => vision.camShiftAlgorithm(blob, [6, 8, 6, 6]), {
    failure: failureFixture(() => vision.camShiftAlgorithm(lostBlob, [6, 8, 6, 6])),
  }),
  simulationCase('kltAlgorithm', () => vision.kltAlgorithm(waves, [[12, 12]]), {
    failure: failureFixture(() => vision.kltAlgorithm([wave(0), grid(24, 24, () => nan)], [[12, 12]])),
  }),
  simulationCase('randAugmentAlgorithm', () => vision.randAugmentAlgorithm(pictures(0.5), { key: key(0) }), {
    failure: failureFixture(() => vision.randAugmentAlgorithm(pictures(nan), { key: key(0) })),
  }),
  simulationCase('stitchAlgorithm', () => vision.stitchAlgorithm(vision.cutTiles(halves, { size: 8, overlap: 4 })), {
    failure: failureFixture(() => vision.stitchAlgorithm(vision.cutTiles(lostHalves, { size: 8, overlap: 4 }))),
  }),
  pathCase('stitchTiles', (tracer, policy) => {
    const cut = vision.cutTiles(halves, { size: 8, overlap: 4 })
    return vision.stitchTiles(cut.tiles, cut.offsets, cut.size, { tracer, policy })
  }),
  pathCase('withRandAugment', (tracer, policy) =>
    vision.withRandAugment(pictures(0.5), { key: key(0), tracer, policy }),
  ),
  pathCase('subtractBackground', (tracer, policy) => vision.subtractBackground(frames, { tracer, policy })),
  pathCase('softNms', (tracer, policy) => vision.softNms(boxes, scores, { tracer, policy })),
  pathCase('floodFill', (tracer, policy) => vision.floodFill(textured, [0, 0], 0.5, { tracer, policy })),
  pathCase('approxPolyDP', (tracer, policy) => vision.approxPolyDP(curve, 0.5, true, { tracer, policy })),
  pathCase('anisotropicDiffusion', (tracer, policy) =>
    vision.anisotropicDiffusion(halves, { steps: 3, tracer, policy }),
  ),
  pathCase('inpaint', (tracer, policy) => vision.inpaint([[0, 9, 2]], [[0, 1, 0]], { tracer, policy })),
  pathCase('houghLinePeaks', (tracer, policy) => vision.houghLinePeaks(votes, lines.geometry, { tracer, policy })),
  pathCase('minEnclosingCircle', (tracer, policy) => vision.minEnclosingCircle(points, { tracer, policy })),
  pathCase('grabCut', (tracer, policy) => vision.grabCut(halves, [2, 2, 8, 8], { iterations: 2, tracer, policy })),
  pathCase('trainCascade', (tracer, policy) => vision.trainCascade(positives, negatives, { tracer, policy })),
  pathCase('seamCarve', (tracer, policy) => vision.seamCarve(textured, [5, 6], { tracer, policy })),
  pathCase('slic', (tracer, policy) => vision.slic(halves, { nSegments: 4, tracer, policy })),
  pathCase('regionGrowing', (tracer, policy) => vision.regionGrowing(halves, seeds, { tracer, policy })),
  pathCase('kmeansQuantise', (tracer, policy) => vision.kmeansQuantise(halves, 2, { key: key(0), tracer, policy })),
  pathCase('activeContour', (tracer, policy) => vision.activeContour(halves, contour, { tracer, policy })),
  pathCase('sortTrack', (tracer, policy) => vision.sortTrack(boxFrames, { tracer, policy })),
  pathCase('meanShift', (tracer, policy) => vision.meanShift(blob, [6, 8, 6, 6], { tracer, policy })),
  pathCase('camShift', (tracer, policy) => vision.camShift(blob, [6, 8, 6, 6], { tracer, policy })),
  pathCase('calibrateCamera', (tracer, policy) => vision.calibrateCamera(boards, seen, { tracer, policy } as never)),
]

/** Indexed algorithms and estimators of the area that no row covers, each with the reason. */
export const notCovered: Readonly<Record<string, string>> = {
  patchExtractor: 'a transform held to its typed channels by lib/vision/channels.test.ts',
}
