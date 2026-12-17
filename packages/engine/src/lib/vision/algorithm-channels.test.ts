import { algorithmRow, describeAlgorithmChannels } from '../../testing/algorithm-channels.ts'
import { fromStorage, sub, tensor } from '../tensor/index.ts'
import { runAlgorithm } from '../trace/index.ts'
import { backgroundChannels } from './background.ts'
import { softNmsChannels } from './boxes.ts'
import { calibrationChannels } from './calibration.ts'
import { floodFillChannels } from './components.ts'
import { approxPolyDPChannels } from './contours.ts'
import { anisotropicDiffusionChannels, inpaintChannels } from './denoise.ts'
import { cannyChannels, houghPeaksChannels } from './edges.ts'
import { minEnclosingCircleChannels } from './fitting.ts'
import { grabCutChannels } from './grabcut.ts'
import { adaBoostChannels } from './haar.ts'
import * as vision from './index.ts'
import { steppedRefinementChannels } from './refinement.ts'
import { seamCarveChannels } from './seams.ts'
import { meanShiftSegmentationChannels, regionGrowingChannels, slicChannels } from './segmentation.ts'
import { bundleAdjustmentChannels, essentialRansacChannels } from './sfm.ts'
import { activeContourChannels } from './snakes.ts'
import { camShiftChannels, kltChannels, meanShiftChannels, sortChannels } from './tracking.ts'

const grid = (rows: number, cols: number, f: (i: number, j: number) => number): number[][] =>
  Array.from({ length: rows }, (_, i) => Array.from({ length: cols }, (_, j) => f(i, j)))
const halves = grid(12, 12, (_, j) => (j < 6 ? 0.1 : 0.9))
const textured = grid(6, 8, (i, j) => (i * j) % 3)
const blob = grid(20, 20, (i, j) => (i >= 12 && i < 16 && j >= 10 && j < 14 ? 1 : 0))
const still = grid(2, 2, () => 0.2)
const moved = grid(2, 2, (i, j) => (i === 0 && j === 1 ? 0.9 : 0.2))
const frames = [still, still, moved]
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

describeAlgorithmChannels([
  algorithmRow(() => vision.runningAverageAlgorithm(frames), backgroundChannels, 30),
  algorithmRow(() => vision.mixtureBackgroundAlgorithm(frames), backgroundChannels, 30),
  algorithmRow(() => vision.softNmsAlgorithm(boxes, scores), softNmsChannels, 30),
  algorithmRow(() => vision.calibrationAlgorithm(boards, seen, { fixK3: true }), calibrationChannels, 30),
  algorithmRow(() => vision.floodFillAlgorithm(textured, [0, 0], 0.5), floodFillChannels, 30),
  algorithmRow(() => vision.approxPolyDPAlgorithm(curve, 0.5, true), approxPolyDPChannels, 30),
  algorithmRow(() => vision.anisotropicDiffusionAlgorithm(halves), anisotropicDiffusionChannels, 5),
  algorithmRow(() => vision.inpaintAlgorithm([[0, 9, 2]], [[0, 1, 0]]), inpaintChannels, 50),
  algorithmRow(() => vision.cannyAlgorithm(halves), cannyChannels, 50),
  algorithmRow(() => vision.houghPeaksAlgorithm(votes, lines.geometry), houghPeaksChannels, 30),
  algorithmRow(() => vision.minEnclosingCircleAlgorithm(points), minEnclosingCircleChannels, 30),
  algorithmRow(() => vision.grabCutAlgorithm(halves, [2, 2, 8, 8]), grabCutChannels, 5),
  algorithmRow(() => vision.adaBoostAlgorithm(positives, negatives), adaBoostChannels, 3),
  algorithmRow(
    () =>
      vision.steppedRefinement(
        'point',
        {},
        (p) => sub(p, tensor([1, 2])),
        [0, 0],
        (x) => Array.from(x),
        10,
      ),
    steppedRefinementChannels,
    10,
  ),
  algorithmRow(() => vision.seamCarveAlgorithm(textured, [5, 6]), seamCarveChannels, 30),
  algorithmRow(() => vision.slicAlgorithm(halves, { nSegments: 4 }), slicChannels, 5),
  algorithmRow(() => vision.regionGrowingAlgorithm(halves, seeds), regionGrowingChannels, 60),
  algorithmRow(
    () => vision.meanShiftSegmentationAlgorithm(halves, { spatialRadius: 2 }),
    meanShiftSegmentationChannels,
    20,
  ),
  algorithmRow(() => vision.essentialRansacAlgorithm(left, right, K), essentialRansacChannels, 30),
  algorithmRow(() => vision.bundleAdjustmentAlgorithm(scene, K), bundleAdjustmentChannels, 30),
  algorithmRow(() => vision.activeContourAlgorithm(halves, contour), activeContourChannels, 30),
  algorithmRow(() => vision.sortAlgorithm(boxFrames), sortChannels, 4),
  algorithmRow(() => vision.meanShiftAlgorithm(blob, [6, 8, 6, 6]), meanShiftChannels, 30),
  algorithmRow(() => vision.camShiftAlgorithm(blob, [6, 8, 6, 6]), camShiftChannels, 30),
  algorithmRow(() => vision.kltAlgorithm(waves, [[12, 12]]), kltChannels, 30),
])
