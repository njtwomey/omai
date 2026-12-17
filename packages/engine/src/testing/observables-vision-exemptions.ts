/**
 * The exemptions of the observability test of vision: the cases that fail a rule today, by rule and part, and the floors of the
 * metadata ratchet. Generated, never written by hand: the test removes what has been fixed and raises the floors when it is
 * run with OMAI_OBSERVABLES=shrink, and writes the first list with OMAI_OBSERVABLES=day-one (docs/observability/README.md).
 */

import type { ObservableExemptions } from '../lib/trace/index.ts'

/** A case is listed under a rule while it fails it; the test says to remove it once it passes. */
export const exemptions: ObservableExemptions = {
  rules: [],
  floors: [
    ['runningAverageAlgorithm', 0, 0, 0, 0],
    ['mixtureBackgroundAlgorithm', 0, 0, 0, 0],
    ['softNmsAlgorithm', 1, 0, 0, 0],
    ['calibrationAlgorithm', 5, 0, 2, 0],
    ['floodFillAlgorithm', 0, 0, 0, 0],
    ['approxPolyDPAlgorithm', 0, 0, 0, 0],
    ['anisotropicDiffusionAlgorithm', 1, 0, 0, 0],
    ['inpaintAlgorithm', 1, 0, 0, 0],
    ['cannyAlgorithm', 0, 0, 2, 0],
    ['houghLineAlgorithm', 2, 0, 2, 0],
    ['houghPeaksAlgorithm', 1, 0, 0, 0],
    ['minEnclosingCircleAlgorithm', 0, 0, 1, 0],
    ['grabCutAlgorithm', 2, 0, 1, 0],
    ['adaBoostAlgorithm', 2, 0, 0, 0],
    ['seamCarveAlgorithm', 2, 0, 1, 0],
    ['slicAlgorithm', 1, 0, 1, 0],
    ['regionGrowingAlgorithm', 1, 0, 0, 0],
    ['meanShiftSegmentationAlgorithm', 3, 0, 3, 0],
    ['essentialRansacAlgorithm', 1, 0, 2, 0],
    ['bundleAdjustmentAlgorithm', 5, 0, 2, 0],
    ['activeContourAlgorithm', 1, 0, 1, 0],
    ['sortAlgorithm', 0, 0, 0, 0],
    ['meanShiftAlgorithm', 2, 0, 1, 0],
    ['camShiftAlgorithm', 2, 0, 2, 0],
    ['kltAlgorithm', 0, 0, 1, 0],
    ['randAugmentAlgorithm', 0, 0, 3, 0],
    ['stitchAlgorithm', 0, 0, 3, 0],
    ['stitchTiles', 0, 0, 3, 0],
    ['withRandAugment', 0, 0, 3, 0],
    ['subtractBackground', 0, 0, 0, 0],
    ['softNms', 1, 0, 0, 0],
    ['floodFill', 0, 0, 0, 0],
    ['approxPolyDP', 0, 0, 0, 0],
    ['anisotropicDiffusion', 1, 0, 0, 0],
    ['inpaint', 1, 0, 0, 0],
    ['houghLinePeaks', 1, 0, 0, 0],
    ['minEnclosingCircle', 0, 0, 1, 0],
    ['grabCut', 2, 0, 1, 0],
    ['trainCascade', 2, 0, 0, 0],
    ['seamCarve', 2, 0, 1, 0],
    ['slic', 1, 0, 1, 0],
    ['regionGrowing', 1, 0, 0, 0],
    ['kmeansQuantise', 1, 0, 2, 0],
    ['activeContour', 1, 0, 1, 0],
    ['sortTrack', 0, 0, 0, 0],
    ['meanShift', 2, 0, 1, 0],
    ['camShift', 2, 0, 2, 0],
    ['calibrateCamera', 3, 0, 2, 0],
  ],
}
