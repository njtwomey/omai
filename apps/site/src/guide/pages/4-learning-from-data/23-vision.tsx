import { generate } from 'omai-engine/data'
import { shapes } from 'omai-engine/datasets'
import { key } from 'omai-engine/random'
import { reshape, toArray } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'
import { cannyAlgorithm } from 'omai-engine/vision'
import { cartesian, heatmap, points } from 'omai-render/charts'
import { figure as sized } from 'omai-render/figure'
import type { ColourMode } from 'omai-render/theme'
import type { GuidePage } from '../../page.ts' // hide

export const recipe: GuidePage = {
  title: 'Vision',
  lede: 'Images as tensors: filters, edges, features, geometry and tracking.',
  body: [
    'An image is a tensor of shape [height, width] or [height, width, channels]. `omai-engine/vision` works on them: colour conversions, blurs and denoising, edges, contours and connected components, morphology, features and matching, camera geometry and calibration, structure from motion, background models and tracking. The networks that classify or segment images are in `omai-engine/networks`.',
    'Many of these are algorithms with steps, so their stages can be watched. The Canny detector smooths the image, takes the gradient, keeps the local maxima across each edge, splits them by two thresholds, then grows the strong edges into the weak ones, one round per step.',
    'Below, Canny runs on a 48 by 48 image of a shape from the `shapes` dataset.',
  ],
  reading: [
    'The heat map is the image; the dots are the pixels Canny marks as edges. They trace the outline one pixel wide, because non-maximum suppression keeps only the peak of the gradient across the edge.',
  ],
  api: ['vision'],
  examples: ['vision/canny'],
  next: [
    "Switch on the algorithm's channels and draw the edge map after each hysteresis round.",
    'Add noise to the image (`noise: 0.3`) and raise the smoothing.',
    'Find the outline as a polygon with `findContours` and `approxPolyDP`.',
  ],
}

// region
export function figure(mode: ColourMode) {
  const { data } = generate(shapes, { knobs: { n: 1, size: 48 }, key: key(1) })
  // The one image, as a [48, 48] grey tensor.
  const image = reshape(data.images, [48, 48])
  // Run Canny to the end and read its last edge map.
  const run = runAlgorithm(cannyAlgorithm(image), { maxSteps: 50 })
  const edges = toArray(run.state.image) as number[][]
  // The coordinates of the edge pixels (row 0 at the top).
  const pixels = edges.flatMap((row, i) => row.flatMap((v, j) => (v > 0 ? [[j, 47 - i]] : [])))
  const picture = toArray(image) as number[][]
  const shown = heatmap([...picture].reverse(), { mode, ramp: 'greys', label: 'brightness' })
  const marks = points([{ x: pixels, name: 'edge pixels', colour: 'tab1', size: 4 }], { mode })
  return cartesian([shown, marks], {
    mode,
    figure: sized({ width: 520, height: 440, mode }),
    x: { label: 'column', limits: [0, 47] },
    y: { label: 'row', limits: [0, 47] },
  })
}
// endregion
