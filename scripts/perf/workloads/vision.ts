/**
 * The vision workloads: non-maximum suppression, a Gaussian blur, a median filter, stereo block matching, non-local means denoising,
 * brute-force descriptor matching and the geometric-scenes image generator. The images are drawn from keys in the workload.
 */
import type { Tensor } from '../../../packages/engine/src/lib/tensor/index.ts'
import type { Use, Workload } from './types.ts'
import { repeat } from './util.ts'

const g = 'vision'

/** A textured image of h rows and w columns: a smooth pattern in both directions plus noise. */
async function texture(use: Use, h: number, w: number, noise: number, seed: number): Promise<Tensor> {
  const { add, arange, cos, mul, reshape, sin } = await use('tensor')
  const { key, normal } = await use('random')
  const ix = reshape(arange(w), [1, w])
  const iy = reshape(arange(h), [h, 1])
  const pattern = add(mul(sin(mul(ix, 0.37)), cos(mul(iy, 0.23))), sin(add(mul(ix, 0.11), mul(iy, 0.05))))
  return add(pattern, normal(key(seed), [h, w], { scale: noise })) as Tensor
}

const runningSums = 'window sums by running sums with a bounded drift (last bits)'

export const visionWorkloads: readonly Workload[] = [
  {
    id: 'vision/nms-4000',
    group: g,
    title: 'nms of 4,000 boxes at an IoU threshold of 0.5',
    setup: async (use) => {
      const { nms } = await use('vision')
      const { add, mul, stack } = await use('tensor')
      const { key, uniform } = await use('random')
      const x0 = mul(uniform(key(1), [4000]), 600)
      const y0 = mul(uniform(key(2), [4000]), 600)
      const w = add(mul(uniform(key(3), [4000]), 80), 20)
      const h = add(mul(uniform(key(4), [4000]), 80), 20)
      const boxes = stack([x0, y0, add(x0, w), add(y0, h)], 1)
      const scores = uniform(key(5), [4000])
      return () => nms(boxes, scores, 0.5)
    },
  },
  {
    id: 'vision/gaussian-blur-256',
    group: g,
    title: 'gaussianBlur of a 256 x 256 image with a 15 x 15 kernel and sigma 3, x 5',
    setup: async (use) => {
      const { gaussianBlur } = await use('vision')
      const image = await texture(use, 256, 256, 0.3, 1)
      return () => repeat(5, () => gaussianBlur(image, [15, 15], 3))
    },
  },
  {
    id: 'vision/median-filter-5x5',
    group: g,
    title: 'a 5 x 5 median filter of a 256 x 256 image, x 2',
    setup: async (use) => {
      const { image } = await use('signal')
      const x = await texture(use, 256, 256, 0.3, 1)
      return () => repeat(2, () => image.medianFilter(x, 5))
    },
  },
  {
    id: 'vision/block-matching-128',
    group: g,
    title: 'blockMatching on a 128 x 128 stereo pair (window 9, 16 disparities)',
    setup: async (use) => {
      const { blockMatching } = await use('vision')
      const { sliceAxis } = await use('tensor')
      const both = await texture(use, 128, 136, 0.05, 1)
      const left = sliceAxis(both, 1, 0, 128)
      const right = sliceAxis(both, 1, 4, 132)
      return () => blockMatching(left, right, { numDisparities: 16, blockSize: 9 })
    },
    changes: runningSums,
  },
  {
    id: 'vision/non-local-means-128',
    group: g,
    title: 'nonLocalMeans of a 128 x 128 image (patch 7, search radius 6, h 0.3)',
    setup: async (use) => {
      const { nonLocalMeans } = await use('vision')
      const image = await texture(use, 128, 128, 0.3, 1)
      return () => nonLocalMeans(image, { patchSize: 7, searchRadius: 6, h: 0.3 })
    },
    changes: 'patch distances by running sums (last bits, about 1e-12 relative at most)',
  },
  {
    id: 'vision/knn-match-800',
    group: g,
    title: 'knnMatch of 800 descriptors of 128 entries against 800, 2 neighbours each',
    setup: async (use) => {
      const { knnMatch } = await use('vision')
      const { key, normal } = await use('random')
      const query = normal(key(1), [800, 128])
      const train = normal(key(2), [800, 128])
      return () => knnMatch(query, train, 2)
    },
  },
  {
    id: 'vision/geometric-scenes-500',
    group: g,
    title: 'the geometricScenes generator: 500 images of 64 x 64 with their edge maps and corners',
    setup: async (use) => {
      const { generate } = await use('data')
      const { geometricScenes } = await use('datasets')
      return () => {
        const r = generate(geometricScenes, { knobs: { n: 500 } })
        return { data: r.data, truth: r.truth }
      }
    },
  },
]
