import { learnGolden, num } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { type AugmentOp, augmentMovedImage } from './random-augment.ts'

learnGolden('augmentation operations against torchvision and scipy', 'vision/augment', {
  augment: ([x], p) => ({ image: augmentMovedImage(x as Tensor, p['op'] as AugmentOp, num(p, 'value')) }),
})
