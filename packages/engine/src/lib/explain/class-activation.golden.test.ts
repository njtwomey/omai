import { learnGolden, num } from '../../testing/learn.ts'
import { conv2d, relu } from '../nn/index.ts'
import { add, matmul, reshape, type Tensor, type Value } from '../tensor/index.ts'
import { classActivationMap, gradCam } from './gradients.ts'

learnGolden(
  'Class activation maps: Grad-CAM++ against torch derivatives of exp(score), and CAM',
  'explain/class_activation',
  {
    gradCamPlusPlus: ([cw, cb, w1, b1, w2, b2, images], p) => {
      const n = (images as Tensor).shape[0] ?? 0
      const head = (v: Value): Value =>
        relu(conv2d(reshape(v, [n, 1, 4, 4]), cw as Tensor, { bias: cb as Tensor, padding: 1 }))
      const tail = (a: Value): Value => {
        const hidden = relu(add(matmul(reshape(a, [n, 48]), w1 as Tensor), b1 as Tensor))
        return add(matmul(hidden, w2 as Tensor), b2 as Tensor)
      }
      const maps = gradCam(head, tail, images as Tensor, {
        target: num(p, 'target'),
        relu: p['relu'] === true,
        weighting: 'grad-cam++',
      })
      return { maps: maps.map((m) => m.flat()) }
    },
    classActivationMap: ([features, classWeights]) => ({
      map: classActivationMap(features as Tensor, classWeights as Tensor),
    }),
  },
)
