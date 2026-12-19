import { learnGolden, num, str } from '../../testing/learn.ts'
import type { Tensor } from '../tensor/index.ts'
import { prototypeClassifier } from './prototype-classifier.ts'

learnGolden('the prototype classifier against its definition (scipy cdist and softmax)', 'learn/prototype_classifier', {
  prototype: ([x, y, held, weights], p) => {
    const metric = str(p, 'metric') as 'sqeuclidean' | 'cosine'
    const f = prototypeClassifier({ metric, scale: num(p, 'scale') }).fit({
      x: x as Tensor,
      y: y as Tensor,
      ...(p['weighted'] === true ? { weights: weights as Tensor } : {}),
    })
    return {
      prototypes: f.params.prototypes,
      proba: f.predictProba(held as Tensor),
      decision: f.decisionFunction(held as Tensor),
      predict: f.predict(held as Tensor),
    }
  },
})
