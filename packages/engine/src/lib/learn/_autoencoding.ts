/** What the autoencoders (`autoencoder.ts`, `vae.ts`) say alike: the reconstruction error of rows. */

import { asTensor, item, mean, square, sub, type Tensor, type TensorLike } from '../tensor/index.ts'

/** The mean squared reconstruction error of the rows of `x`, over every entry. */
export const errorOf = (x: TensorLike, rebuilt: TensorLike): number =>
  item(mean(square(sub(asTensor(x), asTensor(rebuilt)))))

/** The mean squared reconstruction error of each row `[m]`: large for a row unlike those fitted. */
export const rowErrors = (x: TensorLike, rebuilt: TensorLike): Tensor<'float64'> =>
  mean(square(sub(asTensor(x), asTensor(rebuilt))), 1) as Tensor<'float64'>
