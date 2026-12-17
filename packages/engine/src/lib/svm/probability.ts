/**
 * Class probabilities from one-versus-one machines: the coupling of the pairwise probabilities into one distribution
 * over the classes (Wu, Lin and Weng's second method, libsvm's, and Hastie and Tibshirani's). The functions live in
 * `learn`, whose `oneVsOne` uses them too, and are offered here beside the machines that need them.
 */

export { hastieTibshiraniCoupling, pairwiseCoupling } from '../learn/coupling.ts'
