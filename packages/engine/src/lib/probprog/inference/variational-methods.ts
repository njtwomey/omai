/**
 * The variational inference methods, where the methods of the other families are: `sviMethod`, the methods of the other
 * estimators and guides (`traceGraphSviMethod`, `traceEnumSviMethod`, `stickingTheLandingMethod`, `renyiSviMethod`,
 * `structuredSviMethod`, `mixtureSviMethod`, `semiImplicitSviMethod`, `boostedSviMethod`, `svgdMethod`, `amortisedSviMethod`, and for discrete latents
 * `discreteSviMethod`, `vimcoSviMethod`, `relaxedSviMethod`, `straightThroughSviMethod`), natural-gradient SVI, SVI over a factor graph
 * (`graphSviMethod`), Pathfinder and Laplace, and the
 * table `sviExtraKinds` that `methodKinds` merges. The code is in `probprog/variational/methods`; this file keeps the import
 * path `omai-engine/probprog/inference` exporting what it always did.
 */

export * from '../variational/methods/laplace-method.ts'
export * from '../variational/methods/pathfinder-method.ts'
export * from '../variational/methods/svgd-method.ts'
export * from '../variational/methods/svi-boosted-method.ts'
export * from '../variational/methods/svi-collapsed-method.ts'
export * from '../variational/methods/svi-conjugate-verdict.ts'
export * from '../variational/methods/svi-deterministic-method.ts'
export * from '../variational/methods/svi-discrete-methods.ts'
export * from '../variational/methods/svi-divergence-methods.ts'
export * from '../variational/methods/svi-extra-methods.ts'
export * from '../variational/methods/svi-graph-method.ts'
export * from '../variational/methods/svi-guide-methods.ts'
export * from '../variational/methods/svi-kinds.ts'
export * from '../variational/methods/svi-method.ts'
export * from '../variational/methods/svi-natural-method.ts'
export * from '../variational/methods/svi-semi-implicit-method.ts'
