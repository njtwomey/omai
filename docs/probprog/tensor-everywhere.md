# Tensor everywhere: what was widened, what stays native for speed

The rule (CLAUDE.md, "No hand-built arrays"): numeric data is made and transformed with the tensor library, and an API
that forces a `number[]` where a tensor is the input is widened to take tensors. Some native-array code was kept on purpose
for speed: the grid and quadrature kernels of message passing (the study above this note, `ep-perf-tensor-study.md`) and
the blas kernels in `numerics/linalg/blas.ts`. This note records the first pass of the rule over the whole engine
(2026-12-19, branch `agent-tn1-tensors`): the ratchet, the public signatures widened, and what was kept native for speed,
with the timings that decided it.

## 1. The ratchet

`scripts/array-ratchet.ts` (in `make lint`) counts the hand-built arrays of each engine domain (`new Array`, `.fill(`,
`Array.from({ length`, and typed arrays made with `new`, `.from` or `.of`; strings and comments excluded) and fails when a
domain is over its baseline in `scripts/array-ratchet.json`. `make array-ratchet` lowers the baseline after a conversion
and refuses to raise it. The baseline at the start of the pass was 14,523 occurrences in 72 domains.

## 2. Public signatures widened to tensors

An exported function whose parameter was exactly a native vector (`readonly number[]`, `number[]`, `ArrayLike<number>`) or
a native matrix (`readonly (readonly number[])[]`, `number[][]`) now takes a `TensorLike`. The body reads it once at the
top, with `toVector` (already in `tensor`) or `toMatrix` (new, beside it), and the loops below are unchanged:

```ts
// before
export function quantileThreshold(scores: readonly number[], q: number = 0.9): number
// after
export function quantileThreshold(scores: TensorLike, q: number = 0.9): number {
  const scoresFlat = toVector(scores, 'quantileThreshold')
  ...
}
```

Every caller that passed a list still compiles and gets the same answer: `toVector` returns a flat list of numbers as it
is, without a copy, and `toMatrix` returns a list of rows of numbers as it is (ragged rows included); a tensor or a typed
array is read into plain numbers once. The one caller-visible narrowing: `ArrayLike<number>` admitted any array-like
object; a `TensorLike` admits lists, tensors and the four typed arrays of the library. No caller in the repository
passed anything else (tsc of engine, render, meta, site, pocs and the examples is clean).

649 functions, 843 parameters, in 52 domains. Return types are unchanged (a
`number[]` return is still a `number[]`); changing returns breaks callers and is a later step.

| domain | functions | the functions |
| --- | ---: | --- |
| learn | 42 | `adaptiveConformalAlgorithm`, `adaptiveConformalInference`, `adjustPriors`, `backwardCorrectedLoss`, `biasVarianceZeroOne`, `calibratedStacking`, `cascadeClickProbabilities`, `dbnClickProbabilities`, `densityWeightedUncertainty`, `exponentialMechanism`, `exponentialProbabilities`, `forwardCorrectedLoss`, `gaussianGibbsRisk`, `gaussianKl`, `generalisedZeroShot`, `groupAggregates`, `knockoffThreshold`, `ladderAlgorithm`, `lagFeatures`, `lassoDegreesOfFreedom`, `lassoPolyhedron`, `marginBound`, `meanOperator`, `mondrianConformalRegressor`, `ncaValueAndGradient`, `oneStandardErrorRule`, `pavaAlgorithm`, `pitHistogram`, `poolAdjacentViolators`, `positionBasedClickProbabilities`, `predefinedSplit`, `quantileCalibration`, `quantileCalibrationCurve`, `randomisedResponse`, `randomisedResponseEstimate`, `rdpToDp`, `recalibratedQuantiles`, `selectSynthesised`, `shrunkenCentroidPath`, `smallLossSelection`, `subsampledGaussianRdp`, `weightedConformalQuantile` |
| information | 39 | `arithmeticDecode`, `arithmeticDecoderAlgorithm`, `arithmeticEncode`, `arithmeticEncoderAlgorithm`, `beliefPropagationAlgorithm`, `bottleneckCurveAlgorithm`, `bscLlr`, `convolutionalCode`, `convolutionalEncode`, `eliasDecode`, `eliasEncode`, `golombDecode`, `golombEncode`, `histogramMdl`, `ldpcDecode`, `ldpcEncode`, `linearEncode`, `lzwDecode`, `markovSource`, `parityEncode`, `parityValid`, `polynomialMdl`, `prefixDecode`, `prefixEncode`, `prefixEncoderAlgorithm`, `rangeDecode`, `rangeDecoderAlgorithm`, `rangeEncode`, `rangeEncoderAlgorithm`, `rateDistortionCurve`, `reverseWaterFilling`, `rsDecode`, `rsDecodeAlgorithm`, `rsEncode`, `syndrome`, `syndromeDecode`, `viterbiAlgorithm`, `viterbiDecode`, `waterFilling` |
| fairness | 35 | `adversarialDebiasing`, `adversarialDebiasingAlgorithm`, `boundedGroupLoss`, `calibratedEqualisedOdds`, `calibratedEqualisedOddsDecisions`, `consistency`, `distributionParity`, `equalOpportunityInDistribution`, `fairConstrainedLogistic`, `fairRepresentationAlgorithm`, `fairRepresentationMemberships`, `fairRepresentationProblem`, `fairTopK`, `fairnessThroughAwareness`, `gerryFairAlgorithm`, `gerryFairClassifier`, `impossibilityAt`, `labelShiftSweep`, `learnFairRepresentation`, `linearProbabilities`, `lipschitzFairness`, `massageLabels`, `metaFairClassifier`, `optimiseThresholds`, `optimisedLabelMapping`, `preferentialSample`, `prejudiceRemover`, `proxyScores`, `regressionGaps`, `rejectOptionClassification`, `repairFeatures`, `reweighingWeights`, `richSubgroupAudit`, `thresholdDecisions`, `thresholdFrontier` |
| dynamics | 33 | `applyDirichlet`, `assemble1d`, `binarySegmentation`, `binarySegmentationAlgorithm`, `bocpd`, `bocpdAlgorithm`, `boundaryLocus`, `boxCountingDimension`, `boxCountingDimensionOfMask`, `compareGradientMethods`, `correlationDimension`, `curl2d`, `delayEmbedding`, `detectPeriod`, `directCollocation`, `embeddedPair`, `energyDrift`, `forwardSensitivities`, `interspikeIntervals`, `largestLyapunovExponent`, `lobeSwitches`, `nBodyHamiltonian`, `odeint`, `orderParameter`, `pelt`, `peltAlgorithm`, `restrictedThreeBodyAlgorithm`, `rewriteOnce`, `riccatiOde`, `rlsUpdate`, `sandpileAdd`, `stabilise`, `unscentedTransform` |
| signal | 29 | `absoluteThreshold`, `alias`, `beatTrackFromEnvelope`, `chainOrder`, `cwt`, `epicycleJoints`, `falseAlarmLevel`, `falseAlarmProbability`, `firwin2`, `gaborBank`, `gammatoneBank`, `generalCosine`, `houghCircle`, `houghLine`, `nextDotProduct`, `onsetDetectFromEnvelope`, `partialSum`, `peakPick`, `peakProminences`, `peakWidths`, `remez`, `rocEnergyDetector`, `rocKnownSignal`, `saxMindist`, `spreadingFunction`, `tempo`, `tempogram`, `zNormalizedDistanceProfile`, `zeroOrderHoldResponse` |
| explain | 27 | `attributionGraph`, `attributionPatching`, `causalTrace`, `centredIce`, `completenessGap`, `controlTask`, `dictionaryRecovery`, `directLogitAttribution`, `directionalDerivatives`, `expandGroups`, `headReadouts`, `hierarchyFromLinkage`, `iceDerivative`, `interpolateMap`, `linearRecourse`, `linearShap`, `localisation`, `logShapley`, `logitLens`, `maskGroups`, `maskedPredictor`, `partialDependence`, `pathPatching`, `representerValues`, `scorecard`, `shapleyAccumulate`, `trustScores` |
| rl | 27 | `actionSuccessorFeatures`, `boltzmann`, `boltzmannProbabilities`, `ensemblePredict`, `episodeCurve`, `epsilonGreedy`, `epsilonGreedyProbabilities`, `evaluateNonStationaryPolicy`, `gae`, `gpi`, `greedyPolicy`, `laiRobbinsBound`, `lambdaReturns`, `nStepReturns`, `nestedTable`, `normalizeScores`, `performanceProfile`, `pointBasedValueIteration`, `pointBasedValueIterationAlgorithm`, `prioritizedUpdate`, `retrace`, `retraceTraces`, `solveConstrainedMdp`, `successorFeatures`, `tdErrors`, `updateRunningMeanStd`, `vtrace` |
| foundations | 23 | `bayesRule`, `bezierDerivative`, `bezierElevate`, `bezierSplit`, `chineseRemainder`, `classifyCriticalPoint`, `convergents`, `cumulativeArcLength`, `deCasteljau`, `fundamentalTheorem`, `lagrangeMultipliers`, `lineThrough`, `linearRecurrence`, `millerRabin`, `multinomialExact`, `partialSums`, `planeThrough`, `probabilitySpace`, `quadraticApproximation`, `quatToAxisAngle`, `rationalSeries`, `recurrenceGeneratingFunction`, `seriesProduct` |
| nn | 21 | `certifiedAccuracy`, `edgeSoftmax`, `entropyOfLogits`, `flops`, `generationAlgorithm`, `headFamily`, `layerCost`, `layerTable`, `linearSmoothedRadius`, `memoryEstimate`, `networkCost`, `nextTokenLogits`, `onlineSoftmaxInit`, `perplexity`, `rankSymbolic`, `rgcnConv`, `robustAccuracy`, `sequenceLogProb`, `sequenceLogProbs`, `subnetTerm`, `swagCollect` |
| probprog | 21 | `activeSetScore`, `ar1MarkovProgram`, `ar1Truth`, `bayesianGam`, `clutterPosterior`, `clutterTruth`, `gaussianHmmTruth`, `gpPosteriorGivenHyperparameters`, `heldOutScores`, `hmmSmoothing`, `irtScoringTruth`, `ldaLiteTruth`, `logDensityAt`, `normalInverseGammaPosterior`, `outlierMixturePosterior`, `polynomialFeatureMap`, `probitData`, `probitPredictive`, `samplesOracle`, `stickBreakingTruth`, `stochasticVolatilityTruth` |
| vision | 21 | `bundleAdjustmentAlgorithm`, `bundleReprojectionError`, `computeCorrespondEpilines`, `convexityDefects`, `decomposeEssentialMat`, `essentialFromFundamental`, `essentialRansacAlgorithm`, `findEssentialMat`, `fundamentalFromEssential`, `generateAnchors`, `initUndistortRectifyMap`, `perspectiveTransform`, `recoverPose`, `removeVerticalSeam`, `reprojectImageTo3D`, `rodrigues`, `sampsonDistance`, `stereoRectify`, `twoViewReconstruction`, `undistortImage`, `undistortPoints` |
| pgm | 20 | `compiledChain`, `compiledScore`, `effectiveSampleSize`, `geometricDurations`, `gmrf`, `gmrfInformation`, `graphFactorGraph`, `graphPseudoLikelihood`, `integratedAutocorrelationTime`, `ioHmmSample`, `isLeftRight`, `ldsPosterior`, `sampleMarginal`, `semiMarkovDecode`, `semiMarkovMarginals`, `semiMarkovScore`, `structuredErrors`, `structuredHingeObjective`, `structuredObjective`, `withGraphParameters` |
| manifold | 18 | `classicalMds`, `classicalMdsAlgorithm`, `coRankingCurves`, `conditionalProbabilities`, `fuzzyCrossEntropy`, `pacmapAlgorithm`, `pacmapLoss`, `pacmapProblem`, `rnxCurve`, `smacofAlgorithm`, `somAlgorithm`, `trimapAlgorithm`, `trimapLoss`, `trimapProblem`, `tsneAlgorithm`, `tsneGradient`, `uMatrix`, `umapAlgorithm` |
| optim | 18 | `blockingPairs`, `fromStandard`, `galeShapleyAlgorithm`, `joinSchedules`, `kktResiduals`, `knapsack`, `knapsackAlgorithm`, `l2BallLmo`, `lineFunction`, `modifiedCholesky`, `multiStepDecay`, `piecewiseConstant`, `problemOf`, `projectedGradientNorm`, `proxGroupLasso`, `pseudoGradient`, `stableMatching`, `twoLoopRecursion` |
| stochastic | 18 | `brownianKarhunenLoeve`, `countingProcess`, `ctmcHittingTimes`, `ddimSample`, `diffusionElbo`, `diffusionSampleLosses`, `discreteSchedule`, `elementarySymmetric`, `expectedHittingTimes`, `gammaSubordinator`, `hittingProbabilities`, `karhunenLoeve`, `kernelConditionalMixture`, `ripleysK`, `ripleysL`, `timeIntegral`, `trajectoryAt`, `weightedDiffusionLoss` |
| graph | 16 | `blockGrowthAlgorithm`, `blockModelExpectedEdges`, `boundedConfidenceAlgorithm`, `degrootAlgorithm`, `degrootConsensus`, `friedkinJohnsenEquilibrium`, `isProperColouring`, `minCostFlow`, `minCostFlowAlgorithm`, `neighbourSample`, `neighbourSampleVariance`, `numericAssortativity`, `sampledAggregate`, `smallWorldSweep`, `stochasticBlockModel`, `voterFixationProbability` |
| search | 16 | `arithmeticCrossover`, `bitFlipNeighbours`, `blendCrossover`, `cycleCrossover`, `gaussianMutation`, `orderCrossover`, `pmxCrossover`, `polynomialMutation`, `rankSelection`, `realVectors`, `regressionFitness`, `rouletteSelection`, `routeLength`, `simulatedBinaryCrossover`, `stochasticUniversalSampling`, `truncationSelection` |
| linear | 15 | `bayesianUpdate`, `countStructuralProbability`, `curveOf`, `expectileObjective`, `glmCovariance`, `groupStructure`, `huberObjective`, `linearPredictor`, `ordinalLogLikelihood`, `ridgeLoo`, `ridgePath`, `sgdAlgorithm`, `softmaxRows`, `tobitObjective`, `waldTable` |
| anomaly | 14 | `boxLimit`, `contaminationThreshold`, `flagOutliers`, `iqrThreshold`, `isolationPath`, `jacksonMudholkarLimit`, `madThreshold`, `minmaxNormalise`, `outlierExposition`, `potThreshold`, `quantileThreshold`, `rankNormalise`, `unifyScores`, `zscoreNormalise` |
| agents | 13 | `categoricalDistribution`, `characteristicTime`, `featureExpectations`, `hardness`, `implicitQuantiles`, `matrixFeatures`, `mirrorDescentPolicyStep`, `preferenceProblem`, `qValues`, `quantileDistribution`, `selectQuery`, `stateVisitationFrequencies`, `trpoLineSearch` |
| environments | 13 | `achievedGoal`, `bitFlippingDistance`, `blackjackSum`, `connectFourLine`, `desiredGoal`, `goArea`, `goalReached`, `goalReward`, `kuhnPayoff`, `minatarGrid`, `particleStep`, `reachGoalOptimalSteps`, `tMazeActionMask` |
| games | 13 | `allPayAuction`, `bankruptcyGame`, `correlatedGains`, `excesses`, `firstPriceAuction`, `isCorrelatedEquilibrium`, `isInCore`, `profilePayoffs`, `replicatorField`, `secondPriceAuction`, `unanimityGame`, `vcg`, `weightedVotingGame` |
| causal | 12 | `balanceTable`, `crossFitFolds`, `effectFromInfluence`, `effectiveSampleSize`, `entropyBalancingAlgorithm`, `entropyBalancingProblem`, `ipwWeights`, `ovbContour`, `pehe`, `rdBandwidthSweep`, `rosenbaumBounds`, `rosenbaumBoundsBinary` |
| cluster | 11 | `affinityExemplars`, `affinityPropagationAlgorithm`, `consensusSweep`, `featureSpaceDistances`, `gapStatistic`, `kernelKMeansAlgorithm`, `kmeansElbow`, `mutualReachabilityTree`, `prototypeGamma`, `spectralRelaxation`, `stabilityIndex` |
| gam | 11 | `coxSurvival`, `extendedPosteriorTarget`, `logDetDerivative`, `observedWeights`, `posteriorSampler`, `quantileResiduals`, `samplePosterior`, `te`, `ti`, `weightedChiSquareSf`, `wormPlot` |
| covariance | 10 | `adaptiveGraphicalLassoAlgorithm`, `cStepAlgorithm`, `climeAlgorithm`, `graphicalLassoEbic`, `graphicalLassoObjective`, `heldOutLogLikelihood`, `mahalanobisDistances`, `nearestCorrelationAlgorithm`, `noiseVariance`, `precisionGraph` |
| numerics | 10 | `col2im`, `compensatedSum`, `dft`, `estimateJaccard`, `fftn`, `fromCoo`, `ifftn`, `im2col`, `minHashBanding`, `slqLogdet` |
| logic | 9 | `cnf`, `defuzzify`, `hingeMrfObjective`, `networkPredicate`, `ntpScores`, `sampleSat`, `sampleSatAlgorithm`, `withWeights`, `worldRecord` |
| survival | 9 | `aftLocationDerivatives`, `aftPredictQuantile`, `coxPredictSurvival`, `coxScoreDerivatives`, `fineGrayPredictIncidence`, `hazardAndSurvival`, `integratedBrierScore`, `personPeriod`, `schoenfeldResiduals` |
| tune | 8 | `expectedHypervolumeImprovement`, `fitForestSurrogate`, `fitGpSurrogate`, `gpPosterior`, `gpSurrogate`, `hyperbandBracketOf`, `hypervolumeHistory`, `studyHypervolume` |
| datasets | 7 | `exactBocpd`, `hyphenationLabels`, `policyEvaluation`, `sdfBox`, `sdfSphere`, `sdfTorus`, `sdfUnion` |
| sampling | 7 | `aliasMethod`, `bridgeSamplingFromRatios`, `discreteInverseTransform`, `multinomialResample`, `residualResample`, `riemannianTrajectory`, `stratifiedResample` |
| message-passing | 6 | `chainTilt`, `gaussianMvEta`, `logGaussianIntegral`, `normalWishartEta`, `vectorScaleTilt`, `wishartEta` |
| rules | 6 | `ensembleRuleLists`, `firingRule`, `predictCounts`, `ruleListLogPosterior`, `ruleSetDescriptionLength`, `ruleStatistics` |
| decomposition | 5 | `fastIcaAlgorithm`, `fastIcaDeflationAlgorithm`, `plsAlgorithm`, `symmetricDecorrelation`, `synthesise` |
| embedding | 5 | `gloveModel`, `kgEmbedding`, `kgScore`, `kgScoreBatch`, `word2vecModel` |
| mixture | 5 | `componentLabels`, `moeExpertMeans`, `moeGate`, `normaliseLogDensities`, `variationalMixtureAlgorithm` |
| stats | 5 | `gTestConditional`, `kernelCITest`, `partialCorrelationTest`, `periodicGrid`, `powerDivergenceStatistic` |
| text | 5 | `fellegiSunter`, `fellegiSunterAlgorithm`, `matchWeight`, `offsetConjunctions`, `tfidfWeights` |
| networks | 4 | `attributeInference`, `lossThresholdAttack`, `membershipReport`, `modelInversionAlgorithm` |
| patterns | 4 | `aprioriSd`, `aprioriSdAlgorithm`, `cn2Sd`, `cn2SdAlgorithm` |
| losses | 3 | `ctcForcedAlignment`, `ctcTrellis`, `groupLasso` |
| worlds | 3 | `greedyPath`, `setTerrain`, `wind` |
| dists | 2 | `extendedShape`, `madeParameters` |
| metrics | 2 | `interleavingCredit`, `weightedMean` |
| systems | 2 | `rootLocus`, `stepMeasures` |
| data | 1 | `sequenceLabelling` |
| fields | 1 | `rasterise` |
| kernel-methods | 1 | `meanEmbedding` |
| problems | 1 | `heldKarp` |
| space | 1 | `multiDiscrete` |
| trace | 1 | `numbersToJson` |

Not widened in this pass, and why:

- `trees`, `ensembles` and `timeseries`: another agent was working there.
- `base` and `context` (below `tensor` in the layering), `exposition` and `scene` (foundation domains that may not import
  `tensor`), `tensor` itself (the backend), and private `_` modules (kernels and helpers of a domain).
- Parameters that are integer lists (hidden sizes, indices, labels, states, actions, lags, orders: a decision on integer
  tensors first), lists that are ragged by nature (trajectories, demonstrations, sequences, groups, a Butcher tableau),
  unions of a vector and a matrix, callbacks (`(x: readonly number[]) => number`: a contract), and native arrays inside
  records, options, results and generics (`Env<S, readonly number[], A>`): contracts, each its own decision.
- 116 functions whose widening did not type-check as it stood (a body that writes into its input, a `Float64Array`
  method on the input, a caller handing on an `ArrayLike`): `featureValue`, `padSequences`, `gaussianQuantileLabels`, `nBodyStep`, `conditionalSmc`, `completeDataLogDensity`, `femL2Error`, `spectralEtdrk4`, `inputRowsOf`, `labelsFromScores`, `probaFromScores`, `detGreedyRerank`, `smoothDerivative`, `smoothDifference`, `etaLikelihood`, `innerExtendedFit`, `startingLogLambda`, `predictorsAt`, `dpotrf`, `dpotrs`, `dsyev`, `innerFit`, `evaluateOuter`, `gram`, `solvePenalised`, `penaltyLogDet`, `selectLogLambda`, `penalisedDevianceAt`, `replicatorDynamicsAlgorithm`, `replicatorDynamics`, `latentTerms`, `reconstructPath`, `krlsStep`, `bagData`, `ulsifLoo`, `fitDiscriminant`, `weightedQuantile`, `entropyMinimisationPath`, `splitInputOf`, `biasVariance`, `labellingMatrixSummary`, `matrixTensor`, `penaltyFactorsOf`, `covarianceFactor`, `vectorTensor`, `ordinalProbabilities`, `alphaMax`, `pathOn`, `countModelObjective`, `diffIlpAlgorithm`, `ntpAlgorithm`, `barnesHutKl`, `logFactor`, `chainAt`, `teamDraftInterleave`, `modeCoverage`, `lanczos`, `infNorm`, `quadraticModelValue`, `nuRho`, `denseSource`, `svcSource`, `svrSource`, `oneClassSource`, `svddSource`, `nuSvcSource`, `nuSvrSource`, `subgroupProblem`, `subgroupCounts`, `withCrfParameters`, `addCompiledFeatureCounts`, `addCompiledExpectedCounts`, `generalCrf`, `addStructuredPenalty`, `semiMarkovExpectedFeatureCounts`, `constrainDraws`, `weightedOracle`, `tableRow`, `integratorState`, `adaptiveRandomWalkMove`, `bitFlipMutation`, `coverageSimilarity`, `applyExclusionZone`, `dgeqrf`, `strongConvergence`, `coxPredictSurvivalChanging`, `subsample`, `summarise`, `descriptorDistance`, `clipToBox`, `spectralEtdrk4Algorithm`, `workingResponse`, `assemblePenalty`, `temperedPosterior`, `fitPropensity`, `pamBuild`, `polyhedralBounds`, `likelihoodRatio`, `propensityModel`, `softValueIteration`, `sequences`, `ringAttentionAlgorithm`, `ringAttention`, `solvePnP`, `solvePnPRansac`, `addView`, `butcherTableau`, `bandCoverage`, `ecdfBand`, `trailingMean`, `confusionCounts`, `changedFeatures`, `groupReportAt`, `sliceCoordinates`, `explicitRungeKutta`, `surface3d`.

## 3. Kept native for speed

The rule of the pass: nothing hot is converted on faith. A conversion that makes a hot path more than about 10% slower is
kept and listed here with its timing.

What reading a tensor-like costs (a micro-benchmark of `toVector` and `toMatrix` on lists of `Math.sin(i)`, Node 24, one
process at nice 19, warm-up then the median of seven timed batches; the machine was shared with two other agents):

| n | `toVector` of a list | a sum over the list | read + sum | a sort of the list | read + sort | `toVector` of a tensor |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 6 ns | 11 ns | 13 ns | 0.4 us | 0.4 us | 21 ns |
| 100 | 28 ns | 65 ns | 110 ns | 8.2 us | 8.1 us | 110 ns |
| 1000 | 336 ns | 919 ns | 1293 ns | 136.4 us | 135.0 us | 1173 ns |
| 10000 | 3312 ns | 9755 ns | 13211 ns | 1567.8 us | 1584.2 us | 10639 ns |

`toMatrix` of a 100 x 10 list of rows: 292 ns.

The read is about 0.33 ns per element for a list (it checks that every element is a number) and about 1 ns per element
for a tensor (a copy). On a function that does anything more than one pass of additions over its input (a sort, a
quantile, a solve, a fit) it is lost in the noise (under 1%). On a function that is itself one cheap pass (a sum, an
argmax, a distance) it adds 13 to 67%, which is far over the 10% rule when such a function is called per step or per
element inside a library loop. Called once at the user's boundary, the same 0.3 ns per element is invisible.

So these stay native, unconverted:

- Functions called inside a loop of the library (found by scanning every call site of every candidate; a name shared with
  another module counts too, to stay on the safe side), 109 functions: `returnDistributionFrom`, `categoricalProjection`, `normaliseScores`, `pathLength`, `averageChainingDistance`, `fitNuisances`, `overlap`, `pamSolve`, `gaussianLogLikelihood`, `graphicalLassoAlgorithm`, `squaredMahalanobis`, `broadcastBatch`, `permute`, `highwayDetected`, `trafficStep`, `costOf`, `resampleIndices`, `odeintAdjoint`, `takeColumns`, `complexity`, `explanationSimilarity`, `activationPatching`, `probeSelectivity`, `tableRates`, `describeMessage`, `outcomeCurve`, `shiftedDisparities`, `rejectOptionDecisions`, `evaluateExtended`, `referenceTest`, `termEdf`, `hessianSolve`, `shadePoints`, `conformalQuantile`, `naiveBayesPartialFit`, `neighbourWeights`, `selectiveInference`, `shatterCount`, `isShattered`, `centre`, `interceptFor`, `rowScores`, `designPredictor`, `glmObjective`, `mlnCounts`, `mlnLogWeight`, `disjunctionProbability`, `discreteEta`, `dirichletShapesFromLogMeans`, `discretePrior`, `beliefOf`, `describe`, `summary`, `placeInterior`, `logProbs`, `fold`, `hashGridIndex`, `aggregate`, `fftConvolve`, `prolongation`, `dominates`, `supportCount`, `factor`, `unitFactor`, `allAssignments`, `gaussianFactor`, `gaussianFromMoments`, `linearGaussianFactor`, `ioTransition`, `softmaxRegressionProblem`, `tourLength`, `pseudoBmaWeights`, `clutterEp`, `pmfOracle`, `gpPosteriorGivenLengthScale`, `rankOf`, `logWeights`, `samplesMarginal`, `weightedMarginal`, `gammaVariates`, `percentileInterval`, `qFromV`, `ensembleSample`, `beliefUpdate`, `beliefValue`, `discountedReturns`, `tdTargets`, `coverageOf`, `ruleQuality`, `ruleSignificance`, `argmaxOf`, `harmonicMeanEvidence`, `pointDistance`, `tournamentSelection`, `resize`, `unflatten`, `aftPredictSurvival`, `connect`, `matchPosterior`, `tallyOf`, `batchExpectedImprovement`, `parzenEstimator`, `parzenLogPdf`, `tpeAcquisition`, `hypervolumeSubsetSelection`, `rodriguesVector`, `projectPoints`, `reprojectionError`, `triangulatePoints`.
- Functions whose parameter is a `Float64Array` buffer (solver and sampler kernels: `smoRho`, `bfgsInverseUpdate`,
  `svgdDirection`, `centreGram`, `svdOf`, ...; widening would copy the buffer on every call): `d2q9Moments`, `invertSafely`, `bandFromDesign`, `pearsonScale`, `mixedProfile`, `projectOutUnpenalised`, `leastSquaresSolve`, `svdOf`, `svdRidge`, `naturalGradientMessage`, `boxIouAt`, `checkLabels`, `smoRho`, `bfgsInverseUpdate`, `importancePosterior`, `fitGaussian`, `svgdDirection`, `medianBandwidth`, `lowRankInverseMassMatrix`, `distanceCorrelationOf`, `centreGram`, `eventTable`.
- The LAPACK-style kernels and the Householder reflector (`numerics/linalg/lapack.ts`: `dtrsv`, `dgesv`, `dgesvd`;
  `numerics/linalg/qr.ts`: `householderReflector`), with the blas kernels of `blas.ts` beside them, and
  `space/encoding.ts` `decode` (called per sample).
- Unchanged from before this pass: the grid and quadrature kernels of message passing (the study above), the algorithm
  states the optim review kept native (`GlmState`, `BoxQpState`, `QpArrays`), and the tensor backend.

## 4. Hand-built arrays converted in function bodies

The mechanical part of class b, domain by domain, largest first (learn, optim, numerics, signal, dynamics, pgm, datasets,
stats, explain, linear, graph, vision; one commit each): `new Array(n).fill(c)` and `Array.from({ length: n }, () => c)`
become `toFlat(zeros([n]))` or `toFlat(full([n], c))`, a matrix of them `toArray(zeros([k, d]))`, and
`Array.from({ length: n }, (_, i) => i)` becomes `toFlat(arange(n))`. Only sites at the top of a function or in its
`init`, `fit` or `build` parts were converted; sites inside loops, per-step closures and private modules were left.

What these cost against what they replace (same micro-benchmark, ns per call):

| n | `new Array(n).fill(0)` | `toFlat(zeros([n]))` | `Array.from({ length: n }, (_, i) => i)` | `toFlat(arange(n))` |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 43 | 434 | 399 | 466 |
| 100 | 111 | 621 | 3098 | 642 |
| 1000 | 1002 | 1796 | 30187 | 2590 |
| 10000 | 8575 | 23590 | 302623 | 22053 |

`toFlat(zeros([n]))` pays a fixed few hundred nanoseconds and about one more nanosecond per element (a typed array, then a
list); `toFlat(arange(n))` is ten times faster than the callback it replaces. So a site at setup costs nothing measurable,
and a site in a routine called on every step can. Each domain's commit says which of its sites run per step and how they
were timed (against the tree before the commit, median of nine, two runs each): learn's naive Bayes, tree-augmented naive
Bayes, Dawid-Skene and confidentJoint, numerics' multigrid, pgm's Baum-Welch and semi-Markov CRF marginals were within
noise, except the two below.

Kept native after timing (over or at the 10% line):

- `numerics/sparse/multigrid.ts`: multigridAlgorithm x0 and cycleFrom coarse correction (per cycle). multigridSolve poisson1d(255), 5 levels: 1294/1280 us before, 1383/1413 us after (+7 to 10%); poisson2d(31) and one cycle unchanged.
- `dynamics/ode/multistep.ts`: nordsieckAdamsL (called per step of the Adams/Nordsieck integrators). nordsieckAdamsL(2): 135/136 ns before, 148/147 ns after (+8 to 10%); nordsieckAdamsL(5) unchanged.

Ratchet total 14523 -> 13968. Per domain (start -> now): datasets 579 -> 545, dynamics 748 -> 719, explain 419 -> 362, graph 454 -> 440, learn 920 -> 790, linear 474 -> 403, numerics 770 -> 727, optim 1069 -> 1039, pgm 710 -> 649, signal 702 -> 666, stats 490 -> 478, vision 326 -> 288.

## 5. What is left

- The rest of class b: typed-array buffers filled by loops (`new Float64Array(n)` then a loop, then `fromStorage`), which
  need the loop itself written as tensor operations, one algorithm at a time and timed; sites in per-step closures and in
  loops; the domains not yet passed (nn, games, cluster, agents, information, sampling, probprog and the smaller ones), and
  trees, ensembles and timeseries. The ratchet keeps every domain from growing meanwhile.
- Native returns of public functions (a `number[]` result where a tensor is the natural answer), and the records,
  options and results that hold native arrays.
- The parked functions above, each with its own timing when it is taken up (a tensor kernel for the cheap one-pass
  functions would remove the read cost; `toVector` could also trust a list's first element instead of checking all).
