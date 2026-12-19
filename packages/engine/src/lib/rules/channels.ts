/**
 * What the rule learners can report: while fitting, what the search records at every step (the typed form of the paths of
 * its contract); for a query, which rules fire, which one decides and the class counts the answer is read from. The
 * interfaces give the type each channel is read as, and the tables beside them are what the estimators declare.
 *
 * @index structure The typed channels of the rule learners.
 */

import type { Tensor } from '../tensor/index.ts'
import {
  type ChannelTable,
  type CountSteps,
  onceChannel,
  type PrefixedChannels,
  prefixChannels,
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
  withUnit,
} from '../trace/index.ts'

const { real, integer } = stepChannels

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

/** What `coveringAlgorithm` writes. */
export interface CoveringChannels {
  readonly rules: CountSteps
  readonly remaining: CountSteps
  readonly coverage: CountSteps
  readonly precision: RealSteps
  readonly accuracy: RealSteps
  readonly covered: RealSteps
  readonly rule: Stepped<readonly FoundRule[]>
}

/**
 * The channels of `coveringAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { coveringChannels } from 'omai-engine/rules'
 * Object.keys(coveringChannels).length // => 7
 * ```
 */
export const coveringChannels: ChannelTable<CoveringChannels> = {
  rules: stepChannels.integer('rules learned so far'),
  remaining: stepChannels.integer('rows still in play'),
  coverage: stepChannels.integer('rows the last rule covers'),
  precision: stepChannels.real('the last rule’s share of rows of its class'),
  accuracy: stepChannels.real('training accuracy of the rules so far', 'higher'),
  covered: stepChannels.real('training rows covered by at least one rule'),
  rule: stepChannel(
    'a rule found',
    valueTypes.record({
      literals: valueTypes.text('the literals in the order added, joined by AND'),
      trail: valueTypes.int32(['literals'], 'rows covered after each'),
    }),
  ),
}

/** What `ripperAlgorithm` writes. */
export interface RipperChannels {
  readonly rules: CountSteps
  readonly descriptionLength: RealSteps
  readonly minDescriptionLength: RealSteps
  readonly inPlay: CountSteps
  readonly step: Stepped<readonly RipperStep[]>
}

/**
 * The channels of `ripperAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { ripperChannels } from 'omai-engine/rules'
 * Object.keys(ripperChannels).length // => 5
 * ```
 */
export const ripperChannels: ChannelTable<RipperChannels> = {
  rules: stepChannels.integer('rules in the rule set so far'),
  descriptionLength: withUnit(
    'bits',
    stepChannels.real('description length of the current class’s rule set in bits', 'lower', 'objective'),
  ),
  minDescriptionLength: withUnit(
    'bits',
    stepChannels.real('the shortest description length seen for this class', 'lower'),
  ),
  inPlay: stepChannels.integer('rows not covered by an earlier class’s rules'),
  step: stepChannel(
    'what the step did: a rule grown, a stop, a revision',
    valueTypes.record({ kind: valueTypes.text('event kind'), detail: valueTypes.text('text') }),
  ),
}

/** What `corelsAlgorithm` writes. */
export interface CorelsChannels {
  readonly objective: RealSteps
  readonly lowerBound: RealSteps
  readonly nodes: CountSteps
  readonly pruned: CountSteps
  readonly queue: CountSteps
  readonly length: CountSteps
  readonly expand: Stepped<readonly ExpandedPrefix[]>
}

/**
 * The channels of `corelsAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { corelsChannels } from 'omai-engine/rules'
 * Object.keys(corelsChannels).length // => 7
 * ```
 */
export const corelsChannels: ChannelTable<CorelsChannels> = {
  objective: stepChannels.real('the objective of the incumbent list', 'lower', 'objective'),
  lowerBound: stepChannels.real('the smallest bound among prefixes still to expand', 'higher'),
  nodes: stepChannels.integer('prefixes evaluated'),
  pruned: stepChannels.integer('prefixes pruned by a bound'),
  queue: stepChannels.integer('prefixes waiting'),
  length: stepChannels.integer('rules in the incumbent list'),
  expand: stepChannel(
    'a prefix expanded',
    valueTypes.record({ prefix: valueTypes.list(valueTypes.integer(), 'antecedent indices') }),
  ),
}

/** What `bayesianRuleListAlgorithm` writes. */
export interface BayesianRuleListChannels {
  readonly logPosterior: RealSteps
  readonly bestLogPosterior: RealSteps
  readonly length: CountSteps
  readonly accepted: CountSteps
  readonly move: Stepped<readonly RuleListMove[]>
}

/**
 * The channels of `bayesianRuleListAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { bayesianRuleListChannels } from 'omai-engine/rules'
 * Object.keys(bayesianRuleListChannels).length // => 5
 * ```
 */
export const bayesianRuleListChannels: ChannelTable<BayesianRuleListChannels> = {
  logPosterior: stepChannels.real('log posterior of the current list (up to a constant)', 'higher'),
  bestLogPosterior: stepChannels.real('log posterior of the best list visited', 'higher', 'objective'),
  length: stepChannels.integer('rules in the current list'),
  accepted: stepChannels.integer('proposals accepted so far'),
  move: stepChannel(
    'a proposal',
    valueTypes.record({
      move: valueTypes.text('add, remove or swap'),
      accepted: valueTypes.flag('whether it was accepted'),
    }),
  ),
}

/** What `oneRAlgorithm` writes. */
export interface OneRChannels {
  readonly errors: RealSteps
  readonly bestErrors: RealSteps
  readonly rules: CountSteps
  readonly feature: Stepped<readonly ExaminedFeature[]>
}

/**
 * The channels of `oneRAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { oneRChannels } from 'omai-engine/rules'
 * Object.keys(oneRChannels) // => ['errors', 'bestErrors', 'rules', 'feature']
 * ```
 */
export const oneRChannels: ChannelTable<OneRChannels> = {
  errors: stepChannels.real('training errors of the feature just examined', 'lower'),
  bestErrors: stepChannels.real('training errors of the best feature so far', 'lower', 'objective'),
  rules: stepChannels.integer('rules of the feature just examined'),
  feature: stepChannel(
    'a feature examined',
    valueTypes.record({ feature: valueTypes.integer('index'), errors: valueTypes.integer('training errors') }),
  ),
}

/** What `decisionTableAlgorithm` writes. */
export interface DecisionTableChannels {
  readonly accuracy: RealSteps
  readonly features: CountSteps
  readonly cells: CountSteps
  readonly add: Stepped<readonly AddedFeature[]>
}

/**
 * The channels of `decisionTableAlgorithm`, for `observedRun`.
 *
 * @example
 * ```ts
 * import { decisionTableChannels } from 'omai-engine/rules'
 * Object.keys(decisionTableChannels) // => ['accuracy', 'features', 'cells', 'add']
 * ```
 */
export const decisionTableChannels: ChannelTable<DecisionTableChannels> = {
  accuracy: stepChannels.real('leave-one-out accuracy of the table', 'higher', 'objective'),
  features: stepChannels.integer('features in the table'),
  cells: stepChannels.integer('cells in the table'),
  add: stepChannel(
    'a feature added to the table',
    valueTypes.record({ feature: valueTypes.integer('index'), accuracy: valueTypes.real('leave-one-out accuracy') }),
  ),
}

/** One record of the `expand` channel. */
export type ExpandedPrefix = { readonly prefix: readonly number[] }

/** The rule a covering step found. */
export interface FoundRule {
  /** Its literals in the order added, joined by `AND`. */
  readonly literals: string
  /** The rows in play after each literal `[literals]`. */
  readonly trail: Tensor<'int32'>
}

/** What a fit by CN2 or PRISM can report. */
export interface CoveringFitChannels extends PrefixedChannels<'solver', CoveringChannels> {
  readonly 'rule/literal': Stepped<readonly FoundRule[]>
  readonly 'rule/coverage': CountSteps
  readonly 'rule/precision': RealSteps
  readonly 'ruleset/rules': CountSteps
  readonly 'ruleset/accuracy': RealSteps
  readonly 'ruleset/covered': CountSteps
}

/** The fit channels of `cn2Classifier` and `prismClassifier`. */
export const COVERING_FIT: ChannelTable<CoveringFitChannels> = {
  'rule/literal': stepChannel(
    'the rule just found: its literals in the order added and the rows in play after each',
    valueTypes.record({
      literals: valueTypes.text('the literals joined by AND'),
      trail: valueTypes.int32(['literals'], 'rows in play after each'),
    }),
  ),
  'rule/coverage': integer('rows the last rule covers'),
  'rule/precision': real('the last rule’s share of its class among the rows it covers'),
  'ruleset/rules': integer('rules so far'),
  'ruleset/accuracy': real('training accuracy of the rules so far', 'higher'),
  'ruleset/covered': integer('training rows covered by some rule'),
  ...prefixChannels('solver', coveringChannels),
}

/** What a step of RIPPER did. */
export interface RipperStep {
  readonly kind: string
  readonly detail: string
}

/** What a fit by RIPPER or IREP can report. */
export interface RipperFitChannels extends PrefixedChannels<'solver', RipperChannels> {
  readonly 'rule/descriptionLength': RealSteps
  readonly 'pass/revision': Stepped<readonly RipperStep[]>
  readonly 'ruleset/size': CountSteps
}

/** The fit channels of `ripperClassifier`. */
export const RIPPER_FIT: ChannelTable<RipperFitChannels> = {
  'rule/descriptionLength': real('description length of the current class’s rule set in bits', 'lower'),
  'pass/revision': stepChannel(
    'what the step did: a rule grown, a stop, a revision kept, replaced or revised',
    valueTypes.record({ kind: valueTypes.text('event kind'), detail: valueTypes.text('text') }),
  ),
  'ruleset/size': integer('rules so far'),
  ...prefixChannels('solver', ripperChannels),
}

/** What a fit by CORELS can report. */
export interface CorelsFitChannels extends PrefixedChannels<'solver', CorelsChannels> {
  readonly 'search/bound': RealSteps
  readonly 'search/incumbent': RealSteps
  readonly 'search/nodes': CountSteps
}

/** The fit channels of `corelsClassifier`. */
export const CORELS_FIT: ChannelTable<CorelsFitChannels> = {
  'search/bound': real('the smallest lower bound among prefixes still to expand', 'higher'),
  'search/incumbent': real('the objective of the best list found', 'lower'),
  'search/nodes': integer('prefixes evaluated'),
  ...prefixChannels('solver', corelsChannels),
}

/** A proposal of the sampler of rule lists. */
export interface RuleListMove {
  readonly move: string
  readonly accepted: boolean
}

/** What a fit of a Bayesian rule list can report. */
export interface BayesianRuleListFitChannels extends PrefixedChannels<'solver', BayesianRuleListChannels> {
  readonly 'chain/logPosterior': RealSteps
  readonly 'chain/accepted': CountSteps
}

/** The fit channels of `bayesianRuleListClassifier`. */
export const BAYESIAN_RULE_LIST_FIT: ChannelTable<BayesianRuleListFitChannels> = {
  'chain/logPosterior': real('log posterior of the current list', 'higher'),
  'chain/accepted': integer('proposals accepted so far'),
  ...prefixChannels('solver', bayesianRuleListChannels),
}

/** The feature OneR examined at a step. */
export interface ExaminedFeature {
  readonly feature: number
  readonly errors: number
}

/** What a fit by OneR can report. */
export interface OneRFitChannels extends PrefixedChannels<'solver', OneRChannels> {
  readonly 'ruleset/errors': CountSteps
  readonly 'ruleset/bestErrors': CountSteps
}

/** The fit channels of `oneRClassifier`. */
export const ONE_R_FIT: ChannelTable<OneRFitChannels> = {
  'ruleset/errors': integer('training errors of the feature just examined', 'lower'),
  'ruleset/bestErrors': integer('training errors of the best feature so far', 'lower'),
  ...prefixChannels('solver', oneRChannels),
}

/** The feature the search of a decision table added at a step. */
export interface AddedFeature {
  readonly feature: number
  readonly accuracy: number
}

/** What a fit of a decision table can report. */
export interface DecisionTableFitChannels extends PrefixedChannels<'solver', DecisionTableChannels> {
  readonly 'ruleset/accuracy': RealSteps
}

/** The fit channels of `decisionTableClassifier`. */
export const DECISION_TABLE_FIT: ChannelTable<DecisionTableFitChannels> = {
  'ruleset/accuracy': real('leave-one-out accuracy of the table', 'higher'),
  ...prefixChannels('solver', decisionTableChannels),
}

// ---------------------------------------------------------------------------------------------------------------------
// Predict channels.

/** What lies behind a rule model's answer. */
export interface RulePredictChannels {
  /** Whether each rule fires for each query `[queries, rules]`, in the model's order. */
  readonly 'query/matches': Tensor<'bool'>
  /** The first rule that fires for each query `[queries]`, `-1` for the default rule. */
  readonly 'query/rule': Tensor<'int32'>
  /**
   * The class counts the answer is read from `[queries, classes]`: those of the deciding rule of a list, the sum over the
   * rules that fire in a set, or the default counts.
   */
  readonly 'query/counts': Tensor<'float64'>
}

/** The predict channels of the rule learners. */
export const RULE_PREDICT: ChannelTable<RulePredictChannels> = {
  'query/matches': onceChannel('whether each rule fires for each query', valueTypes.bool(['queries', 'rules'])),
  'query/rule': onceChannel('the first rule that fires, -1 for the default rule', valueTypes.int32(['queries'])),
  'query/counts': onceChannel('the class counts the answer is read from', valueTypes.float64(['queries', 'classes'])),
}
