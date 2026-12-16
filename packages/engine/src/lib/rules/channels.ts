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
  type RealSteps,
  type Stepped,
  stepChannel,
  stepChannels,
  valueTypes,
} from '../trace/index.ts'

const { real, integer } = stepChannels

// ---------------------------------------------------------------------------------------------------------------------
// Fit channels.

/** The rule a covering step found. */
export interface FoundRule {
  /** Its literals in the order added, joined by `AND`. */
  readonly literals: string
  /** The rows in play after each literal `[literals]`. */
  readonly trail: Tensor<'int32'>
}

/** What a fit by CN2 or PRISM can report. */
export interface CoveringFitChannels {
  readonly 'rule/literal': Stepped<readonly FoundRule[]>
  readonly 'rule/coverage': CountSteps
  readonly 'rule/precision': RealSteps
  readonly 'ruleset/rules': CountSteps
  readonly 'ruleset/accuracy': RealSteps
  readonly 'ruleset/covered': CountSteps
  readonly 'solver/remaining': CountSteps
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
  'solver/remaining': integer('rows still in play'),
}

/** What a step of RIPPER did. */
export interface RipperStep {
  readonly kind: string
  readonly detail: string
}

/** What a fit by RIPPER or IREP can report. */
export interface RipperFitChannels {
  readonly 'rule/descriptionLength': RealSteps
  readonly 'pass/revision': Stepped<readonly RipperStep[]>
  readonly 'ruleset/size': CountSteps
  readonly 'solver/minDescriptionLength': RealSteps
  readonly 'solver/inPlay': CountSteps
}

/** The fit channels of `ripperClassifier`. */
export const RIPPER_FIT: ChannelTable<RipperFitChannels> = {
  'rule/descriptionLength': real('description length of the current class’s rule set in bits', 'lower'),
  'pass/revision': stepChannel(
    'what the step did: a rule grown, a stop, a revision kept, replaced or revised',
    valueTypes.record({ kind: valueTypes.text('event kind'), detail: valueTypes.text('text') }),
  ),
  'ruleset/size': integer('rules so far'),
  'solver/minDescriptionLength': real('the shortest description length seen for this class', 'lower'),
  'solver/inPlay': integer('rows not covered by an earlier class’s rules'),
}

/** What a fit by CORELS can report. */
export interface CorelsFitChannels {
  readonly 'search/bound': RealSteps
  readonly 'search/incumbent': RealSteps
  readonly 'search/nodes': CountSteps
  readonly 'solver/pruned': CountSteps
  readonly 'solver/queue': CountSteps
  readonly 'solver/length': CountSteps
}

/** The fit channels of `corelsClassifier`. */
export const CORELS_FIT: ChannelTable<CorelsFitChannels> = {
  'search/bound': real('the smallest lower bound among prefixes still to expand', 'higher'),
  'search/incumbent': real('the objective of the best list found', 'lower'),
  'search/nodes': integer('prefixes evaluated'),
  'solver/pruned': integer('prefixes pruned by a bound'),
  'solver/queue': integer('prefixes waiting'),
  'solver/length': integer('rules in the incumbent list'),
}

/** A proposal of the sampler of rule lists. */
export interface RuleListMove {
  readonly move: string
  readonly accepted: boolean
}

/** What a fit of a Bayesian rule list can report. */
export interface BayesianRuleListFitChannels {
  readonly 'chain/logPosterior': RealSteps
  readonly 'chain/accepted': CountSteps
  readonly 'solver/bestLogPosterior': RealSteps
  readonly 'solver/length': CountSteps
  readonly 'solver/move': Stepped<readonly RuleListMove[]>
}

/** The fit channels of `bayesianRuleListClassifier`. */
export const BAYESIAN_RULE_LIST_FIT: ChannelTable<BayesianRuleListFitChannels> = {
  'chain/logPosterior': real('log posterior of the current list', 'higher'),
  'chain/accepted': integer('proposals accepted so far'),
  'solver/bestLogPosterior': real('log posterior of the best list visited', 'higher'),
  'solver/length': integer('rules in the current list'),
  'solver/move': stepChannel(
    'the proposal of the step',
    valueTypes.record({ move: valueTypes.text('add, remove or swap'), accepted: valueTypes.flag('whether accepted') }),
  ),
}

/** The feature OneR examined at a step. */
export interface ExaminedFeature {
  readonly feature: number
  readonly errors: number
}

/** What a fit by OneR can report. */
export interface OneRFitChannels {
  readonly 'ruleset/errors': CountSteps
  readonly 'ruleset/bestErrors': CountSteps
  readonly 'solver/rules': CountSteps
  readonly 'solver/feature': Stepped<readonly ExaminedFeature[]>
}

/** The fit channels of `oneRClassifier`. */
export const ONE_R_FIT: ChannelTable<OneRFitChannels> = {
  'ruleset/errors': integer('training errors of the feature just examined', 'lower'),
  'ruleset/bestErrors': integer('training errors of the best feature so far', 'lower'),
  'solver/rules': integer('rules of the feature just examined'),
  'solver/feature': stepChannel(
    'the feature examined',
    valueTypes.record({ feature: valueTypes.integer('index'), errors: valueTypes.integer('training errors') }),
  ),
}

/** The feature the search of a decision table added at a step. */
export interface AddedFeature {
  readonly feature: number
  readonly accuracy: number
}

/** What a fit of a decision table can report. */
export interface DecisionTableFitChannels {
  readonly 'ruleset/accuracy': RealSteps
  readonly 'solver/features': CountSteps
  readonly 'solver/cells': CountSteps
  readonly 'solver/add': Stepped<readonly AddedFeature[]>
}

/** The fit channels of `decisionTableClassifier`. */
export const DECISION_TABLE_FIT: ChannelTable<DecisionTableFitChannels> = {
  'ruleset/accuracy': real('leave-one-out accuracy of the table', 'higher'),
  'solver/features': integer('features in the table'),
  'solver/cells': integer('cells in the table'),
  'solver/add': stepChannel(
    'the feature added to the table',
    valueTypes.record({ feature: valueTypes.integer('index'), accuracy: valueTypes.real('leave-one-out accuracy') }),
  ),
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
