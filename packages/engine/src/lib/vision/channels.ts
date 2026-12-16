/**
 * What the patch extractor can report: for a query, where each patch was cut from. Its fit learns nothing, so there is
 * nothing to report while fitting.
 *
 * @index structure The typed channels of the patch extractor.
 */

import type { Tensor } from '../tensor/index.ts'
import { type ChannelTable, onceChannel, valueTypes } from '../trace/index.ts'

/** What lies behind the patches of a query. */
export interface PatchExtractorPredictChannels {
  /** The row and column of the top left corner of every patch of every image `[queries, patches, 2]`. */
  readonly 'query/corners': Tensor<'int32'>
}

/** The predict channels of `patchExtractor`. */
export const PATCH_EXTRACTOR_PREDICT: ChannelTable<PatchExtractorPredictChannels> = {
  'query/corners': onceChannel(
    'the top left corner of every patch of every image',
    valueTypes.int32(['queries', 'patches', 'coordinates']),
  ),
}
