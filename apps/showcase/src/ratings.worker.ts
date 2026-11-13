import { serveStory } from './kit/protocol.ts'
import { drawRatings, shuffled, type Ratings } from './stories/how-people-rate-things/data.ts'
import { fitRatings, type Fit } from './stories/how-people-rate-things/compute.ts'

export interface RatingsFrame { readonly seen: number; readonly fit: Fit }
export interface RatingsResult { readonly ratings: Ratings; readonly frames: readonly RatingsFrame[] }

function prefix(ratings: Ratings, seen: number): Ratings {
  return { ...ratings, item: ratings.item.slice(0, seen), rater: ratings.rater.slice(0, seen), score: ratings.score.slice(0, seen) }
}

serveStory(self, (seed, say): RatingsResult => {
  const ratings = shuffled(drawRatings(), seed)
  const total = ratings.score.length
  const checkpoints = [10, 25, 50, Math.min(75, total - 1), total]
  const frames = checkpoints.map((seen, i) => {
    say(`Run ${i + 1}/5 · EP for ${seen} of ${total} ratings`)
    return { seen, fit: fitRatings(prefix(ratings, seen)) }
  })
  return { ratings, frames }
})
