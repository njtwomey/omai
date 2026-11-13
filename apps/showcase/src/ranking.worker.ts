import { serveStory } from './kit/protocol.ts'
import { PLAYERS, shuffled, tournament, type Games } from './stories/who-is-better/data.ts'
import { rate, type Rating } from './stories/who-is-better/compute.ts'

export interface RankingFrame { readonly seen: number; readonly ratings: readonly Rating[]; readonly sweeps: number; readonly settled: boolean }
export interface RankingResult { readonly games: Games; readonly names: readonly string[]; readonly frames: readonly RankingFrame[] }

function first(games: Games, seen: number): Games {
  return { a: games.a.slice(0, seen), b: games.b.slice(0, seen), result: games.result.slice(0, seen) }
}

serveStory(self, (seed, say): RankingResult => {
  const games = shuffled(tournament(), seed)
  const frames = [2, 5, 10, 20, games.a.length].map((seen, i) => {
    say(`Run ${i + 1}/5 · EP for ${seen} of ${games.a.length} games`)
    const fit = rate(first(games, seen))
    return { seen, ratings: fit.ratings, sweeps: fit.sweeps, settled: fit.settled }
  })
  return { games, names: PLAYERS, frames }
})
