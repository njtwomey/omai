/**
 * The textbook Bayesian networks, written out from their published sources: the sprinkler, Asia, lung cancer,
 * burglary alarm and student networks with their tables (`textbookNetworks`), and the consensus graph of
 * the protein signalling network of Sachs et al. (`sachsStructure`). The fitted tables usually shared for Sachs, and the
 * 37-node Alarm network, are published under a share-alike licence and are not copied here; `readBif` loads either from
 * a copy of its file.
 */

import { dict, type Option, type OptionTable, optionTable } from '../../space/index.ts'
import { type Dag, dag } from '../graphs.ts'
import { type BayesNet, type BayesNode, bayesNet } from './bayes-net.ts'

/** What a selector reads about a textbook network. */
export interface TextbookNetworkProperties {
  readonly nodes: number
  readonly arcs: number
  /** Where the graph and the numbers were published. */
  readonly source: string
}

const NO_YES = ['no', 'yes']

/** A node from its conditional rows, one per parent configuration with the first parent varying slowest. */
const node = (
  name: string,
  parents: readonly string[],
  rows: readonly (readonly number[])[],
  states: readonly string[] = NO_YES,
): BayesNode => ({ name, parents, states, cpt: rows.flat() })

const network = (
  description: string,
  properties: TextbookNetworkProperties,
  nodes: () => BayesNode[],
): Option<BayesNet, TextbookNetworkProperties> => ({
  description,
  properties,
  space: dict({}),
  make: () => bayesNet(nodes()),
})

/**
 * The textbook networks as one slot: `sprinkler`, `asia`, `cancer`, `burglary` and `student`, each made with its
 * published conditional probability tables. `burglary` has Russell and Norvig's numbers; the file called "earthquake" in
 * bnlearn's repository is the same graph with larger prior probabilities.
 *
 * @concept bayes-networks
 * @index table Textbook Bayesian networks: sprinkler, Asia, cancer, burglary, student.
 * @example
 * ```ts
 * import { textbookNetworks } from 'omai-engine/pgm'
 * textbookNetworks.make({ kind: 'asia' }).nodes.length // => 8
 * ```
 */
export const textbookNetworks: OptionTable<BayesNet, TextbookNetworkProperties> = optionTable(
  {
    sprinkler: network(
      'whether the grass is wet, from the clouds, the rain and the sprinkler',
      {
        nodes: 4,
        arcs: 4,
        source: 'Russell and Norvig, Artificial Intelligence: A Modern Approach, 3rd ed., fig. 14.12',
      },
      () => [
        node('cloudy', [], [[0.5, 0.5]]),
        node(
          'sprinkler',
          ['cloudy'],
          [
            [0.5, 0.5],
            [0.9, 0.1],
          ],
          ['off', 'on'],
        ),
        node(
          'rain',
          ['cloudy'],
          [
            [0.8, 0.2],
            [0.2, 0.8],
          ],
        ),
        node(
          'wet',
          ['sprinkler', 'rain'],
          [
            [1, 0],
            [0.1, 0.9],
            [0.1, 0.9],
            [0.01, 0.99],
          ],
        ),
      ],
    ),
    asia: network(
      'a chest clinic: a visit to Asia and smoking, three diseases, an X-ray and shortness of breath',
      {
        nodes: 8,
        arcs: 8,
        source: 'Lauritzen and Spiegelhalter (1988), J. R. Stat. Soc. B 50(2), 157-224',
      },
      () => [
        node('asia', [], [[0.99, 0.01]]),
        node('smoke', [], [[0.5, 0.5]]),
        node(
          'tub',
          ['asia'],
          [
            [0.99, 0.01],
            [0.95, 0.05],
          ],
        ),
        node(
          'lung',
          ['smoke'],
          [
            [0.99, 0.01],
            [0.9, 0.1],
          ],
        ),
        node(
          'bronc',
          ['smoke'],
          [
            [0.7, 0.3],
            [0.4, 0.6],
          ],
        ),
        node(
          'either',
          ['lung', 'tub'],
          [
            [1, 0],
            [0, 1],
            [0, 1],
            [0, 1],
          ],
        ),
        node(
          'xray',
          ['either'],
          [
            [0.95, 0.05],
            [0.02, 0.98],
          ],
        ),
        node(
          'dysp',
          ['bronc', 'either'],
          [
            [0.9, 0.1],
            [0.3, 0.7],
            [0.2, 0.8],
            [0.1, 0.9],
          ],
        ),
      ],
    ),
    cancer: network(
      'lung cancer from pollution and smoking, seen through an X-ray and shortness of breath',
      { nodes: 5, arcs: 4, source: 'Korb and Nicholson, Bayesian Artificial Intelligence, section 2.2' },
      () => [
        node('pollution', [], [[0.9, 0.1]], ['low', 'high']),
        node('smoker', [], [[0.7, 0.3]]),
        node(
          'cancer',
          ['pollution', 'smoker'],
          [
            [0.999, 0.001],
            [0.97, 0.03],
            [0.98, 0.02],
            [0.95, 0.05],
          ],
        ),
        node(
          'xray',
          ['cancer'],
          [
            [0.8, 0.2],
            [0.1, 0.9],
          ],
          ['negative', 'positive'],
        ),
        node(
          'dyspnoea',
          ['cancer'],
          [
            [0.7, 0.3],
            [0.35, 0.65],
          ],
        ),
      ],
    ),
    burglary: network(
      'a burglar alarm that an earthquake can also set off, and two neighbours who phone when it rings',
      {
        nodes: 5,
        arcs: 4,
        source: 'Russell and Norvig, Artificial Intelligence: A Modern Approach, 3rd ed., fig. 14.2 (after Pearl)',
      },
      () => [
        node('burglary', [], [[0.999, 0.001]]),
        node('earthquake', [], [[0.998, 0.002]]),
        node(
          'alarm',
          ['burglary', 'earthquake'],
          [
            [0.999, 0.001],
            [0.71, 0.29],
            [0.06, 0.94],
            [0.05, 0.95],
          ],
        ),
        node(
          'johnCalls',
          ['alarm'],
          [
            [0.95, 0.05],
            [0.1, 0.9],
          ],
        ),
        node(
          'maryCalls',
          ['alarm'],
          [
            [0.99, 0.01],
            [0.3, 0.7],
          ],
        ),
      ],
    ),
    student: network(
      "a student's grade, admission test and reference letter from their ability and the course's difficulty",
      { nodes: 5, arcs: 4, source: 'Koller and Friedman, Probabilistic Graphical Models, fig. 3.4' },
      () => [
        node('difficulty', [], [[0.6, 0.4]], ['easy', 'hard']),
        node('intelligence', [], [[0.7, 0.3]], ['low', 'high']),
        node(
          'grade',
          ['intelligence', 'difficulty'],
          [
            [0.3, 0.4, 0.3],
            [0.05, 0.25, 0.7],
            [0.9, 0.08, 0.02],
            [0.5, 0.3, 0.2],
          ],
          ['A', 'B', 'C'],
        ),
        node(
          'sat',
          ['intelligence'],
          [
            [0.95, 0.05],
            [0.2, 0.8],
          ],
          ['low', 'high'],
        ),
        node(
          'letter',
          ['grade'],
          [
            [0.1, 0.9],
            [0.4, 0.6],
            [0.99, 0.01],
          ],
          ['weak', 'strong'],
        ),
      ],
    ),
  },
  { label: 'network' },
)

/**
 * The consensus signalling network among eleven phosphorylated proteins and phospholipids of human T cells (Sachs,
 * Perez, Pe'er, Lauffenburger and Nolan, Science 308, 2005): its 17 arcs, without probability tables. It is the truth
 * structure learners are compared with on the flow cytometry data of that paper.
 *
 * @returns The graph.
 * @concept structure-learning
 * @index structure The Sachs protein signalling graph: eleven nodes, seventeen arcs.
 * @example
 * ```ts
 * import { dagEdges, sachsStructure } from 'omai-engine/pgm'
 * dagEdges(sachsStructure()).length // => 17
 * ```
 */
export function sachsStructure(): Dag {
  return dag([
    ['PKC', 'PKA'],
    ['PKC', 'Raf'],
    ['PKA', 'Raf'],
    ['PKC', 'Mek'],
    ['PKA', 'Mek'],
    ['Raf', 'Mek'],
    ['Mek', 'Erk'],
    ['PKA', 'Erk'],
    ['Erk', 'Akt'],
    ['PKA', 'Akt'],
    ['PKC', 'P38'],
    ['PKA', 'P38'],
    ['PKC', 'Jnk'],
    ['PKA', 'Jnk'],
    ['Plcg', 'PIP3'],
    ['Plcg', 'PIP2'],
    ['PIP3', 'PIP2'],
  ])
}
