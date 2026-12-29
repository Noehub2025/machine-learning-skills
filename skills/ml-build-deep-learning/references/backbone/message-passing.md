# Graph message-passing networks

## Starting point

Start from actual directed edges, edge attributes and needed propagation range. Define each message, its aggregation and the state update. Count propagation operations along the shortest required path and check whether neighbor sampling can remove it.

## 4.H Graph message-passing networks

Specify which computational edges carry messages, which information each message uses, and how many propagation steps produce the required features.

| Decision | Possible choices | What to check |
| --- | --- | --- |
| **Edges for propagation** | Given edges, directed edges, paths by relation type, or explicitly added computational connections | Are direction and type correct? Are added connections being mistaken for physical relationships? |
| **Message inputs** | Source node, target node, edge attributes, or relative geometry | Does the message function actually receive the required relationship information? |
| **Neighbor aggregation** | Sum, mean, attention weighting, or aggregation by relation | Are degrees, counts, and distinctions between neighbors retained? |
| **Node's own contribution** | Self-loop, separate self-transformation, or residual update | Can the node's own information survive the incoming messages? |
| **Propagation steps** | Multiple layers, multihop paths, hierarchical graphs, or a global intermediary | Do required relationships have appropriate paths? |
| **Full or sampled neighborhoods** | Full neighborhood, fixed sample count, or hierarchical sampling | Judge reachability on the graph actually executed. |
| **Features for the head** | Node, edge, or hierarchical features, or global context | Do they satisfy the readout? Is local information lost too early? |

The message function, neighbor aggregation, and update define the core computation. Neighbor aggregation has the same concerns as set pooling in [Section 4.G](sets.md#4g-sets-and-point-sets). Mean and maximum can lose degree or repeated-neighbor information. Sum aggregation with a suitable message function can distinguish more cases. [Gilmer et al., *Neural Message Passing for Quantum Chemistry*][gilmer-et-al-neural-message-passing-for-quantum-chemistry] · [Xu et al., *How Powerful are Graph Neural Networks?*][xu-et-al-how-powerful-are-graph-neural-networks]

Establish the computation graph before interpreting depth. In synchronous local propagation along one-hop edges, $L$ layers add at most $L$ hops from the features entering the module. Include global paths, earlier summaries, and hierarchical connections. Local graph attention dynamically weights existing neighbors without creating distant connections. Specify the connections or hierarchy that carry important distant relationships.

A path establishes structural reach. Many distant signals may have to pass through fixed-width node representations, causing *over-squashing*. Effective use of distant information remains a question for evaluation. [Alon and Yahav, *On the Bottleneck of Graph Neural Networks and its Practical Implications*][alon-and-yahav-on-the-bottleneck-of-graph-neural-networks-and-its-practical-implications]

**Record** computational edges and directions, message inputs, aggregation and update, number of propagation steps, sampling rules, and the node or edge feature interface.

[gilmer-et-al-neural-message-passing-for-quantum-chemistry]: https://arxiv.org/abs/1704.01212
[xu-et-al-how-powerful-are-graph-neural-networks]: https://arxiv.org/abs/1810.00826
[alon-and-yahav-on-the-bottleneck-of-graph-neural-networks-and-its-practical-implications]: https://arxiv.org/abs/2006.05205

## Starting dimensions

Use these engineering trials for training from scratch when a closer compatible baseline is unavailable. Set task-dependent coverage and confirm runtime and peak memory on the target workload.

| Architecture | Starting configuration | Nearby candidates |
| --- | --- | --- |
| graph neural network (GNN) | 2 message-passing rounds, each with node output width 128. Add a task readout without further propagation. | Width 32, 64, 128, or 256. Include 16 for tasks with few labels. Compare 2, 3, or 4 rounds only when they reach the required nodes. |

**GNN.** Two-hop interactions must suffice, and aggregation and update operations must already be specified. Width 128 is a trial. The original graph convolutional network (GCN) commonly used a hidden width of 16, with its second propagation layer producing class outputs directly. Include 16 for similar tasks with few labels. Compare only round counts that reach the required nodes. If results disappoint, first inspect edges, directions, aggregation, and sampling. More rounds can mix features excessively or compress information. When concatenating heads, the total concatenated width is the node width. [GCN authors' configuration](https://github.com/tkipf/gcn/blob/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn/train.py)
