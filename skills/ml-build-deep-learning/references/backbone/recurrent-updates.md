# Recurrent networks and state updates

## Starting point

Choose recurrence when a shared state update and a bounded state fit the use case. Set direction, reset boundaries, state size and which states reach the readout. Check that training and streaming use the same history.

## 4.D Recurrent networks and state updates

A recurrent network writes information into a state and updates it when the next input arrives. Specify the update and the rules for maintaining state.

| Decision | Possible choices | What to check |
| --- | --- | --- |
| **Update cell** | Simple recurrence, gated recurrent unit (GRU), long short-term memory (LSTM), or an explicit task-specific update | Can the rule maintain the required information? What does one update cost? |
| **Direction** | Unidirectional, or bidirectional when the full input is available | Information boundary and whether prediction can wait for the entire input. |
| **State to save** | Hidden state, cell state, and auxiliary caches | Shape per layer, direction, and entity. |
| **Initialization and reset** | Fixed, learned, or context-generated initial state, with explicit reset boundaries | Do independent samples or entities inadvertently share history? |
| **Features supplied to the head** | Features at each position, state at a specified position, or final state | Does this satisfy the readout? Are local details still accessible? |
| **Length and continuous execution** | Valid lengths, masks, chunked recurrence, or stepwise updates | Does padding update the state? Does the state belong to the correct entity? |

A standard GRU keeps the hidden state $h$. A standard LSTM keeps both hidden state $h$ and cell state $c$. In a projected LSTM, the hidden state can have projection width while the cell state retains the internal width. Count their dimensions separately. [Sak et al., projected LSTM][sak-et-al-projected-lstm]

Finite state compresses history. If the head must locate a specific past object or event, decide whether the final state suffices or positionwise features must be retained.

For a fixed-size recurrent cell, one incremental update costs the same regardless of history length. For a full sequence, each time step needs the preceding state. Standard recurrence cannot parallelize across positions as a convolution or attention layer can. Estimate full-sequence time at the actual length, batch size, and hardware.

**Record** the cell, directions, state shapes, initialization and reset, exposed features, and full-sequence and incremental procedures.

[sak-et-al-projected-lstm]: https://arxiv.org/abs/1402.1128

## Starting dimensions

Use these engineering trials for training from scratch when a closer compatible baseline is unavailable. Set task-dependent coverage and confirm runtime and peak memory on the target workload.

| Architecture | Starting configuration | Nearby candidates |
| --- | --- | --- |
| recurrent neural network (RNN), gated recurrent unit (GRU), or LSTM | One recurrent layer with hidden width 128 per direction. | Width 64, 128, or 256. One or two layers. |

**RNN, GRU, or LSTM.** Choose the cell first. Use a single direction when future inputs are unavailable. One recurrent layer can already pass state along the sequence. A second adds processing at each time step. Width 128 is a trial. With two directions, concatenation usually gives the next module $2\times128=256$ features. Set the interface accordingly. If long-range dependencies fail, inspect state resets, visible history, and truncation of backpropagation.
