# Learning Transformer Programs

Dan Friedman, Alexander Wettig and Danqi Chen, *Advances in Neural Information Processing Systems* 36, 2023.

A Transformer Program learns which named variables to read, which keys to select and which feature to write at each position. After training, a single choice replaces each learned distribution. The resulting classifier can be written as ordinary predicates, copies, sums, lookup tables and class weights. This gives an engineer a way to follow a specific prediction down to the input that contributed to it. The choice comes early: the model must be trained within this restricted architecture. The paper does not supply a conversion of an arbitrary pretrained Transformer. Even for its own architecture, a faithful exporter must reproduce several implementation details. A tie rule in the released Python generator can select a different token from the hard network. [Paper, §§3–4 and Appendix A](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf)

## From a sequence program to a learnable classifier

The Restricted Access Sequence Processing language (RASP) starts with token and position lists. A programmer can select all keys satisfying a predicate for each query, aggregate selected values and apply position-wise functions. The Tracr compiler turns a supported, human-written program into weights on a bounded domain. Friedman and colleagues reverse the direction of the search. They prescribe a small vocabulary of operations with dedicated feature slots, learn the wiring and rules from input–output examples, then print what the trained model actually uses. A human program can be a reference solution even when the learner finds a different one. [RASP, §§2–4](https://proceedings.mlr.press/v139/weiss21a/weiss21a.pdf) · [Tracr](https://proceedings.neurips.cc/paper_files/paper/2023/hash/771155abaae744e08576f1f3b4b7ac0d-Abstract-Conference.html) · [Paper, §§2–3](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf#page=3)

In an ordinary Transformer, a head can mix all coordinates of an embedding and write back into coordinates used by other heads. Here a *categorical variable* has exactly one of $k$ values in the hard model. It occupies $k$ coordinates, with a one in the active coordinate and zeros elsewhere. A read gate chooses one existing variable. If $X_{i,a}$ is variable $a$ at position $i$ and $g$ is a one-hot gate, the read is $\sum_a g_a X_{i,a}$. Its learned counterpart is a weighted mixture during training. Writing means appending a new slot. Earlier features remain available to later modules and to the classifier. A numerical variable instead occupies one scalar coordinate. A count is helpful because a normalized average of identical ones is always one, whereas their sum reports the number selected.

Figure 2 shows these addresses on the input `<bos> b 1 a 2 a 2 b`. Both learned heads can copy tokens, but their key sources differ. Figures 3–4 show the first head reading positions to retrieve a previous token. The second queries with the current letter and searches those copied values. The last `b` can thus retrieve the `1` previously preceded by `b`. At a first occurrence the fallback supplies the beginning token, whose contribution can support the unknown class. The linear classifier still combines *all* features. Figures 6–9 give less tidy solutions, including a Sort head that tests for a `1` at early output positions, and a Dyck-2 circuit that notices adjacent mismatched brackets. A local rule alone need not solve the whole task. [Figures 2–4](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf#page=4) · [Appendix A.2–3](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf#page=16)

## Construct the forward pass

The following original pseudocode reconstructs the released categorical-predicate, fixed-bias, constant-one configuration, with dropout off. Rows at the start of a sequence include a real beginning-of-sequence token (BOS). A batch uses right padding. Masking ignores padded keys and discards padded outputs. The sequence position bound $T$ includes special tokens and satisfies $3\le T\le k$ for the bias formula shown. An actual unpadded sequence has length $n\le T$. All addresses and positions below start at zero. A token vocabulary can exceed $k$ when tokens are represented by several learned codes. The synthetic one-hot token setting requires the vocabulary size to fit in $k$.

### Choose a gate, a predicate or an activation

Inputs are a vector of real logits `a`, mode `train` or `hard`, positive temperature `tau`, and independent uniform randomness in training. Operations act over the alternatives of a single row. `first_argmax` breaks exact ties by the smallest index. In stable softmax, subtract the largest logit before exponentiation. A parameter row is sampled once per complete forward call and reused across that batch. Attention and feed-forward activation rows receive separate draws at each example and position.

```text
choice(a, mode, tau):
    if mode == hard: return one_hot(first_argmax(a), length(a))
    for each alternative j:
        u = uniform_in_open_interval(0, 1)
        noisy[j] = (a[j] - log(-log(u))) / tau
    return softmax(noisy)

read(variable_list, sampled_gate, position):
    return sum(sampled_gate[a] * variable_list[a][position]
               for a in indices(variable_list))

materialize_parameter_rows(parameters, mode, tau):
    for each token and each categorical embedding slot:
        E[token, slot] = choice(parameters.embedding_logits[token, slot], mode, tau)
    for each module with input read gates:
        for each read gate r: G[r] = choice(parameters.gate_logits[r], mode, tau)
    for each attention head h and query category a:
        P[h, a, :] = choice(parameters.predicate_logits[h, a, :], mode, tau)
    return E, G, P
```

Each predicate row picks one **key value for each query value**. Several query values may pick the same key value, and many positions may contain it. There is no column constraint or inverse permutation. The release uses finite frozen identity logits (positive 10 on the diagonal and negative 10 elsewhere) in its synthetic token embedding, so a noisy, soft sample from those rows can differ from an exact identity lookup in training. Positions are fixed one-hot vectors. For larger vocabularies it learns a product of categorical codes. Its word-vector initializer projects 300-dimensional Global Vectors for Word Representation (GloVe) to the requested width by a fixed Gaussian random projection when widths differ. Uncovered words get random initial vectors. Neither operation preserves a general pretrained encoder’s function. [Input and read parameters](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/models/programs.py#L94-L295) · [Word-vector initializer](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/utils/data_utils.py#L660-L690)

### Copy one categorical value or sum the matching numerical values

Inputs are `C` (categorical arrays of $k$-vectors) and `D` (numerical arrays of scalars), as they stood on *entry* to the block, the sampled gates and predicate, and the current example’s valid positions. `allowed(i)` contains valid keys, restricted to $j\le i$ in causal mode. BOS at 0 is always valid. `b[d]` is the released fixed relative bias for offset $d=j-i$: $b[0]=-2$, $b[d]=-(d-1)/(T-2)$ for $d>0$, and $b[d]=-(|d|-1)/(T-1)$ for $d<0$. `alpha` is a positive attention-logit scale, default $\sqrt{k}$. Compact array indices below retain the original position $j$.

```text
head(h, C, D, G, P, mode, tau, valid_positions):
    for each position i in valid_positions:
        Q[i] = read(C, G[h.query], i)
        K[i] = read(C, G[h.key], i)
        V[i] = read(C if h.kind == categorical else D, G[h.value], i)
    for each valid query i:
        J = allowed(i), in ascending original position order
        for j in J: s[j] = dot(Q[i] @ P[h], K[j])
        if h.kind == numerical:
            out[i] = sum(s[j] * V[j] for j in J)
        else:
            mass = sum(s[j] for j in J)
            s[0] += max(0, 1 - mass / (mass + 1e-10))
            a = choice([(log(s[j] + 1e-20) + b[j-i]) / alpha for j in J],
                       mode, tau)
            out[i] = sum(a[t] * V[J[t]] for t in indices(J))
    return out
```

At hard evaluation $s[j]$ is 0 or 1 before the BOS correction. With no match the categorical head copies $V[0]$. A numerical head returns zero. With several matches the numerical head sums *every* matching value, including self. The hard fixed-bias categorical head prefers a matching non-self position over self. Adjacent left and right keys tie at zero bias and the earlier position wins. At larger equal distances the release’s two ramps differ slightly, favoring the left. Appendix A.1 describes a multiplicative distance bias on binary scores; the release applies log plus bias and divides by the attention scale before sampling. The two descriptions also differ as smooth functions at nonbinary inputs. [Appendix A.1–2](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf#page=15) · [Fixed bias](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/models/programs.py#L435-L472) · [Head computations](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/models/programs.py#L577-L691)

### Append the results and classify

Inputs are one batch of sequences, sampled global rows `E,G,P`, trained feed-forward and classifier weights, a declared ordered class list with at least one allowed output class. Use the checkpoint’s forbidden-class sentinel (the release uses $-10^{30}$ and assumes allowed scores exceed it). Each example has an original-position mapping, a pooling width `Bwidth` equal to the padded tensor width, and distinct source and target masks. A fully connected multilayer perceptron (MLP) reads $\ell$ variables of one type in the specified order, with repetitions allowed. Its output is always one categorical variable. The reconstruction uses the release’s default rectified linear activation, $\operatorname{ReLU}(u)=\max(u,0)$. Pooled classification below assumes bidirectional attention. `mean` pooling here includes valid special tokens.

```text
forward(batch, parameters, mode, tau, task):
    E, G, P = materialize_parameter_rows(parameters, mode, tau)
    for each example x at original batch index e:
        C = [E[x, a] for each token embedding slot a] + [one_hot(position, k)]
        D = [ones_at_valid_positions]
        for each block in order:
            hc = [head(h, C, D, G, P, mode, tau, valid(x)) for categorical h]
            hn = [head(h, C, D, G, P, mode, tau, valid(x)) for numerical h]
            Cmid = C + hc                 # append whole variables in head order
            Dmid = D + hn
            added = []
            for f in categorical-input MLPs followed by numerical-input MLPs:
                source = Cmid if f takes categories else Dmid
                for each valid i:
                    u = concatenate(read(source, G[r], i) for r in f.reads)
                    logits = f.W2 @ ReLU(f.W1 @ u + f.b1) + f.b2
                    new[i] = choice(log_softmax(logits), mode, tau)
                append this new array as one variable in added
            C = Cmid + added
            D = Dmid
        for each valid i:
            z[i] = concatenate(all C variables at i, all D scalars at i)
            raw[e,i] = z[i] @ parameters.U
        if task == pooled:
            raw[e,0] = sum(raw[e,i] for i in valid(x)) / Bwidth
        for each valid output row i: set forbidden columns in raw[e,i] to the sentinel
    return raw, original example and position indices

predict(batch, frozen_parameters, task):
    scores, mapping = forward(batch, frozen_parameters, hard, unused, task)
    if task == pooled: return the first highest allowed label at scores[e,0] for each e
    return the first highest allowed label in each requested original row scores[e,i]
```

If two count heads operate in the same block, one cannot sum the other’s newly written counts. A later head can do so. For a sequence `[BOS,a,a,b]`, equality on token categories with value one gives hard counts $[1,2,2,1]$. A numerical-input MLP reading the count twice may label the repeated pair $(2,2)$ as category 0. Only diagonal pairs can occur for that read. A classifier weight for category 0 supplies one contribution per repeated token, in addition to the existing token, position, count and other features. An MLP that reads numerical inputs still writes to $C$, so its category is available to a later key or query. The caller produces one label per requested token or one label per sentence, without requiring target labels. [Block ordering](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/models/programs.py#L888-L918) · [Final forward and pooling](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/models/programs.py#L1062-L1088)

## Train the relaxed network and choose one hard model

The gates and predicate rows define independent categorical distributions over architecture choices. Each forward draw also relaxes internal row selections and MLP outputs. At finite temperature these can mix values. Sending the temperature toward zero makes a *noisy draw* increasingly one-hot, but leaves randomness in which alternative wins. Deployment instead takes the maximum learned weight in each row with no Gumbel noise. The continuous MLP weights and classifier are learned jointly with the logits of these distributions. The final classifier retains real numbers. [Paper, §3.2](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf#page=5)

Inputs are fixed train and validation splits, targets or an ignore marker at each position, architecture configurations and seeds, a positive number of draws $S$, optimizer state and a temperature schedule. Each example must have at least one supervised position (row zero only for sentence classification). `forward` returns unmixed example IDs and token positions. Adam is the adaptive moment estimation optimizer. The reproducible caller below uses validation-only selection. The historical in-context experiment selected among five seeds by **test loss**, according to Appendix B.1. Hardening at the final epoch follows the released program path. The nonfinite-gradient check below is a tutorial safeguard. After backpropagation the release checks whether its loss is a not-a-number value.

```text
train_and_choose(configs, seeds, train, validation):
    candidates = []
    for cfg in configs, seed in seeds:
        initialize gate/predicate logits, MLP weights and classifier with random asymmetry
        initialize embeddings as configured, set MLP biases to zero
        keep fixed position table, any frozen token logits, and ones outside the optimizer
        opt = fresh Adam state on trainable parameters; tau_epoch = geometric schedule
        for epoch in 0 .. epochs-1:
            batches = reshuffle(train, seed and advancing random state)
            # inclusive geometric steps from this epoch's temperature to the next;
            # the final epoch holds the final temperature throughout
            temps = geomspace(tau_epoch[epoch], tau_epoch[min(epoch+1, epochs-1)],
                              count(batches))
            for batch, tau in paired order:
                clear gradients
                for s in 1 .. S:
                    scores, ids = forward(batch, parameters, train_mode, tau, task)
                    for example e in ids:
                        I = supervised original positions for e
                        l[e] = mean(-log_softmax(scores[e,i])[target[e,i]] for i in I)
                    draw_loss[s] = mean(l[e] for e in batch)
                loss = mean(draw_loss)
                backpropagate(loss)
                if loss or gradients are nonfinite: abort before an optimizer update
                optionally clip joint gradient norm if configured
                update trainable parameters and Adam moments once
        hard = deterministic interpretation of final parameter rows by choice(..., hard, ...)
        val_predictions = predict(validation, hard, task)
        save (validation_metric(val_predictions, validation.targets), hard) as a candidate
    pick best candidate by predeclared validation metric, breaking ties by fixed input order
    return its frozen parameters, masks, vocabularies and input/output conventions
```

The released default token loss averages supervised losses *within each example*, then over examples, then over draws. It reports accuracy by pooling valid target positions. An example with one loss of 2 and one with three losses of 0 give training loss 1, whereas a mean over all four tokens gives 0.5. A second draw changes the noisy networks, not the denominator for sequence length. Gradients from a head arrive at its selection logits through the relaxed row and also at the classifier through that feature. At the first update, fixed one-hot positions and the constant ones cannot move. Random trainable output weights allow gradients toward earlier choices unless the available alternatives give the same downstream value or an activation saturates. A lower temperature sharpens choices while making some of these gradients very small. Logging evaluation with dropout disabled alone does not switch the release’s sampler to hard argmax.

Appendices B.1–2 give Adam, rate 0.05, batch 512, 250 epochs, one draw per update and geometric annealing from 3.0 to 0.01. Those are historical small-task settings. The released induction shell recipe instead specifies 500 epochs. A fair rerun fixes which recipe is under comparison and keeps the test set outside configuration selection. If continuing training, persist continuous weights, optimizer moments, temperature position, sampler and batch-order random state. A printed program has discarded the logits’ margins and optimizer state. It suffices for prediction, not exact training continuation. The release saves a model state dictionary for decompilation rather than that full restart state. [Training loop](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/run.py#L131-L275) · [Hard evaluation caller](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/run.py#L411-L494) · [Appendix B](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf#page=18)

## Turn hard weights into a program that returns the same result

A faithful export has two parts. At build time compute address choices and tables. At prediction time evaluate categorical predicates and look up features, then sum their contributions to every class. A categorical variable of value $a$ contributes its row $U_{v,a,:}$. A scalar $d$ contributes $d U_{v,:}$. This decomposition is exact over real arithmetic for a linear classifier. Its usefulness extends beyond a debugger. For two classes $c_1,c_2$, subtracting their weights feature by feature explains their score difference on the actual input.

Inputs are the frozen parameters and their fitted input vocabulary, special tokens, preprocessing, class order and masks. The generated operations below use the same $T$, relative-bias table, index order and non-self rule as the hard network above. `domains` holds inclusive integer ranges or finite sets in the hard model. `Bwidth` is the neural pooling denominator if exact pooled logits are requested. A budget limits the number of table rows materialized. A lookup outside its declared domain is an error. This is a portable export specification with a conservative domain check, rather than a verbatim description of the released generator.

```text
export(hard, T, table_row_budget):
    freeze token-to-codes by per-slot first_argmax; store positions and constant ones
    domains[each categorical input] = {0,...,k-1}; domains[ones] = {1}
    rows_left = table_row_budget
    for block in layer order:
        for h in heads reading block-entry variables:
            record argmax source addresses for query, key, value
            record target_key[a] = first_argmax(h.predicate_logits[a,:]) for each a
            if h is categorical: domains[h] = domains[h.value_source]
            else: domains[h] = integers 0 through T * max(domains[h.value_source])
        for f in MLPs in block order:
            r = ordered addressed inputs selected by first_argmax of f's gates
            A = distinct addresses in r, in first-occurrence order
            rows = product(size(domains[a]) for a in A)
            if rows > rows_left: stop export and report the required bound
            rows_left -= rows
            for tuple t in Cartesian product of domains over A:
                assign t's values to A; reconstruct all occurrences in r from that assignment
                u = concatenate(one_hot(value,k) for each categorical occurrence in r)
                    if categorical-input, else vector of ordered scalar occurrences
                F[t] = first_argmax(f.W2 @ ReLU(f.W1 @ u + f.b1) + f.b2)
            emit f's table on A; domains[f] = set of outputs in F
    serialize embedding codes, address/predicate lists, MLP tables, bias entries,
              classifier rows, output classes, masks and task conventions
    return program

run_export(program, unpadded_input, Bwidth, task, requested_positions):
    validate special tokens, length, input vocabulary or frozen unknown mapping
    initialize categorical token and position IDs and numerical ones at original positions
    for each block:
        for each head using only block-entry variables:
            for each valid query i:
                J = allowed(i) in ascending order
                M = [j in J where key[j] == target_key[query[i]]]
                if numerical: result[i] = sum(value[j] for j in M)  # zero if empty
                else:
                    j = 0 if M is empty else first member of M maximizing b[j-i]
                    result[i] = value[j]
        append heads to their typed lists
        for each MLP using only its typed post-attention list:
            look up its output at each i by the tuple of distinct addressed values
        append MLP outputs to the categorical list in neural order
    for each valid i and class c:
        score[i,c] = sum(U[v,code[v,i],c] for categorical v)
                   + sum(number[v,i] * U[v,c] for numerical v)
    if task == pooled:
        score[0,:] = sum(score[i,:] for valid i) / Bwidth
        rows = [0]
    else: rows = requested_positions in the caller’s order
    for i in rows:
        set forbidden columns in score[i,:] to the neural sentinel
        labels[i] = first highest allowed class in score[i,:]
    return rows, score[rows,:], labels[rows]    # before any display-only overrides
```

The build-time bound follows by induction. With counts starting at one, a head summing at most $T$ nonnegative values bounded by $B$ produces an integer in $[0,TB]$. Two nested sums admit $T^2$. An $\ell$-input lookup costs at most $k^\ell$ categorical rows, or the product of the distinct numerical input-domain sizes. Repeated addresses use one logical axis, even though the original MLP still receives both copies of the input. For a legal domain, grouping rows with the same result and choosing a default for the most common output preserve the function *inside that domain*. The bound may be too large to print. Reducing it requires proof that omitted inputs are unreachable, or keeping the original frozen MLP evaluation as a separately identified runtime dependency.

The proof of model-to-program equivalence proceeds in execution order. Identical input encodings yield identical hard keys, queries and values. Identical masks and tie rules therefore produce identical head outputs. Each MLP table includes the current tuple and uses the original hard output for it. Induction over the blocks gives identical feature values, hence identical real-arithmetic logits with the same classifier. Finite precision, file serialization and summation order can change a near tie. Compare class ordering and margins as well as numerical tolerances on raw scores. A faithful summary of a *wrong* solution also returns the wrong answer.

### Four places to check in the public export

| Boundary | Observable consequence and correction |
| --- | --- |
| Self competes with another match | Take $T=6$, query $i=1$, and matching positions $[1,4]$ with distinct values. The hard network prefers 4 because its non-self bias exceeds $-2$. The emitted helper assigns cost 2 to self (number of matches) and 3 to position 4, so copies position 1. With classifier rows giving opposite labels to the two copied values and other contributions zero, this changes the label. Use the actual fixed bias on valid matches in both paths. A sole match at position zero and an empty row both copy zero in the emitted helper. Neither case means dropping that position’s value. |
| Numerical lookup domain | At zero-based layer $l$, the public numerical MLP exporter enumerates integers from 0 up to, but excluding, $T(l+1)$. A first-layer count can reach $T$ if every valid position matches, and later nested sums can rise quadratically or higher. A compressed default may accidentally be correct for an omitted value. Compute an inclusive bound from the selected value dependency before making an equality claim. |
| Allowed outputs and boundary markers | The code generator defaults to removing unknown and padding classes, while the induction script permits the unknown label and its export caller does not forward the output-mask setting. The emitted tagging wrapper also forces an initial `<s>` and a final `</s>` when present. Reproduce the model’s allowed classes and distinguish raw predictions, supervised rows and display-only boundary tokens. Record how unknown input words map before calling the exported program. |
| Sentence pooling | The tensor model masks padding to zero and divides by the full padded width at its classification position. The public program averages over its unpadded input. With bidirectional attention, identical valid features, a bias-free linear classifier, the same allowed classes and positive lengths, this positive common scale preserves the winning class in exact arithmetic. Logits and probabilities can differ. For identical scores, divide by the original padded width in both paths. |

These are static, constructive checks of the public revision. They establish circumstances in which the implementations can disagree. They do not measure how often those cases occur in the fitted models. The paper’s demonstrations use generated Python along with classifier weights and, for learned vocabularies, embedding tables. Shipping the printed predicates alone omits part of the model. [Selection helper](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/utils/code_utils.py#L81-L122) · [Numerical table generation](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/utils/code_utils.py#L402-L479) · [Output handling](https://github.com/princeton-nlp/TransformerPrograms/blob/59970de542e14406d8f3d01bbd30097276959865/src/utils/code_utils.py#L725-L938)

## What the experiments establish

| Experiment | Published finding in the supplied 24-page paper | What can be inferred |
| --- | --- | --- |
| Causal letter–number lookup, §4.1, B.1 | A two-layer, one-head-per-layer attention-only model achieved perfect held-out accuracy for the short sequences studied. The authors sampled 20,000 sequences and tried five initializations. | The extracted two-head circuit retrieves a prior binding. Test-loss selection makes this weaker evidence for performance on an independently untouched test set. It gives no guarantee for unseen lengths. |
| Seven short algorithmic tasks, Table 1 | Token accuracy (%) was 99.79 Reverse, 100.00 Histogram, 98.40 Double Histogram, 99.83 Sort, 75.69 Most Frequent, 99.30 Dyck-1 and 99.09 Dyck-2. Synthetic examples were unique with 16,000/2,000/2,000 train/validation/test splits. Vocabulary and length were small, using $k=8$ or 16. | Validation-selected architectures and seeds often solve these bounded instances well. Token accuracy can conceal sequence failures. The longer/larger settings in Figure 10 retrain models at the new bounds. Their lower accuracy measures difficulty at larger scale, not a train-short/test-long experiment. Standard Transformers usually fare better there. |
| Counting operations, Tables 1 and 3 | The best categorical-only models score 83.20 on Histogram, 55.89 on Double Histogram and 64.13 on Most Frequent. Their mixed numerical/categorical counterparts score 100.00, 98.40 and 75.69. Categorical-only Sort reaches 99.99. | Supplying a sum over matches makes a count directly available and plausibly helps counting tasks. The grids select different capacities and wirings. These differences do not isolate the effect of replacing a particular head with a counter at fixed cost. |
| Reverse initialization, Appendix C.3, Table 5 | With context and vocabulary sizes both 16, three random-start token accuracies were 23.2, 23.6 and 24.1. Supplying both heads’ correct reads and predicates plus the MLP reads yielded 99.9, 99.9 and 80.8. Omitting just the MLP read initialization gave 95.1, 94.1 and 95.3. All runs learned MLP internals and the classifier. | The constructive solution retrieves the end position, computes end minus current position, then copies the corresponding token. Its existence rules out insufficient representational capacity for that bounded construction. The intervention implicates finding useful wiring. It does not uniquely establish a local-minimum mechanism or guarantee success from correct wiring. |
| Named entity recognition, Table 2 | On the filtered English CoNLL-2003 benchmark, the entity-level F1 score (harmonic mean of precision and recall) was 76.1 for the program, 70.5 for the conventional Transformer and 66.2 for a unigram baseline. Program precision/recall were 81.0/71.8. Section 4.3 gives a 10,000-word vocabulary. Appendix B.3 specifies at most 30 original words plus boundary markers, GloVe initialization and validation selection across three seeds. | A context head can promote a location tag after a preposition, as Figure 7 shows. This particular validation-selected system outperformed the reference. Initialization, categorical compression, architecture search, regularization and training duration could all affect the comparison. The unfiltered corpus counts in §4.3 are not verified filtered split sizes. |
| Sentence classification, Appendix C.4, Table 6 | For question type, movie-review sentiment, subjectivity and news topic, the program achieves 85.6, 77.9, 93.0 and 90.8% versus 88.6, 77.2, 92.3 and 91.7% for the standard model. The separately posted seven-page supplement instead gives 85.2 vs 87.72 on question type and reports five-seed means. | Use the edition and selection protocol together. In Figure 13 the token “world” has location-favoring lexical features, but attention to early words supplies numerical-question evidence; the final class pools contributions from all positions. A token’s winning class need not be the sentence’s. |

The RASP comparison uses the authors’ stated search over layer and head counts. The standard reference uses hidden dimension 256, rate 0.0003, batch 50 and up to 100 epochs with validation checkpoint selection. These are different optimization budgets from the program recipe. Figure 10 lacks seed-variation bars. Table 4 gives a different measure of usability: the best Dyck-1 program shrinks from 9,975 to 892 formatted lines under static compression, and Histogram from 324 to 160. Neither a high token score nor a shorter file establishes that a reader can explain every mistake. Figure 12’s head-source fractions do show where to start tracing dependencies. [Main results, Tables 1–2](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf#page=7) · [Main appendix, Tables 3–6](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf#page=20) · [Separately posted supplement](https://papers.nips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Supplemental-Conference.pdf#page=6)

## Adapt a deployed program to use repeat counts

Consider a short, bidirectional token tagger for bounded symbolic sequences. The label at each ordinary symbol sometimes depends on whether that exact symbol has appeared more than once anywhere in the input. Its fitted categorical program already encodes local context. The proposed change appends one explicit count at the **final classifier**, so it cannot alter the old heads or their lookup domains. The proposed feature counts equal input symbol IDs. A numerical head summing ones with an identity predicate implements that count if one readable categorical variable uniquely encodes the ordinary symbols and the head excludes boundaries or gives them distinct codes irrelevant to ordinary queries. If both `a` and `b` share one code, such a head counts `[a,b,a]` as $[3,3,3]$. The external feature reads the still-available symbol IDs and gives $[2,1,2]$. For complete row-wise equivalence, both paths must return zero at boundary queries, or those rows must be excluded from comparison. The external feature explicitly assigns zero there. It adds no new evidence when the original features already suffice.

Inputs are a frozen, validated program `base` with an ordered tag vocabulary and access to its raw scores, a maximum number of valid positions, labels on ordinary tokens, and separate training, validation and test examples. Here the task is bidirectional token tagging. Boundaries are excluded from the new counts and from supervision, and `base` still receives them. Class masks, preprocessing, ordering and boundary formatting are inherited. All relevant symbols have stable identifiers. The only trainable state is a vector $w$ with one coefficient per permitted class. The first trial uses the exact original input symbol ID available to the base.

```text
extend(base):
    freeze every old parameter and table; preserve the base's input conventions
    w = zero_vector(number_of_allowed_classes)
    return base, w

extended_logits(x, base, w):
    rows, old, _ = run_export(base, x, width_of_x, token, all valid positions)
    index old by its returned original position rows; retain all ordered class columns
    out = copy(old)
    freq = empty integer map, default zero
    for each ordinary valid position j: freq[x[j]] += 1
    for each valid position i:
        count[i] = freq[x[i]] if i is ordinary else 0
        out[i,allowed] = old[i,allowed] + count[i] * w
        keep originally forbidden classes suppressed
    return out, count, rows

fit_and_apply(base, train, validation, test, candidate_rates, Usteps):
    for rate in candidate_rates:
        base, w = extend(base)
        opt = fresh Adam(w, rate, zero moments)
        for next batch in same fixed schedule through Usteps updates:
            compute extended_logits for each sequence
            loss = mean over examples of mean cross_entropy on its supervised tokens
            differentiate loss with respect to w only; update w and its optimizer state
        predict the validation tags with extended_logits and save the metric and w
    select w by the validation metric across rates, fixed order on ties
    freeze the selected w together with the unchanged base
    test_predictions = []
    for x in test:
        logits, counts, rows = extended_logits(x, base, w)
        map each requested original position through rows
        append the resulting sequence of allowed-class argmaxes to test_predictions
    return test_predictions
```

At conversion $w=0$ preserves every finite old logit, including logits at singleton types. Only $w$ can move on the first update. Its gradient is the example-weighted mean of $c_i(p_i-y_i)$, where $c_i$ is the new count, $p_i$ the old softmax and $y_i$ the target one-hot row. For one supervised token of count 2, two equally likely classes and target class 2, the gradient is $(1,-1)$. The optimizer moves the weights in opposite directions; symmetry of the initial zero rows does not block this change. All old gates, embeddings, tables and normalization conventions stay fixed throughout. Positive counts can now change every ordinary token’s logit; a bidirectional pooled head would require a separately specified aggregation.

For a first, unmeasured budget, compare the unchanged program, the added frozen-zero column, and the fitted column on identical splits, length and repeat-count strata. As a capacity control, fit an equally sized class-bias vector with constant feature one. Give each fitted arm the same 100 updates per trial, same examples, and three constant Adam rates (0.001, 0.003 and 0.01), no warmup or decay. The starting rates, duration and budget are tutorial choices. If high counts dominate updates, test the normalized count $c_i/T$ in both training and serving, with the same retuning budget for comparable fitted arms. If validation improves only on already frequent symbols, inspect type-held-out and repeat-controlled evaluation before use. Reject the feature if it fails the predeclared task metric or a necessary rare-symbol constraint. No benefit was measured here.

A frequency map takes one pass to build and one to read, $O(n)$ time and at most $O(\min(n,|V|))$ entries, plus $O(nK)$ work to add $K$ class scores. A frozen base allows caching its training logits; charge their forward computation and storage to both fitted arms. A causal tagger that predicts before seeing the suffix cannot use this full-sequence count. It would need a prefix update in time order and a matching training experiment. If distinct raw symbols have already collapsed to an unknown identifier, this count measures repeats of that identifier; the proposed mapping cannot recover the lost distinctions.

## Where the method runs out of room

The classifier is most attractive when the input alphabet, context, output contract and acceptable inspection effort can be stated up front. Pairwise attention costs $O(n^2)$ score entries per head. A dense categorical representation also pays for $k$ coordinates per slot and projection/application costs; every layer increases the final width. Soft training retains activations for gradient computation. Averaging $S$ independently sampled forwards multiplies forward work, and retaining their graphs until the joint backward pass increases peak memory. Under a fixed budget, count validation across seeds and the offline cost of enumerating tables as well as training updates. Hard Python evaluation replaces neural MLPs with lookups but the released list-based selection still scans keys for each query. Easy inspection does not imply lower latency.

When the issue is a class of predicates, changing temperature cannot enlarge the hard hypothesis space. For instance, a single row selecting one target key cannot express “attend to every smaller category” for a query with several smaller values. Appendix A.4 discusses learning independent binary entries in the predicate matrix and reports similar preliminary performance with less readable rules. For an ordered alphabet a fixed less-than numerical selector could instead count lower-valued items directly, provided the category ordering is meaningful and ties are separately handled. That modification changes the architecture and supervision comparison and cannot be inferred from a Sort score. Free real-valued numerical embeddings remove the finite-integer premise that made lookup enumeration cheap; quantization would introduce a new approximation.

For an existing unconstrained language model, an orthogonal slot cannot generally be identified for each mixed feature, and a soft weighted average need not equal any single copied value. A distinct later approach from Huang and colleagues starts from small trained Transformers, reparameterizes under assumptions about layer normalization, and seeks smaller sufficient programs through interventions and simplification. A successful extraction on its algorithmic tasks is evidence for that setting. It does not transfer a blanket exactness guarantee to large pretrained networks. [Appendix A.4 and §6](https://proceedings.neurips.cc/paper_files/paper/2023/file/995f693b73050f90977ed2828202645c-Paper-Conference.pdf#page=18) · [Later paper](https://arxiv.org/abs/2602.08857v2) · [Author method and failure cases](https://lacoco-lab.github.io/home/decompiling_transformers/)

This study reconstructs the supplied paper and a specified public implementation. The numerical examples trace the operations by hand. The reported benchmark results belong to the authors. Sources and visual inspection
