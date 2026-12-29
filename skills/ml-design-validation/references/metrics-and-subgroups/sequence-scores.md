# Score Complete Sequences

Use this file when the final sequence's content, order, or meaning is evaluated. A sequence that only encodes extracted items, relationships, or a tree is an intermediate representation; use [item and relationship scoring](item-matching.md) for that final result.

Determine which differences make the final sequence wrong: changed units, missing content, changed order, or changed meaning. A reference is an accepted target sequence, but it may not contain every acceptable expression. This distinction determines whether reference mismatch is an error or only imperfect evidence of quality. Define the compared unit, such as a word, character, base, or event label. Fix sequence boundaries, references, and empty-output rules. Normalize only differences the task accepts. Text tokenization, case, and punctuation rules need not match the model's tokens.

Token cross-entropy and perplexity measure probabilities assigned to reference units. They do not directly assess the sequence the model produces. For the output metrics below, higher is better except for edit errors. [Perplexity][perplexity]

## Exact matches and unit overlap

Exact match counts a prediction as correct only when all units and their order match an accepted reference after permitted normalization. Use it when the entire sequence must be correct and the references cover accepted alternatives. Divide correct predictions by the evaluated example count. If unlisted alternatives can also be correct, a nonmatch alone does not establish an error.

F1 calculated from shared unit occurrences does not check their order or position. Use it when missing or extra units deserve partial credit and order need not be scored. In text evaluation this is often called token F1. Do not use it alone when a reordered sequence must count as an error.

Let \(M\) count units in the prediction and \(N\) count units in the reference. For each distinct unit value, take the smaller of its two occurrence counts; their sum is \(C\). Then

\[
F_1=\frac{2C}{M+N}.
\]

This is the harmonic mean of unit precision and recall. Repeated occurrences count separately. With several accepted references, calculate each comparison and keep the highest F1 for that example. Average example scores. Use one for two empty sequences and zero when only one is empty, unless a required evaluator specifies otherwise. These conventions also appear in the Stanford Question Answering Dataset (SQuAD) text evaluator. Do not transfer its English article removal to other sequence types. [SQuAD evaluator][squad]

When the task includes inputs with no valid answer, report their results separately from inputs with an answer. Predicting that no answer exists is a task decision. Declining because of uncertainty instead requires [abstention evaluation](selective-prediction.md). When position labels encode extracted items, use [item matching](item-matching.md); token F1 does not check each item's position and type together.

## Edit errors

When use requires recovering the supplied units in order, evaluate the changes needed to correct the output. Levenshtein edit distance is the minimum number of single-unit substitutions, deletions, and insertions needed to transform the reference into the prediction. Use equal-cost edits when each change counts as one error. If different sequences are equally correct, edits against one reference can penalize acceptable alternatives. To express errors relative to reference length, calculate

\[
\text{reference-normalized edit error}=\frac{S+D+I}{N},
\]

where \(S\) counts substitutions, \(D\) deletions, and \(I\) insertions in a minimum-edit alignment. The denominator \(N\) counts reference units. Lower is better; insertions can make the result exceed one. Keep the denominator explicit: some libraries normalize by the maximum possible distance instead of reference length. [Levenshtein distance and normalization][edit-distance]

With words as units, this is word error rate (WER); with characters, it is character error rate (CER). These choices suit speech transcription and text recognition when the intended words or characters must be recovered. For other sequence types, name the evaluated unit and normalization instead of calling every edit rate WER. If references can be empty, retain those cases and report inserted units separately unless the required evaluator defines their normalized contribution. [Word and character errors][jiwer]

Equal-cost edits do not fit every sequence comparison. If different substitutions have different consequences, use their specified costs. If a run of insertions or deletions should cost differently from separate changes, use a scoring rule that distinguishes starting a gap from extending it. Preserve the required costs and alignment scope. For complete-sequence recovery, use global alignment, which includes both entire sequences. Local alignment scores only the best-matching subsequences and can omit erroneous ends. [Alignment scores and scope][alignment]

For equal-cost edits across \(m\) sequences with nonempty references, let \(E_i=S_i+D_i+I_i\) be the edit count for sequence \(i\) and \(N_i\) its reference length. The two aggregation rules are

\[
\text{pooled error}=\frac{\sum_{i=1}^{m}E_i}{\sum_{i=1}^{m}N_i},\qquad
\text{mean sequence error}=\frac{1}{m}\sum_{i=1}^{m}\frac{E_i}{N_i}.
\]

The pooled score weights sequences by reference length; the mean sequence score gives each sequence equal weight. If each domain should have equal weight, pool edits and reference lengths within each domain, then average the domain error rates. Pooling all domains together instead gives more weight to domains with more reference units. [Domain aggregation evaluator][bengali]

## N-gram overlap

When several complete sequences can be acceptable, shared local runs can provide partial evidence of quality without requiring one exact alignment. An n-gram is a run of \(n\) consecutive units. Bilingual evaluation understudy (BLEU) rewards predicted runs that occur in references and penalizes predictions that are too short. Use it when this agreement is useful even if the runs occur at different positions. In translation, this compares shared words and phrases across different sentence constructions. It does not establish whole-sequence order or equivalent meaning. [Papineni et al., 2002][bleu-paper]

For each prediction, cap each matched n-gram count at its largest count in any accepted reference. Pool these matched counts and predicted counts across the dataset; their ratio is \(p_n\). For each prediction, select the closest reference length, choosing the shorter length in a tie. Let \(r\) be the sum of those lengths and \(c\) the total predicted length.

Include n-gram orders from 1 through \(K\). Assign each order \(n\) a weight \(w_n\). These weights must add up to one: \(\sum_{n=1}^{K}w_n=1\). Calculate BLEU as

\[
\mathrm{BLEU}=\mathrm{BP}\cdot\exp\left(\sum_{n=1}^{K}w_n\log p_n\right),\qquad
\mathrm{BP}=\begin{cases}
1,&c\ge r,\\
\exp\left(1-\frac{r}{c}\right),&0<c<r.
\end{cases}
\]

Calculate corpus BLEU from counts pooled across examples, not the mean of individual sequence scores. The unsmoothed score is zero when a required precision is zero; use zero for an empty corpus prediction. [Papineni et al., 2002][bleu-paper]

For text long enough to contain four-word sequences, start with BLEU-4: orders 1–4, equal weights of one quarter, and SacreBLEU's exponential smoothing. If every output has fewer than four tokens, fixed four-order scoring returns zero even for exact reference matches. Smoothing a present order with no matches does not fix an absent order. To retain BLEU for short text outputs, use effective-order scoring: include only orders present in the predictions, up to four, and give them equal weights. Fix this rule before comparing candidates. Preserve a specified benchmark's rules instead when required. [BLEU implementation][bleu-code]

For other discrete units, choose n-gram orders from the run lengths whose agreement matters; do not assume four units have the same significance as four words. Fix the unit definition, orders, weights, smoothing, and effective-order handling before comparison. Record the evaluator configuration. SacreBLEU reports a 0–100 score; the formula above uses 0–1. [SacreBLEU][sacrebleu]

Choose character n-gram F-score (chrF) when shared parts of words should receive credit or word segmentation is unreliable. Word-based BLEU cannot credit the shared characters inside a changed word; chrF can, because it combines precision and recall of character runs. If one changed character makes a whole symbol or identifier wrong, keep that symbol as the unit instead. The same calculation can compare runs of other discrete units when missing and extra runs matter. Do not split multi-character unit names into characters unless their parts have meaning for evaluation.

For each included order, count shared occurrences using the smaller predicted/reference count. Divide by predicted counts for precision and reference counts for recall. Let \(P\) and \(R\) be their averages over the included orders. Then

\[
\mathrm{chrF}_{\beta}=\frac{(1+\beta^2)\,P\cdot R}{\beta^2P+R}.
\]

For text, SacreBLEU's starting configuration uses character orders 1–6, \(\beta=2\), case sensitivity, and excluded whitespace. Beta above one gives recall more emphasis. Use chrF++ to add word orders 1–2 when word boundaries are meaningful and word sequences matter. Keep these settings fixed. Corpus scoring pools occurrence counts before calculating the score. The default includes orders with occurrences in both texts and returns zero when none match. With several references, it chooses a best reference per segment before pooling. Its optional epsilon-smoothing mode averages per-order F-scores instead; do not mix the two calculations. For other units, specify the orders and precision-recall emphasis for that comparison. SacreBLEU reports 100 times the formula's value. [Popović, 2015][chrf-paper], [Popović, 2017][chrf-plus], [chrF implementation][chrf-code]

Check that the evaluator preserves the chosen units and sequence boundaries. Text tokenizers can split or remove non-text symbols. For word-based evaluation, use suitable language tokenization rather than the model's subword encoding. When acceptable texts use different wording, add semantic evaluation if overlap scores would reject those alternatives.

## Reference coverage

When the reference identifies content the output should retain, evaluate how much of that content remains and which ordering matters. Recall-Oriented Understudy for Gisting Evaluation (ROUGE) uses matching units as evidence of retained content. ROUGE-1 checks those units without their order; ROUGE-2 checks adjacent pairs; ROUGE-L checks the longest common subsequence, preserving order while allowing gaps. Choose these comparisons according to whether missing units, broken local runs, or disrupted order affects usefulness. In summarization, they assess agreement with reference content without requiring an exact reconstruction. The same operations apply to other discrete sequences, but matching units need not establish matching meaning.

For one prediction/reference pair, let \(C\) count matches, \(M\) count predicted items, and \(N\) count reference items. The items are unit occurrences for ROUGE-1 and adjacent-pair occurrences for ROUGE-2. Count each match no more times than it occurs in either sequence. For ROUGE-L, use the longest common subsequence length for \(C\) and sequence lengths for \(M,N\). Then

\[
P=\frac{C}{M},\qquad R=\frac{C}{N},\qquad F_1=\frac{2P\cdot R}{P+R}.
\]

For a new text-summary comparison, start with ROUGE-1, ROUGE-2, and ROUGE-L F1, each averaged over examples. For other sequences, use the comparisons justified above. F1 also penalizes extra output; recall alone is suitable only when missed content is the objective and the output-length constraint is fixed. With several acceptable references, start with each selected metric's highest per-reference F1. Preserve prescribed variants and aggregation. Set zero when no units match; retain the evaluator's empty-sequence convention. [Lin, 2004][rouge-paper], [Multiple-reference scoring][rouge-code]

For texts with several sentences, use ROUGE-Lsum when the required comparison preserves sentence boundaries. It finds subsequence matches between sentence pairs and combines them without repeatedly crediting the same occurrence. It is not ROUGE-L on one concatenated sentence. Preserve sentence splitting. Google's ROUGE implementation offers both variants, but its default tokenizer keeps only Latin letters a–z and digits after lowercasing. Supply a suitable tokenizer for other scripts or non-text units; verify that it preserves every intended unit. Do not introduce sentence boundaries into non-text sequences unless the task defines corresponding boundaries. [ROUGE implementation][rouge], [Tokenizer][rouge-tokenizer]

High overlap can hide an error in one essential unit or dependency. Check required constraints separately when such an error makes the output unusable. For text, names, numbers, and negation can change while most words remain the same. Add semantic similarity for acceptable paraphrases; it does not independently verify facts.

## Semantic similarity

BERTScore compares contextual token representations from a fixed encoder, so matching does not require identical words. Use it when acceptable texts can express the same meaning with wording that overlap scores would penalize. Keep literal checks where exact units still determine correctness. A text encoder does not establish useful similarity for other symbol sequences; changing the encoder requires evidence that its scores match the task's notion of correctness. For a prediction with \(M\) tokens and a reference with \(N\) tokens, let \(s_{ij}\) be the cosine similarity between predicted token \(i\) and reference token \(j\). Without token-importance weights,

\[
P_B=\frac{1}{M}\sum_{i=1}^{M}\max_{1\le j\le N}s_{ij},\qquad
R_B=\frac{1}{N}\sum_{j=1}^{N}\max_{1\le i\le M}s_{ij},\qquad
F_B=\frac{2P_B\cdot R_B}{P_B+R_B}.
\]

Each token uses its best match, so several tokens can match the same token. Start with the package's language-appropriate encoder and recommended layer, without token-importance weighting. Average its F1 over examples. Preserve its multiple-reference calculation: the package separately maximizes precision, recall, and F1, so do not recompute F1 from the reported maxima of precision and recall. Keep raw scores unless the required comparison rescales them against the package's fixed baseline. Record that choice, the encoder revision, layer, and tokenizer. Scores from different configurations are not on a common scale. [Zhang et al., 2020][bertscore-paper], [BERTScore implementation][bertscore]

Check the tokenized lengths of both predictions and references against the encoder's input limit. If either text is truncated, choose an evaluation configuration that can cover the complete text and check its suitability for the task. Recompute all candidates with that configuration. Do not treat a score for the retained prefix as a complete-text score. [BERTScore length limits][bertscore]

Before using a learned metric for selection, inspect representative disagreements with reference overlap and with human judgments. Check whether it prefers correct paraphrases while rejecting changes to required facts, numbers, or negation. If it rewards unacceptable outputs, retain a separate correctness check or select another evaluator. Preserve empty-output handling rather than silently dropping failed predictions.

## Translation quality

Crosslingual Optimized Metric for Evaluation of Translation (COMET) estimates translation quality using a model trained on human judgments and inputs that include the source text. Use it to assess preservation of source meaning beyond reference-word overlap. Its training task and supported languages constrain its applicability. With reference translations, a reference-based model consumes source, translation, and reference; the documented starting checkpoint is `Unbabel/wmt22-comet-da`. Without references, choose a reference-free model that uses the source and translation. Check input requirements and record the model revision. Average segment scores; they are not probabilities of correctness. [Rei et al., 2020][comet-paper], [COMET model card][comet], [Reference-free evaluation][comet-guide]

When references are available, keep a reference-overlap score for diagnosis. Check the learned scores against human judgments of translation quality before model selection, including changed meanings and omitted content. If the score rewards unacceptable translations, retain a separate correctness check or choose another evaluator. Do not drop failed or empty translations from the scored set.

## Reference consensus

Consensus-based Image Description Evaluation (CIDEr) measures n-gram agreement across multiple references while downweighting runs common across the reference collection. Use this weighting when distinctive matches should contribute more than common ones. For image captions, several references describe each image, while collection-wide frequencies reduce the influence of generic phrases. For other sequences, first check that common runs really deserve less weight; frequency alone does not establish their importance. CIDEr-D adds clipped matches and a length penalty to reduce rewards for repetition. [Vedantam et al., 2015][cider-paper]

The Common Objects in Context (COCO) caption evaluator implements CIDEr-D under the name `Cider`. An n-gram is a run of \(n\) consecutive units. For each order \(n\), its vector \(\mathbf g_n(x)\) assigns each n-gram in sequence \(x\) this weight: its occurrence count multiplied by \(\log(L/\max(1,d))\). Here \(L\) is the number of evaluated inputs, each with its own reference set; \(d\) counts inputs with that n-gram in any reference. An input is one image in caption evaluation. Use zero for an absent n-gram. For predicted sequence \(h\), its \(m\) references in \(\mathcal R\), and length \(\ell(x)\) in evaluated units, the score is

\[
\mathrm{CIDEr\text{-}D}(h,\mathcal R)=\frac{10}{4m}\sum_{n=1}^{4}\sum_{r\in\mathcal R}
\exp\left(-\frac{(\ell(h)-\ell(r))^2}{2\sigma^2}\right)
\frac{\min(\mathbf g_n(h),\mathbf g_n(r))\cdot\mathbf g_n(r)}
{\|\mathbf g_n(h)\|\,\|\mathbf g_n(r)\|}.
\]

The minimum clips each predicted weight to its reference weight. The dot is a dot product; each norm is the vector's Euclidean length. If all weights in either vector are zero, set that comparison to zero. For COCO caption scoring, preserve equal weights for orders 1–4, \(\sigma=6\), and the factor of ten. Sigma controls the length penalty in evaluated units. Transferring the method to other units requires task-based run lengths and an acceptable length difference; six words does not imply six arbitrary units. Fix these choices before comparing candidates. Average scores over inputs. [COCO caption evaluator][cider-code]

Keep the input and reference collection used for document frequencies fixed across candidates and scoring batches. Computing these weights from one input alone gives zero weights. Preserve the evaluator's unit and reference conventions. Agreement among references does not verify every required property of a prediction; for captions, check unsupported content separately when it affects acceptance.

[edit-distance]: https://rapidfuzz.github.io/RapidFuzz/Usage/distance/Levenshtein.html
[alignment]: https://biopython.org/docs/latest/Tutorial/chapter_pairwise.html
[jiwer]: https://github.com/jitsi/jiwer
[bengali]: https://www.kaggle.com/competitions/bengaliai-speech
[perplexity]: https://huggingface.co/docs/transformers/en/perplexity
[squad]: https://github.com/rajpurkar/SQuAD-explorer/blob/master/evaluate-v2.0.py
[bleu-paper]: https://aclanthology.org/P02-1040.pdf
[bleu-code]: https://github.com/mjpost/sacrebleu/blob/master/sacrebleu/metrics/bleu.py
[sacrebleu]: https://github.com/mjpost/sacrebleu
[chrf-paper]: https://aclanthology.org/W15-3049.pdf
[chrf-plus]: https://aclanthology.org/W17-4770/
[chrf-code]: https://github.com/mjpost/sacrebleu/blob/master/sacrebleu/metrics/chrf.py
[rouge-paper]: https://aclanthology.org/W04-1013.pdf
[rouge]: https://github.com/google-research/google-research/tree/master/rouge
[rouge-code]: https://github.com/google-research/google-research/blob/master/rouge/rouge_scorer.py
[rouge-tokenizer]: https://github.com/google-research/google-research/blob/master/rouge/tokenize.py
[bertscore-paper]: https://arxiv.org/abs/1904.09675
[bertscore]: https://github.com/Tiiiger/bert_score
[comet-paper]: https://aclanthology.org/2020.emnlp-main.213/
[comet]: https://huggingface.co/Unbabel/wmt22-comet-da
[comet-guide]: https://github.com/Unbabel/COMET
[cider-paper]: https://arxiv.org/abs/1411.5726
[cider-code]: https://github.com/tylin/coco-caption/blob/master/pycocoevalcap/cider/cider_scorer.py
