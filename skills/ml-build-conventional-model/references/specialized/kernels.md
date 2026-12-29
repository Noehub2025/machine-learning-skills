# Fit a kernel predictor

Chapter VIII · [§1](selection.md) · [§2](additive.md) · [§3](factors.md) · [§4](groups.md) · **§5** · [§6](rules.md) · [§7](review.md)

Check similarity requirements in §5.2. For ridge use the penalty convention in §5.3 and the bandwidth trial at the end of §5.4. For margins use §5.5. Investigate approximation in §5.6 when exact fitting exceeds budget.

Reported checks used scikit-learn 1.7.1 unless specified.

## 5. Does an existing similarity measure warrant a fitted kernel model?

### 5.1 One similarity table can define different estimators

Fix the representation and eligible training records. If a local constant estimator shows persistent boundary bias and the neighborhood contains enough independent directions, first compare local linear estimation. Consider a global kernel model when several regions need to inform a stable nonlinear response surface jointly or an explicit linear representation still yields inadequate classification margins. Check the algorithm's mathematical requirements before using a domain-specific similarity as a kernel.

Let $(x_i,y_i)$ be training records, $x$ the query, $k(x,x_i)$ the similarity, and $N(x)$ the eligible neighborhood. Here $f$ denotes a regression value or classification score.

| Estimator | During training | At each query | First limitation to check |
| --- | --- | --- | --- |
| Linear model on a fixed mapping | Fit coefficients $\beta$ on the given $\phi$ | Evaluate $\phi(x)^\top\beta$ | Whether the mapping already expresses the required relationships |
| Normalized kernel smoothing | Select bandwidth, truncation rule, and observation weights | Average over $N(x)$ using nonnegative similarities and observation weights | Total weight, local bias, independent sources |
| Local linear regression | Specify neighborhoods, fitting weights, and slope penalty | Fit a local line in coordinates $x_i-x$ and return the intercept | Local rank, extrapolation, noise amplification |
| Kernel ridge regression | Jointly fit all training records under regularized squared loss | Sum query-to-training kernel values multiplied by fitted coefficients | Kernel validity, regularization, storage, and solution |
| Kernel support vector regression | Fit a regression function with an error tolerance band | Evaluate and combine kernel values against support vectors | Whether the tolerance suits the target and how far the support set shrinks |
| Kernel support vector classification | Jointly fit a decision boundary with a margin penalty | Compute kernel values against support vectors and recover classification scores | Support vector count, class weights, and the distinction between scores and probabilities |

A boundary calculation for local linear regression in [Chapter VII §5.3](../neighbors/local.md#53-measure-extrapolation-and-noise-amplification-with-equivalent-weights) rules out a common misdiagnosis. A line with intercept fitted through $(1,0),(2,1)$ predicts $-1$ at 0 with equivalent response weights $(2,-1)$. Both fitting weights can be positive. **Negative response weights alone cannot identify a global kernel expansion.** Establish which parameters a single fit fixes, which coefficients each new query recomputes, and which requests a change in one response affects.

### 5.2 Establish whether a similarity can serve as a kernel

Let $K_{ij}=k(x_i,x_j)$. Standard real-valued kernel ridge regression and the convex kernel support vector machines below require a symmetric kernel with a positive semidefinite Gram matrix on every finite input set. That is, $c^\top Kc\ge0$ for every real vector $c$. If the kernel is an inner product in a common feature space, the quadratic form is $\|\sum_i c_i\phi(x_i)\|^2$. Individual kernel values may be negative. Entrywise nonnegativity, even with all rows summing to one, cannot ensure positive semidefiniteness. See [Hofmann, Schölkopf, and Smola (2008)](https://doi.org/10.1214/009053607000000677).

For a counterexample, take $K=\begin{pmatrix}1&2\\2&1\end{pmatrix}$. Row normalization defines a meaningful smoother. Yet for $c=(1,-1)^\top$, $c^\top Kc=-2$, disqualifying the kernel for the standard methods above. Enough diagonal regularization may let a solver succeed without removing this counterexample to the original similarity.

| Similarity source | Verifiable construction | Changes requiring review |
| --- | --- | --- |
| Fixed vectors, text, or embeddings | Inner products after a common mapping. Normalizing each nonzero vector first gives a cosine kernel | Treatment of zero vectors, pair-specific column deletion or rescaling |
| Groups or multiple field blocks | A same-group indicator is a one-hot inner product. Nonnegative weighted sums preserve valid kernels. Entrywise products correspond to tensor product mappings | Pair-specific denominators or weights. For input-dependent weights, check for a common construction such as $a(x)k(x,z)a(z)$ |
| Fixed Euclidean representation | Gaussian radial basis function kernel $k_\gamma(x,z)=\exp(-\gamma\lVert x-z\rVert^2)$, $\gamma>0$ | Substitution of an arbitrary domain distance or query-specific bandwidth estimation |
| Neighbor graph or external score table | A common vector matrix $Z$ gives a positive semidefinite training matrix $ZZ^\top$ | Retaining only the nearest points in each row changes the matrix and can break symmetry. Define the mapping from new queries to training points too |

For a symmetric nonnegative function $D$ with $D(x,x)=0$, check conditional negative definiteness to establish whether $\exp(-\gamma D)$ is a valid kernel for **every** $\gamma>0$. Whenever $\sum_i c_i=0$, require $\sum_{ij}c_i c_jD(x_i,x_j)\le0$. This addresses the question more directly than the triangle inequality. For $D=\|x-z\|^2$, the left side reduces to $-2\|\sum_i c_i x_i\|^2$. Squared geodesic distance requires a new proof. See [Feragen, Lauze, and Hauberg (2015, Theorem 5)](https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Feragen_Geodesic_Exponential_Kernels_2015_CVPR_paper.pdf) for the equivalence with continuous $D$.

Check row and column identities, missing entries, and nonfinite values before measuring asymmetry. Then perform a symmetric eigendecomposition on a symmetrized copy. Report the smallest eigenvalue, matrix norm, storage precision, and numerical residuals. Recompute $c^\top Kc$ for suspect negative directions using the original kernel at higher precision. One reliable negative direction disproves validity. Finite samples passing support only the matrices tested. Clipping negative eigenvalues changes the training similarity. If used, deliver both the projection and its out-of-sample extension.

### 5.3 Kernel ridge coefficients, weights, and regularization units

In a reproducing kernel Hilbert space $\mathcal H$, evaluation at a training point equals the inner product with $k(x_i,\cdot)$. Decompose $f$ into a component in the span of these kernel functions and an orthogonal remainder. The remainder vanishes at all training points and can only increase the squared norm. Thus, for $\alpha>0$ and the objective without a separate intercept,

$$
\min_{f\in\mathcal H}\ \sum_{i=1}^n (y_i-f(x_i))^2+\alpha\|f\|_{\mathcal H}^2
$$

one can take $f(x)=k_x^\top c$, where $(k_x)_i=k(x_i,x)$. This is a case of the [representer theorem (Schölkopf, Herbrich, and Smola, 2001)](https://doi.org/10.1007/3-540-44581-1_27). Substitution gives $\|y-Kc\|^2+\alpha c^\top Kc$ and first-order condition $K[(K+\alpha I)c-y]=0$. Even for singular $K$, choose the following solution directly without canceling a potentially noninvertible matrix.

$$
(K+\alpha I)c=y,\qquad
\widehat f(x)=k_x^\top c=\ell(x)^\top y,\qquad
(K+\alpha I)\ell(x)=k_x.
$$

Training responses determine the expansion coefficients $c$. The equivalent response weights $\ell(x)$ for this query are independent of $y$ for fixed kernel and $\alpha$. If $K$ has a nontrivial null space, several coefficient vectors can represent the same function. The regularized equations above select a unique vector. For an additional unpenalized constant $b$, solve

$$
\begin{pmatrix}K+\alpha I&\mathbf1\\\mathbf1^\top&0\end{pmatrix}
\begin{pmatrix}c\\b\end{pmatrix}
=\begin{pmatrix}y\\0\end{pmatrix},
\qquad \widehat f(x)=b+k_x^\top c.
$$

This second rule exactly reproduces a constant response. Subtracting and restoring the training response mean alone generally cannot enforce $\mathbf1^\top c=0$. For a centered kernel, save the training means and the rule for centering query-to-training kernel values.

**Minimal check with positive weights and different answers.** Let $K=I_2$, $k_x=(1/2,1/2)^\top$, and $k(x,x)=1$. Adding the query gives a Schur complement relative to $I_2$ of $1-1/2=1/2$, so this finite construction is valid. With responses $(0,2)$, $\alpha=1$, and no intercept, $c=(0,1)^\top$ and $\ell=(1/4,1/4)^\top$, giving kernel ridge prediction $1/2$. A normalized local average with weights $(1/2,1/2)$ gives 1. The difference reflects regularization and the treatment of the constant. Far from training inputs, all Gaussian kernel values may approach zero. Kernel ridge without an intercept then approaches zero, whereas one relatively close but absolutely distant record can dominate a local average. Check both procedures outside the supported domain.

**Sample weights.** For $W=\operatorname{diag}(w_i)$, $w_i\ge0$, weight the squared residuals and solve

$$
(W^{1/2}KW^{1/2}+\alpha I)u=W^{1/2}y,\qquad c=W^{1/2}u .
$$

For a weighted mean loss divided by $s=\sum_i w_i>0$ plus $\lambda\|f\|^2$, the corresponding $\alpha=s\lambda$. Multiplying all weights by a constant requires scaling $\alpha$ by the same factor to preserve the estimate. Replacing the kernel everywhere by $a k$, $a>0$, for both training and queries also preserves predictions if $\alpha'=a\alpha$.

**Reported check.** scikit-learn 1.7.1's [`KernelRidge`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/kernel_ridge.py#L195-L240) has no unpenalized intercept option. Its [weighted solver](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_ridge.py#L223-L267) adds `alpha` directly to the diagonal. Fitting the example above with `kernel="precomputed", alpha=1` and `sample_weight=np.ones(2)` gave 0.5. Changing both weights to 2 gave coefficients $(0,4/3)$ and prediction $2/3$. With precomputed kernels, supply a square training-by-training matrix at fit time and a query-by-training matrix at prediction time. Preserve the original order of training identities across columns. Matching column counts cannot detect misalignment.

### 5.4 How kernel width and regularization jointly control fitted directions

Let the equally weighted kernel matrix have eigenvalues $\nu_1\ge\cdots\ge\nu_n\ge0$. Training predictions retain fraction $\nu_j/(\nu_j+\alpha)$ of the response along direction $j$. For fixed parameters without an intercept, the smoother trace and the system's condition number in the Euclidean norm are

$$
\operatorname{df}=\sum_j\frac{\nu_j}{\nu_j+\alpha},\qquad
\kappa_2(K+\alpha I)=\frac{\nu_1+\alpha}{\nu_n+\alpha}.
$$

A large condition number indicates sensitivity to perturbations. Inspect duplicates, kernel scale, and relative residuals before raising precision or increasing regularization. The latter also changes the estimate. For a theoretically positive definite system, solve by factorization and avoid constructing an explicit inverse. Investigate matrix validity and numerical error if factorization fails. A solver returning a vector cannot certify kernel validity.

| Observation | Mechanism | First comparison |
| --- | --- | --- |
| Nearly all off-diagonal Gaussian kernel values are one | Very small $\gamma$ yields a nearly constant matrix with few effective directions | Check scaling, then increase $\gamma$ and see whether the penalty suppresses remaining signal |
| Training error is small but new query vectors are nearly zero | Very large $\gamma$ yields a near-identity matrix for distinct inputs, with little sharing between records | Reduce $\gamma$. Check query distances to the training set and the nearest distinct sources |
| Training and held-out results are poor despite good conditioning | Excessive smoothing, strong regularization, or missing information in the representation | Examine both parameters jointly at fixed representation, then compare linear prediction and local estimation |
| Repeated inputs have conflicting responses | Any function using only those inputs must give them the same prediction | Check labels and missing fields, evaluate by duplicate group, and stop narrowing the kernel alone |

For a reproducible starting point, sample squared pairwise distances only within the training fold. Take the median $m$ of positive distances and set $\gamma_0=\log(2)/m$. A typical nonduplicate pair then has kernel value about 0.5. If no positive distance appears, enlarge the sample and check distinct representations. Only identical representations throughout establish that the coordinates cannot distinguish training records. Report duplicate pair frequency and heterogeneous groups separately. For a unit-diagonal kernel, start with a coarse grid of $\gamma/\gamma_0\in\{1/8,1,8\}$ and $\alpha\in\{0.01,0.1,1,10\}$. Account for summed or averaged loss as appropriate, extend toward affordable improvements, and adjust these exploratory values to kernel scale. A Gaussian bandwidth $h$ corresponds to $\gamma=1/(2h^2)$. Multiplying every coordinate by $a>0$ requires dividing $\gamma$ by $a^2$ to preserve the kernel.

### 5.5 Support vector machines for classification, probability estimation, and regression

For binary labels $y_i\in\{-1,1\}$, one normalization of a soft-margin support vector machine (SVM) is

$$
\min_{f,b}\ \tfrac12\|f\|_{\mathcal H}^2+
C\sum_i w_i[1-y_i(f(x_i)+b)]_+ .
$$

Relative to average hinge loss, a penalty $\lambda\|f\|^2/2$ has $\lambda=1/(Cs)$ where $s=\sum_i w_i$. Margins and constraints determine support vector coefficients. Dual variables $a_i$ satisfy $0\le a_i\le Cw_i$ and $\sum_i a_i y_i=0$. The decision score is $b+\sum_i a_i y_i k(x_i,x)$. A positive-weight example strictly beyond the correct margin has $a_i=0$. If $0<a_i<Cw_i$, then $y_i(f(x_i)+b)=1$. Use these relations to check signs, intercepts, and tolerances. See [Cortes and Vapnik (1995)](https://doi.org/10.1007/BF00994018) and [LIBSVM (Chang and Lin, 2011)](https://doi.org/10.1145/1961189.1961199).

**Reported check with two support vectors.** Use one-dimensional coordinates $-1,1$, labels 0 and 1 respectively, equal weights, and `SVC(kernel="linear", tol=1e-9)`. By symmetry both dual variables equal $a$. Maximizing $2a-2a^2$ gives $a=\min(C,1/2)$. For $C=0.25,1$, the reported `dual_coef_` values were $(-0.25,0.25)$ and $(-0.5,0.5)$ respectively. Both fits returned zero intercepts and their scores at 0.5 were 0.25 and 0.5. In the first fit both coefficients reached their upper bounds. The unpenalized intercept can be nonunique, so comparisons cannot assume a free support vector always determines it uniquely.

**Multiclass prediction.** [scikit-learn's `SVC`](https://scikit-learn.org/1.7/modules/svm.html#multi-class-classification) trains $J(J-1)/2$ pairwise classifiers for $J$ classes. Setting `decision_function_shape="ovr"` changes how scores are returned. With `"ovo"`, pairs follow `classes_` order. For zero-based pair $i,j$ with $i<j$, take row $j-1$ from class $i$'s support vector coefficient block and row $i$ from class $j$'s block. Dot these with the corresponding kernel values and add the pair intercept. In this multiclass interface positive scores favor the earlier class. In the public binary interface positive scores favor the later class. Check [score conversion and tie handling](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/_base.py#L775-L828). The index of the largest pairwise score cannot directly identify the predicted class.

Compare with a linear margin classifier or logistic regression. With fixed training rows and weights, start at $C=1$ and try tenfold changes in both directions jointly with bandwidth. Monitor support vector count, prediction cost, and minority-class margins. If nearly every record must remain, inspect bandwidth, conflicting labels, and boundary requirements before trying an explicit approximate mapping. For probabilities, verify calibration data eligibility and the final probabilities separately. For expected-cost decisions, avoid substituting margins, vote counts, or uncalibrated class scores for the required probabilities.

**Which records are split again for probability output?** Inside `fit`, scikit-learn 1.7.1's `SVC(probability=True)` [shuffles rows and creates five folds](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/src/libsvm/svm.cpp#L2107-L2130) for each binary subproblem. It fits [Platt-style sigmoid calibration](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/src/libsvm/svm.cpp#L2160-L2201) on out-of-fold scores, then [fits the classifier on all training rows for the pair](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/src/libsvm/svm.cpp#L2512-L2517). Multiclass prediction also [couples pairwise probabilities into class probabilities](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/src/libsvm/svm.cpp#L2927-L2945). Check three issues separately.

1. **Data eligibility.** The inner split has no knowledge of entities or time. Even with an isolated outer test set, internal calibration can involve other records from the same entity or score relationships learned from future data. Where entity or temporal isolation is necessary, disable built-in probability fitting. Fit the representation and classifier on earlier eligible records. Fit a calibrator on independent later observations or compliant out-of-fold scores. Then verify the full path on requests unused for selection. After refitting the classifier, recheck score scale and calibration.
2. **Compute budget.** Each class pair incurs up to five additional subset fits. Fold sizes, support counts, cache hits, and absent classes affect timing. Measure fit time and memory with and without probability estimation on the same hardware and data. Fold count alone cannot predict the time multiplier.
3. **Action definition.** `predict` follows margins or voting. `predict_proba` follows calibration. When actions minimize expected cost under a cost matrix, compute them directly from verified class probabilities in the correct column order. Use the same rule for serving, reports, and replay.

**Reported check of two classes for one request.** Use one column of integers $-6,-5,\ldots,3$, with label 1 for $x\ge0$ and 0 otherwise. Fit `SVC(kernel="linear", C=1, tol=1e-9, probability=True, random_state=0)`. For query $-0.49$, the decision score was $0.01$ and `predict` returned 1. Probabilities in `classes_=[0,1]` order were about $(0.508032,0.491968)$, so the maximum probability selected 0. Both paths are reproducible. The decision rules differ. Ten training records suffice for this interface check but cannot establish calibration quality.

**When to consider kernel support vector regression.** If small deviations are tolerable and larger errors incur costs increasing with absolute deviation, compare $\epsilon$-insensitive support vector regression (SVR) with kernel ridge regression. Define $r_i=y_i-f(x_i)-b$, with $\epsilon\ge0$ in response units, and minimize

$$
\min_{f,b}\ \tfrac12\lVert f\rVert_{\mathcal H}^2+
C\sum_i w_i\max(0,\lvert r_i\rvert-\epsilon).
$$

At an exact optimum, observations with $|r_i|<\epsilon$ have zero expansion coefficients. Observations on the tube boundary can still be support vectors. Outside the tube, the loss slope in the residual has magnitude $Cw_i$. This limits the direct influence of large residuals, although high-leverage inputs can still influence the fitted function substantially. The loss generally targets a quantity other than the conditional mean. Check the estimand before comparing errors when a mean is required. See [Smola and Schölkopf (2004)](https://doi.org/10.1023/B:STCO.0000035301.49549.88).

**Reported check.** Use $x=(-1,0,1)$, $y=(-2,0,2)$ and [`SVR`](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.SVR.html) with `kernel="linear", C=1, tol=1e-9`. At $\epsilon=0.5$, support indices were 0 and 2, dual coefficients $(-0.75,0.75)$, intercept zero, and predictions $(-1.5,0,1.5)$. Raising $\epsilon$ to 2 lets the constant zero function achieve zero cost on both terms. The fit retained no support vectors. A wider tolerance can erase all signal. When adjusting $\epsilon$, $C$, and bandwidth, record target loss, support vector count, and measured scoring time together.

### 5.6 What to approximate when exact kernels exceed the budget

The dense Gram matrix in exact kernel ridge regression needs $O(n^2)$ storage and direct factorization costs about $O(n^3)$ operations. At $n=100\,000$, one double-precision square matrix alone takes about 74.51 gibibytes (GiB). Block multiplication and iterative solves can avoid keeping the whole matrix in memory. Include repeated kernel evaluation and convergence checks in the cost. Kernel SVMs can cache a subset of kernel rows. Their costs depend on the solver's progress and the number of support vectors. Kernel ridge factorization costs do not transfer directly.

**Nyström approximation.** Select $m$ landmarks $Z$ from the training fold. Form $C=K(X,Z)$ and $W=K(Z,Z)$. For positive semidefinite $W=U\Lambda U^\top$, keep directions with positive eigenvalues and define

$$
\Phi=C U_r\Lambda_r^{-1/2},\qquad
\widetilde K=\Phi\Phi^\top=C W_r^\dagger C^\top .
$$

Linear ridge regression on $\Phi$ at the same penalty scale and with the same intercept convention equals kernel ridge regression with this approximate kernel. The landmarks determine which directions can be represented. If a rare input type occurs in $b$ of $n$ records, uniformly sampling $m\le n-b$ landmarks without replacement misses the type entirely with probability $\binom{n-b}{m}/\binom{n}{m}$. Missing it need not eliminate its representation. Check kernel vectors and prediction errors for those requests. Compare stratified selection and larger $m$ on fixed observations, targets, and evaluation weights. See [Williams and Seeger (2000)](https://proceedings.neurips.cc/paper_files/paper/2000/file/19de10adbaa1b2ee13f77f679fa1483a-Paper.pdf) and [Rudi, Camoriano, and Rosasco (2015)](https://proceedings.neurips.cc/paper_files/paper/2015/hash/03e0704b5690a2dee1861dc3ad3316c9-Abstract.html).

**Reported check of how approximation can conceal an invalid kernel.** scikit-learn 1.7.1's [`Nystroem.fit`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/kernel_approximation.py#L1025-L1048) selects landmarks by random permutation, takes a singular value decomposition, and floors singular values at $10^{-12}$. This differs from dropping directions by a relative spectral threshold. For §5.2's counterexample, use rows with coordinates 0 and 1 and `Nystroem(kernel=k, n_components=2, random_state=0)`. Let `k(x,z)` return 1 at equal coordinates and 2 otherwise. The inner product matrix of `fit_transform` features was $\begin{pmatrix}2&1\\1&2\end{pmatrix}$. Even keeping both points failed to recover the original table. The original eigenvalues were 3 and $-1$. This construction gives 3 and 1 along the same directions.

Precomputed inputs introduce a separate shape issue. This version samples **rows** first. Passing $I_4$ to `Nystroem(kernel="precomputed", n_components=2, random_state=0)` caused `fit_transform` to raise `ValueError` on the $2\times4$ landmark input. Given only a kernel table, explicitly use the same identities for the rows and columns of $W$, the columns of $C$, and the query-to-landmark columns. Check the formula and out-of-sample transformation independently.

**Random Fourier features.** For a Gaussian kernel, draw $\omega_j\sim N(0,2\gamma I)$ and $b_j\sim U[0,2\pi)$ independently and use

$$
\phi_j(x)=\sqrt{2/m}\cos(\omega_j^\top x+b_j),\quad j=1,\ldots,m .
$$

Taking the expectation over phases first reduces the sum of products to an average of cosines of projected differences. The normal characteristic function then gives $\mathbb E[\phi(x)^\top\phi(z)]=k_\gamma(x,z)$. A different shift-invariant kernel requires its own spectral distribution. An unbiased kernel estimate does not imply unbiased predictions after inversion. See [Rahimi and Recht (2007)](https://proceedings.neurips.cc/paper_files/paper/2007/file/013a006f03dbc5392effeb8f18fda755-Paper.pdf), [Avron et al. (2017)](https://proceedings.mlr.press/v70/avron17a.html), and [frequency and phase generation in `RBFSampler`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/kernel_approximation.py#L366-L408).

**Decide whether to increase dimension.** For equally weighted kernel ridge fits without intercepts at the same $\alpha>0$, let $A=K+\alpha I$ and $\tilde A=\tilde K+\alpha I$, with both kernels positive semidefinite. Applying $\tilde A^{-1}-A^{-1}=\tilde A^{-1}(K-\tilde K)A^{-1}$ to a scalar response gives

$$
|\tilde f(x)-f(x)|\le
\|\tilde k_x-k_x\|_2\|\tilde A^{-1}y\|_2+
\|\tilde A^{-1}k_x\|_2\,\|K-\tilde K\|_2\,\|A^{-1}y\|_2 .
$$

Use the spectral norm for matrices. This bound separates errors in query representation from changes in the training solution. Identical training identities do not eliminate the second term. Bounding all inverse norms by $1/\alpha$ can be very conservative, especially under weak regularization. On a subset affordable for exact fitting, fix the kernel and objective and compare prediction discrepancies directly on the same queries. Run a second complete comparison allowing penalty reselection. When expansion terms are omitted only at prediction time, check $\sum_{i\ \text{omitted}}c_i k(x_i,x)$. Signed terms can cancel, so formulas for omitted mass among nonnegative neighbors need not apply.

| Method | State required for ongoing scoring | First action after a change |
| --- | --- | --- |
| Exact kernel ridge | Training inputs or equivalent mapping, expansion coefficients, kernel scale, and intercept state | Reuse the matrix factorization to solve again if only $y$ changes. Adding records generally changes earlier coefficients |
| Kernel SVM | Support vectors, pairwise coefficients, intercepts, class order, and kernel settings | Recheck support and margins after changes to training data, weights, or $C$. Previously inactive points can become support vectors |
| Nyström | Ordered landmarks, kernel parameters, spectral transformation, and linear coefficients or equivalent combined coefficients | Fixed landmarks allow mapping additional observations. When replacing landmarks, check whether the previous feature space can be converted |
| Random Fourier features | Actual frequencies, phases, scaling, and linear coefficients | Update the linear component under a fixed mapping. A seed alone cannot guarantee reconstruction across implementations. Recheck predictions after resampling the map |

For equally weighted kernel ridge regression without a separate intercept and with $\alpha>0$, append one record while fixing $\alpha$, old coordinates, and the kernel. Use the original factorization to compute $u=A^{-1}k_x$ and $s=k(x,x)+\alpha-k_x^\top u>0$. The new coefficient is $c_+=(y_+-k_x^\top c)/s$ and the earlier coefficients become $c-u c_+$. In §5.3's two-point example, adding the query with $y_+=4$ gives $s=7/4$, $c_+=2$, and updated earlier coefficients $(-1/2,1/2)$. Retaining the old factorization does not justify simply appending to unchanged coefficients. Keeping a penalty fixed relative to mean loss also changes $\alpha$ as records arrive, precluding direct use of this update.

### 5.7 Separate bandwidth, estimation rule, and approximation error on identical inputs

**Reported check on ten-class handwritten digits.** Use the 1,797 rows and 64 columns of [`load_digits`](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_digits.html). Match the random forest split in [Chapter VI §8.3](../forests/stability.md#83-recompute-predictions-on-public-data-using-the-first-b-trees-of-each-forest) and the neighbor classifier split in [Chapter VII §9.1](../neighbors/refresh.md#91-use-exact-results-to-choose-which-changes-to-investigate) with `StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=42)`, retaining the returned order. There are 1,347 training rows and 450 validation rows. The target here is digit class. In §3 the response was pixel intensity. Divide all pixels by 16. The median squared distance between distinct training records was 9.3671875, giving $\gamma_0=\log(2)/9.3671875$. Let $Y$ denote the ten-column one-hot response matrix. Select the largest component of score vector $z$, breaking ties in favor of the smallest digit. Also report the mean of $\|z-y\|_2^2$ over rows as squared vector loss.

| Estimator | Parameters | Misclassified rows | Squared vector loss |
| --- | --- | ---: | ---: |
| Linear ridge on original pixel coordinates, no intercept | $\alpha=1$ | 30 | 0.32766 |
| Normalized Gaussian weighting over all training points | $\gamma_0$ | 60 | 0.83550 |
| Normalized Gaussian weighting over all training points | $32\gamma_0$ | 7 | 0.02997 |
| Normalized Gaussian weighting over the nearest five only | $\gamma_0$ | 7 | 0.03013 |
| Exact Gaussian kernel ridge, no intercept | $\gamma_0/8,\ \alpha=1$ | 29 | 0.33085 |
| Exact Gaussian kernel ridge, no intercept | $\gamma_0,\ \alpha=1$ | 10 | 0.13071 |
| Exact Gaussian kernel ridge, no intercept | $\gamma_0,\ \alpha=0.1$ | 6 | 0.07569 |
| Exact Gaussian kernel ridge, no intercept | $8\gamma_0,\ \alpha=1$ | 6 | 0.11378 |

The local comparator used `cdist` for squared distances and broke ties stably in training order when truncating to five. The neighbor method in [Chapter VII §9.1](../neighbors/refresh.md#91-use-exact-results-to-choose-which-changes-to-investigate) broke ties by original row index. Neighbor sets differed for 6 of 450 rows. With this section's $\gamma_0$, misclassification counts agreed and losses matched to the precision shown. Median inverse weight concentrations $1/\sum_i w_i^2$ for full smoothing at the two bandwidths were 1,288.62 and 8.46, respectively. With a broad kernel, averaging all points nearly reproduced the overall class composition for each request. Kernel ridge produced larger score differences with the same kernel. Narrowing the kernel or restricting the neighborhood made simple smoothing a strong comparator.

At $\gamma_0,\alpha=1$, exact kernel ridge had smoother trace 117.67 and a regularized system condition number of about 695. Validation scores ranged from $-0.19438$ to 1.17399. **Every one of the 450 rows had at least one negative component.** Squared vector loss measures fit to one-hot responses. These raw scores cannot be reported as probabilities in a Brier score. For a probability target, compare complete procedures meeting the probability requirements.

On the same inputs, `SVC(C=1, kernel="rbf", decision_function_shape="ovo")` at $\gamma_0$ had 660 support vectors and six misclassifications. The `dual_coef_` shape was $(9,660)$ and pairwise scores had shape $(450,45)$. Reconstructing scores for classes 0 and 1 as in §5.5 gave maximum absolute error below $3\times10^{-15}$. With [`gamma="scale"`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/_base.py#L239-L252), the actual value was 0.11054147, with 631 support vectors and four misclassifications. The default changed kernel width. Record the actual value in cross-interface comparisons.

**Fix the objective before compression.** Use exact kernel ridge with $\gamma_0,\alpha=1$ as reference. For each dimension, fit one mapping and one linear ridge model without an intercept at each seed from 0 through 4. Calculate each quantity per run before averaging. Relative training matrix error is $\|\Phi\Phi^\top-K\|_F/\|K\|_F$ and score discrepancy is $\|\tilde Z-Z\|_F/\sqrt{450}$, with $F$ denoting the Frobenius norm. Count class changes relative to exact kernel ridge on the same rows.

| Mapping | Dimension | Relative training matrix error | Score discrepancy | Class changes | Mean misclassifications (range) |
|---|---:|---:|---:|---:|---:|
| Nyström | 64 | 0.02915 | 0.18077 | 14.6 | 22.6 (19–24) |
| Nyström | 256 | 0.00582 | 0.04417 | 2.0 | 12.0 (11–13) |
| Nyström | 512 | 0.00224 | 0.01642 | 1.2 | 10.8 (10–11) |
| Random Fourier | 64 | 0.21466 | 0.33974 | 24.8 | 29.2 (24–35) |
| Random Fourier | 256 | 0.10241 | 0.17197 | 10.2 | 15.2 (12–19) |
| Random Fourier | 512 | 0.07073 | 0.12212 | 3.6 | 10.0 (7–12) |

At production scale, avoid constructing both full square matrices. Retain a verification subset small enough for an exact fit and measure training, prediction, and memory separately at actual scale.

With 512 random Fourier features, mean misclassifications also equaled 10, but an average of 3.6 decisions changed and mean squared vector loss was 0.15668. At the same dimension Nyström reproduced the exact scores more closely yet made slightly more errors on average. Reproducing an existing model and minimizing misclassifications within a budget can favor different choices. The study reused this split to illustrate mechanisms, with neither writer isolation nor an independent post-selection test set. The range across seeds cannot replace a population confidence interval. See [Yang et al. (2012)](https://proceedings.neurips.cc/paper/2012/hash/621bf66ddb7c962aa0d22ac97d69b793-Abstract.html) on how both approximations depend on the data spectrum.

### 5.8 Does reducing matrix size lower serving costs?

Let $p$ be input dimension and $J$ the output count. With a dense Gaussian kernel, exact kernel ridge requires about $O(np+nJ)$ operations per query. Classical Nyström factorization on $m$ landmarks costs about $O(m^3)$ and constructing the training map costs about $O(nmp+nm^2)$. Dense random Fourier mapping costs about $O(npm)$. In both cases directly forming normal equations for dense linear ridge adds a leading matrix product cost of $O(nm^2)$. With limited memory, accumulate in blocks or solve iteratively, checking conditioning and convergence separately. Compare training cost, saved state, and prediction procedures together.

If linear prediction immediately follows Nyström, let $N$ denote [`normalization_`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/kernel_approximation.py#L1069-L1078) and $B$ the $m\times J$ slope matrix. Precompute $D=N^\top B$ at release. For the zero-intercept fit in §5.7, scoring becomes $K(x,Z)D$, avoiding an $m\times m$ multiplication for each query. If the linear predictor has an intercept, add it to this product. An intervening nonlinearity or row normalization requires a separate derivation. Retain landmarks, kernel parameters, and input transformations, and use $D$ in place of coefficients for the two linear calculations. Combined parameters alone cannot reconstruct the original training procedure.

**Reported check of two execution paths for one approximate model.** Use §5.7's inputs and seed 0. Prepare a contiguous double-precision validation matrix of 450 rows. Warm up each path three times, then take the median of 31 full-batch calls timed by `time.perf_counter_ns`. Set `VECLIB_MAXIMUM_THREADS=1` and measure dimensions 64, 256, and 512 in order in the same process. The full path includes mapping and linear prediction. The combined path uses `rbf_kernel` and one matrix multiplication. Exact kernel ridge directly calls `predict` on `KernelRidge(kernel="rbf", gamma=g, alpha=1.)`. Only scoring is timed, excluding fitting, serialization, networking, and queuing.

| Dimension | Full Nyström, milliseconds | Combined, milliseconds | Combined landmarks and coefficients, bytes | Full random Fourier, milliseconds |
|---:|---:|---:|---:|---:|
| 64 | 0.345 | 0.244 | 37,888 | 0.276 |
| 256 | 0.883 | 0.610 | 151,552 | 0.939 |
| 512 | 2.286 | 1.099 | 303,104 | 2.140 |

Exact kernel ridge took 2.945 milliseconds per batch, with 797,424 bytes for training vectors and coefficients alone. The `kernel="precomputed"` object in §5.7 used to verify matrices [retains the square training matrix supplied](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/kernel_ridge.py#L182-L218). Its `X_fit_` and `dual_coef_` totaled 14,623,032 bytes, and prediction also required externally constructing the query-to-training kernel. For standard 512-dimensional Nyström, $N$ alone took 2 MiB, more than the two arrays for direct exact prediction. The combined path needs only $8m(p+J)$ bytes for its main arrays. All three dimensions gave maximum score differences below $3\times10^{-14}$ and identical classes for every record. Local serialization and reloading were also checked for the full path at each of five seeds. Array sizes exclude objects, allocator overhead, and temporary matrices. Batch timings cannot establish concurrent single-request latency.

**Industrial research.** [May et al. (2019, Table 6)](https://www.jmlr.org/papers/volume20/17-026/17-026.pdf#page=21) compared kernel acoustic models on the Broadcast News development set with a fixed 1,000-dimensional linear bottleneck and learning rate decay schedule. The paper uses token error rate (TER) across tasks, measured as word error rate (WER) for Broadcast News. With a Laplacian kernel and 100,000 random features, WER fell from 17.7% without feature selection to 16.7% with selection. With selection, both 200,000 and 400,000 features gave 16.4%. [IBM's research summary](https://research.ibm.com/publications/kernel-approximation-methods-for-speech-recognition) also distinguishes feature selection, optimization, and model compression. These findings support checking how features are retained before expanding a mapping. Acoustic error rates and feature counts do not set appropriate dimensions for tabular regression.
