# Choose time scales, weights and sampling rules

Chapter VI · [§§1–2](cutoffs.md) · [§§3–4](windows.md) · §5 · [§6](gaps.md) · [§7](reuse.md) · [Sources](reuse.md#references)

## 5. Choose time scales, weights, and the order of operations

### 5.1 Choose window width for the quantity being estimated

Distinguish three purposes. To reproduce a defined metric, follow its specified window and calendar. To estimate a current level from noisy data, weigh noise reduction against lag. For forecasting, propose windows based on how effects persist and on the forecast horizon, then assess them with downstream prediction loss. Window widths and boundaries selected from data form part of the fitted state.

**Assess lag using actual observation ages.** Let $\mu_c$ be the true current level. During a locally linear phase, measurement $i$ has age $a_i=c-t_i\ge0$ at the cutoff and reading

$$
X_i=\mu_c-\beta a_i+\varepsilon_i.
$$

Fix the current level, trend, observation times, and weights. Suppose the errors still have conditional mean zero under these conditions, with covariance matrix $\Sigma$. For a nonnegative weight vector $w$ summing to one, the weighted estimate $\widehat\mu_c=\sum_i w_iX_i$ has conditional mean squared error

$$
E[(\widehat\mu_c-\mu_c)^2]
=w^\top\Sigma w+\beta^2\left(\sum_i w_i a_i\right)^2.
$$

The first term measures residual measurement noise. The second is squared bias from estimating the current level with earlier readings. Windows of equal width can have different lags if measurements cluster near opposite ends. When abnormal readings trigger more frequent sampling, conditioning on observation times may leave nonzero mean errors. Check this assumption before applying the formula.

For the latest $n$ equally weighted points spaced $\Delta$ apart, let $d$ be the age of the last measurement. With uncorrelated errors of common variance $\sigma^2$, the expression reduces to

$$
\frac{\sigma^2}{n}
+\beta^2\left(d+\frac{n-1}{2}\Delta\right)^2.
$$

Adding points can reduce the first term while increasing the second. Positive error correlations reduce the benefit of averaging. Repeated reads of one cached value add no independent measurements. Use this reasoning to propose a few shorter and longer windows for estimating current level. It cannot by itself determine the best window for forecasting the next shift.

**Check for state changes even without a directional trend.** Setting $\beta=0$ above gives the noise reduction at a fixed level. Suppose instead that the true level follows a random walk with independent increments of mean zero and variance $q$ per step. The difference between true levels $a$ steps apart has variance $aq$. Changes from two earlier times to the present share the most recent increments. For times $a_i,a_j$ steps ago, the covariance of the two changes is $q\min(a_i,a_j)$. These calculations fix observation times without further conditioning on the current level. Errors due to state evolution cannot be averaged away as independent measurement noise.

**Quantify the influence of older data after a regime change.** Let the weighted expectations under the new and old regimes be $\mu_1,\mu_0$, respectively. If the old regime carries weight share $\rho$, the bias of the window mean relative to the new level is $\rho(\mu_0-\mu_1)$. Earlier data may reduce variability or introduce persistent bias (Pesaran & Timmermann, 2005). Check whether the measurements can be converted to a common definition. Then compare using only the new regime, supplying the regimes separately, and pooling them. If the change point is inferred from data, use it only from the time it could be detected. Keep earlier inputs free of retrospective classifications.

### 5.2 Decide whether to normalize according to how effects accumulate

Use a fixed window for a defined period of validity. For a gradually fading effect, consider age weights $w_i=2^{-a_i/\tau}$, where $\tau>0$ is the half-life and $a_i$ and $\tau$ use the same clock. Memory defined in operating time can pause during downtime while an environmental effect measured in elapsed time continues to decay.

Write $A(c)=\sum_i w_i x_i$ and $B(c)=\sum_i w_i$. Choose the result according to what $x_i$ represents.

| Quantity of interest | Calculation | Behavior as the clock advances with no new reports and the same original members |
|---|---|---|
| Event contributions still in effect | $A(c)$ | Halves after one half-life. Unit contributions give a weighted count. |
| Average level of recent observations | $A(c)/B(c)$ for $B(c)>0$ | Numerator and denominator both halve, leaving the mean unchanged. |
| Decayed exposure over confirmed intervals | Integrate $w(t)x(t)$ over valid times. | Earlier contributions decay. If persistence is established, add the contribution from the newly elapsed interval. |
| Decayed mean over confirmed intervals | Divide that integral by the integral of weights over the same times, provided it is positive. | Depends on newly valid intervals and time leaving the range. Report counts cannot substitute for duration. |

With a common clock for decay and integration, write $w(t)=2^{-(c-t)/\tau}$. If state value $x$ is known to persist on $[s,e)$, with $s<e\le c$, its contribution to decayed exposure is

$$
x\int_s^e 2^{-(c-t)/\tau}\,\mathrm dt
= x\frac{\tau}{\ln 2}
\left(2^{-(c-e)/\tau}-2^{-(c-s)/\tau}\right).
$$

Splitting one state interval in two should leave the sum of contributions unchanged. If decay follows operating time and exposure follows elapsed time, the weight stays constant during downtime. Integrate separately over the relevant intervals. Writing one measurement twice, however, can double its contribution to a sum over records. The first check tests time partitioning. The second tests the counting unit and handling of retransmissions.

**A stable mean can conceal stale information.** If $B(c)>0$ and errors at fixed weights are uncorrelated with common variance $\sigma^2$, the error variance of the weighted mean is $\sigma^2/n_{\mathrm{eff}}$, where

$$
n_{\mathrm{eff}}=\frac{(\sum_i w_i)^2}{\sum_i w_i^2}.
$$

Proportional shrinkage of all weights leaves both the mean and this effective sample size unchanged. Even after long periods without measurements, supply the latest measurement age, valid coverage, and expiry conditions. With correlated errors, different measurement ranges, or state-triggered sampling, the expression describes weight concentration and need not measure independent information. If limited precision causes all old weights to underflow, retain a common scale factor or recompute using relative ages. Numerical underflow cannot establish that no observations were ever made.

**Distinguish record steps from elapsed time.** Updating by a fixed fraction per record makes memory in elapsed time depend on reporting density. For $m_j=(1-\alpha)m_{j-1}+\alpha x_j$, with $0<\alpha<1$, $m_0=0$, and inputs of common expectation $\mu$, we have $E[m_j]=[1-(1-\alpha)^j]\mu$. To obtain the weighted mean of observed readings, update the weight sum with the same recurrence using unit inputs and normalize by it. This removes the effect of zero initialization on the mean but cannot restore missing earlier contributions. See [§6.3](gaps.md#63-distinguish-the-entitys-origin-the-start-of-the-archive-and-computational-warm-up) for the history needed to initialize the calculation.

### 5.3 Distinguish the mean over records, the mean over time, and coverage

A mean over rows describes the expected level for a uniformly chosen record. A mean weighted by duration describes the expected level at a uniformly chosen instant. The two can diverge systematically when reporting density changes with the process being measured.

Partition a complete history into disjoint stable intervals. Interval $j$ has level $x_j$, duration $d_j>0$, and record count $n_j$. Define reporting density $r_j=n_j/d_j$ and let $E_t$ denote an average weighted by each interval's share of total duration. If records within an interval represent its level and the total record count is positive, then

$$
\bar x_{\mathrm{row}}
=\frac{\sum_j n_jx_j}{\sum_j n_j}
=\frac{E_t[rx]}{E_t[r]},\qquad
\bar x_{\mathrm{row}}-\bar x_{\mathrm{time}}
=\frac{\operatorname{Cov}_t(r,x)}{E_t[r]}.
$$

More frequent reporting at high levels shifts the row mean upward. Zero covariance here establishes equality of these two means only. The distribution of records may still overrepresent extremes. The identity cannot recover unknown levels in gaps. Retain process level and collection behavior separately where useful. Check whether their relationship persists across sampling policies, sources, and periods (Lin et al., 2004, Sisk et al., 2021).

**Accumulate duration only where the evidence establishes persistence.** Suppose a state takes effect at $s_j$. Let $u_j$ be the latest boundary through which continuous validity can be established at the time and $s_{j+1}$ the next known change. At cutoff $c$ and for window $[a,b)$, the usable right endpoint and duration contributed are

$$
e_j=\min(s_{j+1},u_j,c),\qquad
d_j=\max\{0,\min(e_j,b)-\max(s_j,a)\}.
$$

With no known next change, take the earlier of $u_j$ and $c$. End a known interval at the start of a gap and begin another when confirmation resumes. Even an observed subsequent change cannot bridge an unsupported interval. A spot measurement alone establishes no interval of validity.

Over disjoint valid intervals, the mean for known time is $\sum_j d_jx_j/\sum_j d_j$ for positive total valid duration. With incomplete coverage, use valid duration in the denominator and report the requested duration and gaps alongside it. A total or mean for the entire window requires further coverage evidence, bounds, or an explicit basis for estimation.

For a numerical check, suppose power stays at 2 kilowatts (kW) for 50 minutes and 8 kW for 10 minutes, with 5 and 10 reports, respectively. The mean over records is 6 kW and the time mean is 3 kW. If only the first 58 minutes are confirmed, the mean over known time is $164/58\approx2.83$ kW. The numerator excludes energy from the last two minutes. Dividing it by 60 would implicitly assign zero power to those minutes.

### 5.4 Resample according to what each grid point or interval represents

Before resampling, reconstruct eligible versions, members, and episodes. Define the unit at each grid point or interval, treatment of both endpoints, and latest information required for the output. A five-minute total may be labeled with its start time, but the complete value usually becomes available only after the interval ends and all records arrive. The time label cannot change availability.

| Desired quantity | Calculation | Error to prevent |
|---|---|---|
| State at a grid point | Retrieve the state effective and verifiable at that point. Use the boundary rule to select the state before or after a change. | Using a later final state in the same interval to describe the start |
| Event total within an interval | Resolve versions and duplicates, then include each eligible event's contribution exactly once in the interval containing its occurrence time. | Including retransmissions, retracted events, or an event at the next interval's left endpoint |
| Interval mean or rate | Retain the integral or total and valid denominator. Combine complete intervals directly. A partial interval requires finer records or a justified estimate. | Averaging interval means directly or summing instantaneous rates as a total |
| Amount accumulated over an interval | Sum nonoverlapping increments. Partial overlap requires decomposable source records or explicit allocation assumptions. | Prorating the entire amount solely by overlap duration |
| Cumulative reading since an origin | Difference readings with a common origin, consistent definitions, and identifiable boundaries. | Treating meter replacement, reset, wraparound, or revision as a process increment |
| Joint quantity across channels | Verify eligible positions by channel. Pair before computing or aggregate separately as the task requires. | Inferring simultaneous raw measurements from alignment on the resampled grid |

**Check cumulative readings within each uninterrupted segment.** If readings include events at their exact timestamps and no resets, wraps, or revisions intervene, the difference of readings at $a,b$ covers $(a,b]$. For the increment on $[a,b)$, add back the increment at $a$ and subtract the one at $b$.

For a counter known to accumulate monotonically, investigate resets, revisions, and wraparound first when differences are negative. If the modulus is known to be $M$, the endpoints belong to the same counter, and exactly one wrap occurred, the increment is $x_{\mathrm{end}}-x_{\mathrm{start}}+M$. When several wraps are possible, even a positive difference cannot rule out missing full cycles. Knowing that a reset occurred may be insufficient to recover the total across segments without the final value before reset or the increments within each segment (OpenTelemetry, *Metrics Data Model*).

**Convert to consistent units before combining by duration.** Multiply power in kW by duration in minutes and divide by 60 to obtain energy in kilowatt-hours (kWh). For a given state interval, changing grid width should preserve total energy if boundaries, validity, and integration assumptions are unchanged. Taking interval means first can erase short peaks within an interval. Compute peaks or continuous duration above a threshold before losing the original positions when those are the outputs of interest.

### 5.5 Restrict preprocessing to information available for each output

For each output position, list every source point, fitted parameter, initial state, and boundary treatment that can affect it. Check availability at the applicable cutoff. For features using a published intermediate table, verify when that version was actually generated and made available. Transforming a whole table before dropping future rows can leave future information in earlier positions (Hewamalage et al., 2023).

| Operation | Temporal evidence required | Direct boundary test |
|---|---|---|
| Carry forward the last reliable value | Basis for persistence, maximum age, and reset conditions | Move the last measurement to either side of expiry. Check that propagation stops after expiry and age starts at measurement time. |
| Linear interpolation | Both endpoints available and in one episode, with a process that admits approximation in actual time | Delay arrival of the right endpoint. Interpolations depending on it must disappear from affected real-time outputs. |
| One-sided smoothing | Initial state, current and past inputs, and parameters fitted on eligible data | Change later observations. Previously delivered results must stay fixed. |
| Centered smoothing or bidirectional filtering | Required samples to the right available by the relevant cutoff and a justified boundary treatment | Add a jump after the cutoff and check for an anticipatory response in earlier positions. |
| Downsampling | Target time resolution, frequency band to preserve, measures against aliasing, and delay | Use a short peak and rapidly alternating inputs to check for lost peaks, spurious low frequencies, and delay near the endpoint. |

**Normalize within a sequence at the time of each output.** When outputs in a single forecast issue share a cutoff $c_k$, estimate the mean and scale by entity and channel using the entire history window available then, where appropriate. Select valid positions under the stated rules, exclude padding, and specify what to do for constant sequences and insufficient observations. If absolute level or amplitude still matters, supply the mean and scale as well. For predictions on the normalized scale, restore the original units using the parameters from the same issue (Kim et al., 2022).

For stepwise real-time outputs with mean and scale estimated from the current sequence, each step can use only the prefix or lookback window available by that step. Fix an earlier output time and change only a later extreme value. Check that both normalization and prediction at the earlier position remain unchanged. For parameters fitted in advance and frozen, check eligible fitting data and effective version separately.

**Downsampling and spectra.** Low-pass filtering before downsampling can reduce aliasing while attenuating informative short-lived changes. If spikes matter, extract peaks, threshold crossings, or duration separately from eligible high-frequency signals. If real-time filtered values extend only to an earlier time, deliver that time and its distance to the cutoff. Preserve the timestamp of the delayed value.

Before extracting a spectrum or band energy, check actual sampling times, effective window length, and gaps. For irregular sampling, use actual times for spectral estimation or first verify the effect of resampling on the target band. Assuming equal spacing by row number can create spurious peaks. For $N$ equally spaced samples at sampling rate $f_s$, the unpadded discrete Fourier transform has frequency spacing $f_s/N$. At a fixed sampling rate a shorter window increases this spacing. Zero padding cannot extend the observed interval. The ability to separate nearby frequencies also depends on window shape, amplitude differences and noise (Harris, 1978).

Test spectral leakage with a signal cut after a noninteger number of cycles, blended peaks with a sum of two signals close in frequency, and spurious peaks with a signal containing a gap. For frame-by-frame output, establish when all required samples are available, then include processing and transmission delays. A centered frame label does not establish that the result is available at the center time. See [Chapter VIII, §2.2](../content/units.md#22-choose-scales-from-the-smallest-relevant-difference-and-the-context-needed-to-interpret-it) for window shape and hop size and [Chapter VIII, §3.1](../content/extraction.md#31-define-local-responses-by-occurrence-intensity-or-opportunity) for comparable frequency bands and power estimates.

When reviewing an entire history at the current cutoff, later points already available can help estimate earlier positions under justified assumptions. For real-time predictions at successive positions, restrict the available information separately at each position. Masking later positions inside the model cannot undo future dependence already introduced by interpolation, normalization, or smoothing (Morrill et al., 2021). Preserve the distinction between measured, estimated, and padded values throughout. A smooth curve filled into a gap cannot establish the absence of brief threshold violations.
