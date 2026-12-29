# Align outcomes and establish label maturity

Chapter II · [§§1–2](requests.md) · [§§3–4](identity.md) · [§5](instances.md) · §6 · [§7](coverage.md) · [Sources](coverage.md#references)

## 6. Determine which outputs each label can describe

### 6.1 Verify outcome evidence before generating labels

A label is a judgment derived from evidence under the task rules. Start from a sample of verified outcome records and trace each back to the required outputs it can inform. Then start from those outputs and look for all relevant outcome records. If the two directions yield different links, check the entity level, event definition, window, and status rules first.

| Fact to establish | How to check | When evidence is insufficient |
|---|---|---|
| Who or what the outcome belongs to | Verify the entity, operational event, component, and period of attribution. | Retain only the supported level and list candidates for review. |
| What constitutes one outcome event | Distinguish the initial report, intake, reexamination, adjudication, closure, and withdrawal. | Preserve the sequence of states so that process updates do not count as repeated events. |
| Which time determines whether the event qualifies | Choose first occurrence, first registration, or final determination according to the target. | If only a time interval is known, check whether it crosses a window boundary. |
| What the evidence establishes | Check the event classification, exclusions, observation coverage, and authority to adjudicate. | Separate known facts from labels that the evidence does not yet support. |

Consider predicting whether a device will return for repair of the same fault within 30 days of handover after a repair. Another work order for that device establishes only that a new service record exists. Check the original handover record, relationship between faults, and determination that the visit qualifies as a return for repair. Exclude unrelated work such as installing new parts. Evidence of a return for the device as a whole cannot by itself identify every replaced component as faulty.

**Later evidence may be used to confirm a label.** A subsequent diagnostic report can establish that two faults were the same. An identifier verified afterward can link the return to the original handover. Such evidence leaves unchanged the inputs readable and the historical links discoverable at handover. Test the two paths separately under [§2.4](requests.md#24-trace-results-to-their-sources-and-sources-to-their-results). After updating entity assignments, recheck the affected labels and grouping across partitions. Use the original cutoff and versions to verify that historical inputs remain unchanged.

### 6.2 Separate the input cutoff, target window, and label confirmation time

For each result key $k$, record the prediction origin $t_k$, input cutoff $c_k$, target window $W_k$, and cutoff $d$ for the current extraction of label evidence. The input cutoff $c_k$ can precede $t_k$. The event time specified by the task determines membership in the window. Whether the label can be confirmed depends on the evidence obtained by $d$. **Moving $d$ later can supply additional evidence but cannot extend $W_k$.**

For 30 consecutive 24-hour periods after handover, use $W_k=(t_k,t_k+720\text{ hours}]$. In a time zone with a fixed offset, a handover at 10:00 on April 1 gives a window ending at 10:00 on May 1. Suppose the first fault report sets the event time and a review establishes whether the fault is the same. A report exactly at the endpoint, approved on May 3, falls in the original window. A new report at 10:01 on May 1 falls outside even if approved immediately.

**Calculate elapsed durations and local calendar intervals separately.** If the rule calls for the same local clock time 30 calendar days later, determine the endpoint using the region's time zone rules. The initial offset alone is insufficient. Across a single one-hour daylight saving transition, the elapsed duration may be 719 or 721 hours. Decide in advance how to move a skipped local time forward or refer the case for review. For a repeated local time, specify the first or second occurrence and retain its offset. Mark membership unresolved when the evidence cannot settle a choice that affects the window (Sharma & Bormann, 2024).

Run three sets of boundary checks. Vary input availability time relative to $c_k$, then event time relative to each endpoint of $W_k$, then the time the adjudication becomes readable relative to $d$. For each boundary, test just before, exactly at, and just after it, keeping all other conditions fixed. An event that occurred before the prediction origin but arrived after the input cutoff may qualify neither as an input at the time nor as a new outcome afterward. Retain occurrence and availability times together. Avoid moving endpoints simply to assign every record somewhere.

| Target | Earliest basis for confirmation | Further error to prevent |
|---|---|---|
| At least one occurrence within the window | One irrevocably confirmed qualifying event establishes a positive. | A negative usually requires the window to close, verification of coverage across all sources, and resolution of late reports, pending reviews, and attribution disputes. |
| Count, total amount, or last state within the window | Evidence establishes that neither the remaining time nor outstanding cases can change the value. | One occurrence usually supplies only partial information. With reversals, even the current amount may fail to bound the final total from below. |
| Time of first occurrence | Attribution is confirmed and an earlier occurrence after the origin can be ruled out. | The first report received may describe a later occurrence. If follow-up is lost, retain the duration observed up to that point. |
| State at a fixed time | Evidence covers the specified instant and its version applies at that instant. | The nearest subsequent reading may fail to represent the state at the target time. |

Track proportions of positive, negative, and unresolved labels together by prediction batch. Compare progress toward confirmation by time since the window closed. Positives can be confirmed earlier than negatives in recent batches. Filtering directly to confirmed labels can change the class mix even when every input respects its cutoff (Chapelle, 2014).

### 6.3 Test each window separately and specify any exclusive attribution rules

For each result key, identify events with the correct entity and role, then check whether the relevant event time falls within the window. Preserve the links between event identifiers and result keys. Deduplicate by underlying event within each result key. Whether an event may support several outputs depends on the question each output answers.

- **Repeated forecasts.** When target windows for adjacent origins overlap, one event may make several windows positive. Keeping the event number only once across the table would remove valid labels from other requests. Count the event only once when reporting distinct events.
- **Exclusive attribution.** When a return for repair can belong to only one original handover, assign it using references to the original record, the component, and the relationship established by an authorized adjudicator. Retain candidates when evidence is missing. The most recent handover takes priority only under an explicit operational rule.
- **First event.** Reassess applicability at origins after the event under [§1.3](requests.md#13-assess-eligibility-for-a-response-target-applicability-and-observability-separately). If late reporting allowed later requests to be issued at the time, retain their service records and state separately why the first-event target no longer applies.

When later calculations need to distinguish independent events from repeated use of a label, supply the shared event identifier and each corresponding window. Several outputs may correctly register a positive without providing evidence of several independent events.

### 6.4 Preserve usable evidence for unresolved outcomes

First determine whether waiting longer could supply the missing evidence. Then decide which form of supervision the record can support. “Unconfirmed” describes label status. Give it a code distinct from every valid label value.

| Reason for uncertainty | Evidence to preserve now | Next step |
|---|---|---|
| Window still open | End of observed follow-up and events already seen | Update within the original window. Avoid a premature negative. |
| Late report, pending review, or correction in progress | Missing batches, records under review, and current version | Specify when to retrieve again and check the completeness of backfilled records. |
| Loss to follow-up or source interruption | Last time through which the entity was known to be event-free, reason for interruption, and extent of recovery | Preserve right-censoring information where justified. Gaps prevent inferring an event-free course from the last contact alone. |
| Another event makes the original event impossible | Type and time of that event and the preceding state | Determine whether the target treats it as a competing event, a terminal state, or part of a composite outcome. |
| Only entities selected by the old policy receive feedback | Actual decision, scope of selection, and observable consequences | Identify the missing outcomes and assess generalizability separately. |
| Disputed entity or event attribution | Candidate links, conflicting fields, and progress toward adjudication | Reassess each plausible attribution and use only conclusions that agree across them. |

For a time-to-event prediction, suppose the only evidence establishes that the event had not occurred through day 12, after which the entity was lost to follow-up. This is **right censoring**. It establishes a known event-free duration and leaves day 30 unresolved (Suresh et al., 2022). If another event on day 12 makes the target event impossible thereafter, a **competing event** has been observed (Austin et al., 2016). Record what actually occurred and handle it according to the target definition. Retain the origin, time of entry into observation, end time, and event type so that the appropriate risk sets can be constructed later.

With selective labels, waiting longer often fails to help. If only approved cases reveal the consequence of taking an action, what is missing for rejected cases is the outcome they would have experienced under that action (Lakkaraju et al., 2017). Compare confirmation rates by actual action and key subgroup, and limit claims about whom the supervised sample represents. Outcomes among approved cases alone cannot establish what would have happened to a different group had it been approved.

### 6.5 Check the label generation rule before using labels across levels

Before transferring labels across levels, verify group membership, source version, aggregation rule, and review coverage. Apply a direct test. **Construct two assignments of member outcomes consistent with the known group label. If a member's value differs between them, the group label cannot determine an individual label for that member.**

| Known facts and assumptions | What follows | What remains unknown |
|---|---|---|
| A nonempty group's label equals the maximum of its binary member labels, and the group is positive. | At least one member is positive. | Which of several candidates is positive |
| The same rule applies, membership and review are complete, and the group is negative. | Every group member is negative. | Whether other members outside the review are negative |
| Exactly $r$ of $n$ members are positive. | Any specified subset of $m$ members contains at least $\max(0,r-(n-m))$ and at most $\min(r,m)$ positives. | The exact positive count for that subset when the bounds differ |
| The arithmetic mean over all members falls below a common lower threshold. | At least one member falls below the threshold. | Which member it is or whether all members fall below it |
| A valid local target is confirmed in the current version and the overall label indicates whether the item contains a target. | The item as a whole is positive. | Whether all other regions were examined or are negative |

Multiple-instance supervision based on at least one positive member and learning from group label proportions supply different information (Maron & Lozano-Pérez, 1997, and Busa-Fekete et al., 2023). Copying a proportion to each member preserves a group statistic without providing observed individual outcomes.

For local annotations, record separately whether the class was examined, whether its presence was confirmed, and whether every instance was annotated. One annotated target cannot establish absence elsewhere. Distinguish regions or classes left unexamined, examined with no target found, partially annotated, and fully annotated. This prevents direct use of unlabeled regions as training negatives (Gupta et al., 2019).

### 6.6 Preserve independent judgments, formal adjudications, and revision history

Several annotators may judge one outcome independently, or one source may revise a judgment several times. For independent judgments, retain annotator roles, evidence, and disagreements. For revisions, retain replacement links, effective times, and availability times. Revision counts carry no voting weight. Form an official label only under the adjudication authority and combination rules specified for the task.

Save the label and its supporting evidence as of a designated extraction cutoff together as a version, called a **frozen label**. For each version, keep the result key, target definition version, evidence identifiers, extraction cutoff, decision status, known value or range, reason for any unresolved status, and eligibility for supervision. When a confirmed label is corrected, search by affected entity and period for all potentially matching outputs. Compare labels and eligibility before and after the update, listing additions, withdrawals, changed values, and still unresolved cases separately.

Replay historical inputs with the original input cutoff. If a correction reveals that eligibility for a request was judged incorrectly at the time, preserve the service record and mark the population used in retrospective analysis separately. Give a changed task definition its own identifier so that a change in definition remains distinguishable from a late addition to the evidence.
