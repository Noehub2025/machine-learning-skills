# Verify Which Observations Belong Together

Establish which records describe each object or observation, which come from the same original material, and how they connect to the prediction case or its context. Use this reference when those relationships or their implementation in the records remain unresolved. The resulting mappings let modeling use the available observations and let later data checks trace records to their origins.

Start with the required prediction, the established meaning of the content and labels, and the documented relationships between objects, events, or parts. Reuse adequate mappings and collection or processing records. Investigate only the relationship needed by the current question; modeling chooses how to combine the observations.

## Establish what the records refer to

Use the source descriptions and existing mappings to connect the relevant records to their objects, observations, and original material. One object can have measurements from several occasions or views. One observation can appear in several records because its content was divided, transformed, or copied. Use collection and processing records to establish which relationship applies. Preserve the identifiers needed to distinguish these levels. [Objects and sensor observations][observations]

Check the scope of an identifier when combining sources or when repeated values conflict with its stated meaning. A value may identify an object only within a source, session, or release. Use an existing mapping when several identifiers refer to the same object. If records about one object cover several events, use event identifiers when the required connection is between records from the same event.

For extracted parts or processed versions, use source mappings and processing records to identify the contributing originals. Use recorded positions or existing duplicate or overlap reports to establish which portions are shared. When reusing a report, retain the records and content it compared. [Derivation records][provenance]

## Verify links between records

For an existing table join, compare the join columns with the identifiers required by that relationship. If a join column contains missing values, check whether the join leaves those records unmatched or pairs them. Missing identifiers alone do not establish that paired records belong together. [pandas, null-key behavior][merge-api] Check how many records have each join-key value in both tables and how many matches the relationship permits. One record can correctly match several observations, such as its object's history.

If a key value occurs several times in both tables, the join pairs each record in the left table with every record in the right table that has that value. If this matches the established relationship, the repeated matches are expected. If the relationship instead specifies particular pairs, report which additional identifiers or mapping information the join needs to select them. [pandas, many-to-many joins][joins]

When a pairing still needs confirmation, use original event or part records to identify its intended partners and compare them with the actual matches. Select records whose source information can distinguish the possible matches. Rechecking the join-key values alone cannot resolve that question. If the source does not identify the intended partners, report the missing mapping information.

For missing matches, inspect the affected identifiers in both sources and the documented selection rules. Distinguish a genuinely absent observation from a missing mapping, a representation difference in the key, or an excluded source record. Return the established reason or the specific mapping fact still needed.

## Verify positions, timing, and structural links

When positions connect parts to content, check that the stored mapping uses the applicable original version, index convention, and position transformations. A text span needs the text version and offset convention; a transformed region needs the mapping to original coordinates. If the mapping remains uncertain, select a part for which the possible index conventions or coordinate conversions would locate different content. Compare the mapped extent with the original and transformed content to determine which interpretation the records support. [Original-to-chunk mappings][offsets]

For records matched by time, compare the actual selection rule with the established time relationship. Reuse the timestamp meanings, resolution, and any documented clock offsets to interpret the recorded times. When the link should connect observations of the same event, check event identity and the permitted time difference. When it should connect earlier observations to a later result, check the required order and any specified delay or range. For observations assigned to an interval, check its start and end, including whether observations at the limits belong inside it. Use the applicable collection or task requirements. If the required time relationship or a timestamp's meaning is missing, report that gap instead of choosing a new matching window. [Matching observations collected at different frequencies][matching]

When the rule's application remains uncertain, select records whose timing can distinguish the possible matches, such as several observations near one event or observations on different sides of an interval limit. Compare the actual matches with the source timestamps and collection records.

For a supplied graph, hierarchy, or structured result, check that referenced elements exist and belong to the intended case. Verify edge roles, parent links, or ordered steps against their documented definition. For a link that remains uncertain, trace its referenced elements through source identifiers or derivation records to establish which participants it connects.

## Return the verified relationships and affected records

Use existing manifests and match reports, or compute affordable counts, to compare source observations with matched and unmatched cases. Track how many times each source record appears in the output: repeated matches and dropped cases can leave the total unchanged. For records repeated by joining, sampling, or extraction, retain their source identifiers and distinguish the output count from the number of source observations.

Return the established mappings to objects, observations, and original material; the links to context or supervised results; and any documented content overlap. Include the evidence and inspected scope. For missing, incorrect, or unresolved connections, state which proposed use of the data is affected and what mapping information it still needs. Bring these results to the [original information question](../../SKILL.md#return-and-save-the-data-conclusion). These findings let the requesting task decide whether further work is needed; the audit can finish with that specific limitation. Coverage analysis and evaluation design reuse the same mappings; preparation or the responsible model method implements any selected processing change.

[observations]: https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md
[provenance]: https://www.w3.org/TR/prov-dm/#component2
[joins]: https://pandas.pydata.org/docs/user_guide/merging.html
[merge-api]: https://pandas.pydata.org/docs/reference/api/pandas.merge.html
[offsets]: https://huggingface.co/docs/course/main/chapter7/7
[matching]: https://www.epa.gov/n-steps-online/stressor-response-data-preparation
