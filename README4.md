# Progress Report: Understanding the Risk Labels

## Scope

This report focuses on what the dataset calls “risky” before judging model performance. A positive label means that two reported aircraft positions are within 5 nautical miles horizontally and 1,000 feet vertically in one frame. It is a proximity rule not a confirmed near-collision or proof that the aircraft were on a collision course.

The analysis uses a 58-minute Southern California backfill from September 25 and four roughly 30-minute samples from October 7 (6:39 AM, 10:18 AM, 2:30 PM, and 7:39 PM). The additional sessions help compare sampled times, but all four are from one day.

## How rare are positive cases?

The original snapshot had 55 positives among 8,309 pair observations (0.66%). A single snapshot cannot show whether the same situation persists across time. In the 58-minute backfill, 24,016 of 4,156,014 pair observations were positive (0.58%). Grouping observations of the same aircraft pair into a visit, with a new visit after a gap of more than 60 seconds, gives 2,200 visits across 2,078 positive aircraft pairs. The 24,016 rows therefore are not 24,016 independent situations. Visits are still rule-based groupings, not verified incidents.

The reported imbalance changes with the unit counted: 0.58% of pair observations, 2.33% of pair visits, and 2.66% of aircraft pairs were positive. About 79% of aircraft that appeared in at least one pair had a positive pair at some point in the hour. That does not mean 79% were in danger; it shows how broadly this proximity rule can apply over time. The [class-rate figure](experiments/figures/step8_rates_by_level.png) makes this change in unit clear: rates rise as repeated observations are grouped into visits, trajectories, and aircraft.

## What distinguishes risky from safe pairs?

Lateral distance and vertical separation distinguish the classes because they define the label. Other motion features provide less separation: in the risky-versus-near-miss comparison, closing speed, bearing difference, and convergence were close to 0.5 AUROC. About half of the positive pairs were converging, similar to the safe groups. The [feature distributions](experiments/figures/step7_feature_distributions.png) and [box plots](experiments/figures/step7_feature_boxplots.png) show that risky and near-miss pairs tend to be lower and slower than other safe traffic, but their motion-feature distributions overlap. The [separation and CPA plots](experiments/figures/step7_feature_scatter.png) show why strong model scores need care: the label-defining distances nearly encode the answer by construction.

The [representative trajectory plots](experiments/figures/step4_trajectories.png) and [geographic plot](experiments/figures/step4_geography.png) help inspect example paths and where positive observations occurred. They do not yet provide a systematic count of crossing, overtaking, or head-on encounters. Likewise, the [regional rate map](experiments/figures/step8_rates_by_region.png) shows that some less-busy cells have higher positive rates than the busiest Los Angeles cell, but these rates include repeated observations of the same pairs. Airport proximity has not yet been checked against an authoritative airport dataset.

## Duration and time patterns

The duration analysis covers all observed aircraft tracks in the backfill, not risky tracks versus safe tracks. It found 873 track segments and a censoring-aware median observed duration of 1,410 seconds. This is time under observation, not full flight duration. The [survival plot](experiments/figures/step9_trajectory_duration_survival.png) accounts for tracks whose collection ended before their observed segment was known to end. A direct risky-versus-safe duration comparison remains to be done.

Across the four smaples that i have collected on one day, positive pair-observation rates were 0.390% at 6:39 AM, 0.842% at 10:18 AM, 0.787% at 2:30 PM, and 0.585% at 7:39 PM. The [time-of-day plot](experiments/figures/step10_time_of_day_rates.png) shows the highest rate in the 10:18 AM sample and the lowest in the 6:39 AM sample. With only one sample at each time on one date, this is descriptive—not evidence of a repeating daily or seasonal pattern. Traffic mix and coverage may also differ between sessions.

## Takeaway

The backfill answers part of the “55 positives” question: repeated rows collapse into far fewer pair visits, and the positive class does not consistently show a distinctive convergence or heading pattern under the current label. But these are proximity labels, not confirmed safety events. The duration comparison by class, encounter-geometry taxonomy, airport validation, and multi-date time analysis remain open.

For the next report, the most useful additions are repeated collections across dates, a direct duration comparison for risky-involved and safe tracks, and systematic geometry categories based on relative motion. That evidence should come before a broad effort to optimize the GNN or its imbalance strategy.

**********************************************************************************************************

## Phase 1 — Existing Data and Current Labels
.

### Step 2: Current labels

For each snapshot, a pair is positive when lateral distance is **≤5 nautical miles** and vertical separation is **≤1,000 feet**; otherwise it is negative if both values are available. Missing values remain unlabelled and are dropped before modeling. This is a rule-based current-proximity label, not a future conflict or confirmed near-collision. Distance and vertical separation are also model inputs, so they directly encode the label rule.

## Summarize for step 3

I reviewed the project’s logistic-regression comparison. The clearest results are from the backfill-only temporal validation; they are validation results, not final test-set results. The project notes say the later multi-session split is separate, and its test set was held out for subsequent comparisons. README.md · step6_split_comparison.csv

Plain logistic regression, at the default 0.5 threshold: precision 0.837, recall 0.754, F1 0.794, average precision 0.895, and AUROC 0.9993. It found 3,300 of 4,376 validation positives, missing 1,076.
SMOTE logistic regression: precision 0.497, recall 1.000, F1 0.664, average precision 0.900, and AUROC 0.9993. It found all 4,376 positives, with more false alarms. SMOTE was selected under the project’s rule prioritizing fewer missed positives. week3_imbalance_comparison.csv · week3_imbalance_selection.md

Interpretation: The high AUROC and average precision do not show that the model predicts future conflicts. The current label is determined by same-time lateral distance and vertical separation, which are also model inputs. The project reports that removing those two features sharply reduced AUROC to about 0.75 and average precision to about 0.018—near the roughly 0.6% positive rate. That supports the concern that the model is largely reconstructing the current label rule. README.md

## step 4

Yes. I checked the model-eligible pairs against the saved split: 510 distinct aircraft pairs appear in both training and test—about 2.67% of the test pairs.

## Step 5
Reuse the ADS-B cleaning, pair-feature pipeline, existing logistic-regression and GraphSAGE models, and evaluation tools...

change the current snapshot-based labels to validated future-conflict onset labels, prevent leakage and address pair overlap, and add candidate-recall, ranking, lead-time, and end-to-end scaling evaluations.

## Phase 1 Summary

The project builds aircraft-pair features from Southern California ADS-B snapshots and compares logistic regression with GraphSAGE using a rule-based label: separation is at most 5 NM horizontally and 1,000 ft vertically. In the current multi-session test results, logistic regression outperformed GraphSAGE on average precision (0.933 vs. 0.895); these scores measure the current proximity label, not future-conflict prediction. The main limitations are that the label-defining distances are also model inputs, the collected sessions cover only two dates, and 510 aircraft pairs (2.67% of test pairs) occur in both train and test. Reuse the data-cleaning, feature, model, and evaluation pipelines; define and validate a future-onset target, handle tracking gaps and pair overlap to prevent leakage, and measure candidate-generation recall, ranking, lead time, and end-to-end graph scaling.

## Phase 2 Summary — Draft Future-Conflict Target

**Provisional; confirm with the professor before using in experiments.**

### Target definition

At each snapshot time \(t\), predict whether an eligible aircraft pair within the existing 50 NM candidate radius will enter the current proximity limits—lateral separation ≤5 NM and vertical separation ≤1,000 ft—during the next 60 seconds. Exclude pairs already within both limits at \(t\), and use only information available at \(t\) as model inputs.

### Label-generation method

Label a pair positive if a later observed paired position enters both limits during \((t, t+60\text{ s}]\). Label it negative only if valid paired observations cover the full horizon, with no gap over 30 seconds, and no threshold entry is observed. If no positive is observed and follow-up is incomplete or a gap exceeds 30 seconds, mark the example unknown and exclude it. Future observations are used only to assign labels; these are rule-defined proximity events, not confirmed collisions.

## Phase 3, Step 1 — Cleaned Input Data

Created cleaned copies of the five modeling sessions and a cleaning audit; the raw files were left unchanged. The cleaner removes ground, stale, missing/unparseable, out-of-range, and duplicate-per-aircraft-per-snapshot records, while retaining and flagging repeated position reports across distinct snapshots. It retained **219,016 of 280,961 rows**; no out-of-range coordinates or kinematics, or duplicate aircraft/snapshot records, were found. See [`data/processed/state_cleaning_audit.csv`](data/processed/state_cleaning_audit.csv) and [`src/data/clean_states.py`](src/data/clean_states.py).

The sessions had usable timestamps and a median sampling interval of about 10 seconds; one 10:18 AM session contained a 284-second gap. Across the five sessions, 228 rows had missing or unparseable required values, and 41,179 had stale or inconsistent position times and were filtered out. No invalid coordinates, speed/track values, or ICAO24 identifiers were found. There were no exact duplicate rows or duplicate aircraft records within a snapshot; 1,814 repeated position reports across different snapshots were retained and flagged.

## Phase 3, Step 2 — Sort by Aircraft and Time

Within each session, cleaned observations are now sorted by aircraft identifier (`icao24`) and then snapshot timestamp, so each aircraft’s records are in chronological order. Sessions remain separate, and repeated position reports remain flagged rather than being removed.

**Observations:** The cleaned data is now ordered chronologically for each aircraft within each session, making it easier to track aircraft over time. Repeated position reports still occur, so they are retained and flagged rather than treated as new movement.

## Phase 3, Step 3 — Future Labels Without Future Features

Implemented a separate future-labeling pipeline. Each model-input row contains pair features from prediction time only; later observations supply the `future_conflict` target and label status, but are not written as features. A positive requires a later threshold entry with at least one new aircraft position report; negatives require paired tracking through the horizon with no gap over 30 seconds. Ongoing conflicts and insufficient follow-up are excluded from model labels, not treated as negatives. The default 60-second horizon and 5 NM / 1,000 ft thresholds remain provisional pending professor confirmation. The labeling code is in [`src/labeling/future_conflicts.py`](src/labeling/future_conflicts.py); generated session datasets and an audit are written under `data/processed/future_labels/`.

Across the five sessions, **8,688,628 pair-snapshot rows** were labeled: 20,224 positive future-onset rows and 7,524,300 negatives. The other rows were excluded as ongoing conflicts (58,244), unknown current separation (4,103), or incomplete follow-up (1,081,757). These are repeated pair-time observations, not distinct conflict events. `prepare_future_model_inputs` returns only the six prediction-time features, with the target and label status kept separate; validation on a saved session confirmed neither label column enters the feature matrix.

**Observation:** Most labeled rows were negative, while many were excluded because the pair was already within the limits or did not have enough follow-up data. The model inputs contain only information from prediction time; later observations were used only to assign labels.

## Phase 3, Step 5 — Training, Validation, and Test Splits

Assigned whole collection sessions using the existing chronological split: the September 25 backfill and October 7 morning sessions for training, the 2:30 PM session for validation, and the 7:39 PM session for testing. This keeps snapshots from the same session together and tests on later data; it does not duplicate the large labeled files. The manifest is [`data/processed/future_labels/future_label_split_manifest.csv`](data/processed/future_labels/future_label_split_manifest.csv), and [`src/evaluation/future_label_splits.py`](src/evaluation/future_label_splits.py) provides a loader that excludes unknown labels.

The split contains 6,572,083 training rows (15,450 positive), 1,353,379 validation rows (3,197 positive), and 763,166 test rows (1,577 positive), before removing ongoing/unknown examples. **443 distinct aircraft-pair identities (2.52% of test pairs) recur in both train and test**, though their observations are from separate sessions; pair identifiers are not model features. The split evaluates later-session performance, not generalization to entirely unseen pairs, aircraft, dates, or seasons.

**Observation:** Keeping whole sessions in separate splits lets us test the model on later recordings without copying the large data files. Some aircraft pairs still recur across splits, so this does not test performance on entirely unseen pairs.

## Phase 3, Step 6 — Training-Only Preprocessing

Added a streaming helper that fits feature scaling using only known, usable training examples and saves the scaler; validation and test rows are not used to calculate scaling statistics. The six model features are predefined in the existing feature helper, so no data-driven feature selection has been performed.

**Observation:** Scaling statistics come from training data only, avoiding information from validation or test data leaking into preprocessing. The feature list remains fixed rather than being selected from the data.

## Phase 3, Step 7 — Positive Encounter Availability

Grouping positive forecast rows for the same aircraft pair into one episode when consecutive positive snapshots are no more than 30 seconds apart gives **4,186 positive episodes**: 3,104 training, 727 validation, and 355 test. This supports a preliminary evaluation, but the test positives come from one session on one day, so the results will not establish broad generalization; these grouped forecast episodes are an estimate, not verified real-world incidents.

**Observation:** There are 355 estimated positive episodes in the test set, enough for an initial evaluation, but the single test session limits how broadly the results can be generalized.

## Phase 3, Step 8 — Save Data and Reproduction Code

The cleaned session files and cleaning audit are saved under `data/processed/`; future-label CSVs, their audit, the split manifest, and the fitted training-only scaler are saved under `data/processed/future_labels/`. The generation code and default parameters are in [`src/data/clean_states.py`](src/data/clean_states.py), [`src/labeling/future_conflicts.py`](src/labeling/future_conflicts.py), and [`src/evaluation/future_label_splits.py`](src/evaluation/future_label_splits.py). These generated data and scaler files are Git-ignored because they are large; keep a copy separately if you need the exact processed results, and retain access to the raw input sessions to regenerate them.

To recreate the outputs, run `python -m src.data.clean_states`, then `python -m src.labeling.future_conflicts`, then `python -m src.evaluation.future_label_splits`. The audit files record the cleaning and label settings used.

## Phases 1–3 in Simple Words

- **Phase 1 — Understand the existing project:** Reviewed the ADS-B data, current proximity labels, and the logistic-regression and GraphSAGE results. The key finding was that the current label is directly defined by distance features the models also receive, so strong scores do not prove that they can predict future conflicts.
- **Phase 2 — Decide what future event to predict:** Drafted a rule for predicting whether an aircraft pair will enter the proximity limits within 60 seconds. Future observations are used only to create the label, not as prediction-time inputs. The thresholds and tracking-gap rules are provisional and should be confirmed with the professor.
- **Phase 3 — Prepare a reproducible dataset:** Cleaned the observations, generated future-conflict labels, assigned whole sessions to training, validation, and test, and fitted feature scaling using training data only. Documented the settings and how to recreate the files. This phase prepares the data; training and comparing the future-conflict models is still to be done.

## Phase 4, Step 1 — Aircraft as Graph Nodes

`build_nodes` in [`src/graph/sparse_graph.py`](src/graph/sparse_graph.py) turns one snapshot into one node per usable airborne aircraft, using the existing cleaning rules. Each node carries latitude, longitude, altitude (barometric, else geometric), speed, and heading as sine/cosine; row position is the node index. Only that snapshot's reported state is used, so no future information enters the nodes. Checked on a real 7:39 PM snapshot: 169 aircraft gave 169 unique nodes.

Simple words: In Step 1, I made each aircraft in a snapshot into one "dot" (a node) in a graph. Each dot stores what we know about that plane at that moment: its position, altitude, speed, and direction.

One snapshot at a time: the function only looks at one moment in time. It never uses what happens later, so nothing from the future leaks in.
Unusable aircraft are skipped: planes on the ground or with bad data are left out, using the same cleaning rules as Phase 3.
Tested: I checked it on small test cases and on a real snapshot, where 169 aircraft became 169 dots.

## Phase 4, Step 2 — Candidate-Edge Rule

**Rule (provisional):** connect two aircraft when their current lateral distance is at most **15 NM** (`CANDIDATE_RADIUS_NM` in [`src/graph/sparse_graph.py`](src/graph/sparse_graph.py)). A fixed-radius rule matches the 5 NM conflict threshold and the physical limit on how far aircraft can close in 60 seconds, whereas a fixed neighbor count would link distant aircraft in sparse airspace and drop close ones in dense airspace.

**Evidence:** Across the 20,224 positive rows in the five sessions, the farthest pair at prediction time was 19.8 NM apart, and the 99th percentile was 9.4 NM. Compared with the previous 50 NM pair radius:

| Radius | Share of future-conflict positives inside | Share of all candidate pairs kept |
|---|---|---|
| 10 NM | 99.38% | 7.7% |
| **15 NM** | **99.91%** | **15.6%** |
| 20 NM | 100.00% | 25.1% |
| 30 NM | 100.00% | 48.4% |

15 NM keeps nearly all conflicts while removing about 84% of pairs. Use 20 NM if complete recall matters more than sparsity. These figures are measured on this dataset and the provisional 60-second label, so they should be rechecked if the label changes; the full recall report is Step 8.

Simple words: In Step 2, I picked the rule for connecting aircraft in the graph. Two planes get a line (an edge) between them only if they are within 15 nautical miles of each other.

Observations:
- Conflicts start close: almost every future conflict (99.91%) began with the two planes less than 15 NM apart. The farthest was 19.8 NM.
- Most pairs are irrelevant: a 15 NM radius removes about 84% of all possible pairs, so the graph stays small and fast.
- Trade-off: a bigger radius, such as 20 NM, catches every conflict but keeps more pairs. I chose 15 NM as a balance.
- Why a radius: a fixed number of neighbors would link far-apart planes in quiet airspace and miss close ones in busy airspace.

This is provisional, because it depends on the 60-second label chosen in Phase 2. Nothing is applied yet; Step 6 will use the rule to build the edges.

## Phase 4, Step 3 — Edge Direction Convention

**Decision:** edges are **undirected**. Each candidate pair is stored once, with the lower node index first, and the GraphSAGE message-passing step reads it in both directions so both aircraft receive information from the other. The conflict label is also about the pair, not one aircraft acting on the other, so a pair has one score regardless of order. This matches how the existing GraphSAGE code builds its graphs (one stored pair per edge, both directions for message passing). The convention is recorded next to `CANDIDATE_RADIUS_NM` in [`src/graph/sparse_graph.py`](src/graph/sparse_graph.py) and will be applied when the edges are built in Step 6.

Simple words: In Step 3, I decided a connection between two aircraft has no direction. "A–B" and "B–A" are the same line, stored once, and both planes learn from each other.

Observations:
- A conflict involves both aircraft equally, so a one-way edge would not describe it well.
- Storing each pair once avoids scoring or counting the same pair twice, and gives half as many stored edges as a directed graph would.
- Nothing is built yet; this is a rule that Step 6 follows.

### Step 3 in Simple Words

**What I did:** I decided how to treat the connection (edge) between two aircraft. An edge can be directed (A→B differs from B→A) or undirected (A–B is one link). I chose **undirected**.

- A conflict involves both aircraft equally, so "A near B" and "B near A" are the same fact.
- Each pair is stored **once**, with the lower aircraft number first, so there are no duplicates.
- During GraphSAGE message passing, information flows **both ways**: A learns from B, and B learns from A.
- Each pair gets **one score** (for example 0.91 for A–F), which is what the ranking table needs.

**What I observe:**
- Undirected storage halves the stored edge count compared with a directed graph, which helps the sparse-graph speed argument.
- It matches the existing GraphSAGE code, so no code change is needed.
- This was a decision, not a computation. The only code change is a comment in [`src/graph/sparse_graph.py`](src/graph/sparse_graph.py); Step 6 applies the rule when it builds the edges.

## Phase 4, Step 4 — Prediction-Time Node and Edge Features

**Node features** (from Step 1, `build_nodes`): latitude, longitude, altitude (m), speed (m/s), and heading as sin/cos. Each comes from that aircraft's current reported state.

**Edge features** (`build_edge_features` in [`src/graph/sparse_graph.py`](src/graph/sparse_graph.py)): one row per candidate edge, computed from the two nodes' current state only: lateral distance (NM), vertical separation (m), closing speed (m/s), bearing difference (deg), log time to closest approach, and a has-closest-approach flag. These are the same six features, formulas and transforms as the pairwise baseline (`MODEL_FEATURES`), so the baseline and GraphSAGE see identical pair information. A test checks that the graph edge features equal the baseline pipeline's values for the same pair.

Simple words: In Step 4, I decided what facts the model gets. Each plane (dot) carries its own position, height, speed and heading. Each connection (line) carries facts about the two planes together: how far apart they are, how fast they are closing, and when they would be closest.

Observations:
- The edge features are the same as the baseline's, so any GraphSAGE gain comes from the surrounding traffic, not from extra pair information.
- Distance and vertical separation are still included, so the baseline can still partly rebuild the label rule. Dropping them is an open choice for the later model comparison.
- Only current-snapshot data is used; no future information. Step 5 documents this check.
## Phase 4, Step 5 — Prediction-Time Information Only

**Rule:** a graph is built from one snapshot at time *t*, and nothing else. `build_nodes` rejects input with more than one `snapshot_time`, and node and edge features (`NODE_COLUMNS`, `EDGE_FEATURE_COLUMNS`) are computed only from that snapshot's reported positions, altitudes, speeds and headings. The labels (`future_conflict`, `future_conflict_status`) are never graph inputs; they are attached separately to the candidate edges for training and evaluation only. The candidate rule (Step 2) uses current distance only. A test in `tests/test_sparse_graph.py` checks that label columns do not change the graph, that they are not feature columns, and that mixed-time input is rejected.

Simple words: In Step 5, I made sure the graph only knows what a controller could know right now. It never sees what happens in the next 60 seconds. The answer key (the label) is kept separate and is used only to grade the model.

Observations:
- The leak protection is built into the code (one snapshot only, label columns not used), not just promised.
- The 15 NM radius was chosen by looking at future conflicts, but it is a fixed rule applied to current distance only, so it does not use future data when the graph is built. If the radius is later tuned, use training sessions only.

## Phase 4, Step 6 — Efficient Neighbor Search

**Method:** `build_candidate_edges` in [`src/graph/sparse_graph.py`](src/graph/sparse_graph.py) builds a scikit-learn `BallTree` on great-circle (haversine) distance and asks it for each aircraft's neighbours within `CANDIDATE_RADIUS_NM` (15 NM). It never builds the all-pairs distance table, which is what makes the old method O(N²). Pairs are returned once with the lower index first (Step 3). Edge features (Step 4) are then computed only for these candidate edges.

**Checks:** a test on 300 random aircraft confirms the edge set is exactly the same as a brute-force all-pairs check, and that edges are undirected.

**Timing** (synthetic aircraft spread uniformly over a 3° × 4° box; this measures the method, not real traffic; the first row includes start-up cost):

| Aircraft N | All possible pairs | Candidate edges (≤ 15 NM) | Tree search (ms) | Brute-force distance of all pairs (ms) |
|---|---|---|---|---|
| 100 | 4,950 | 84 | 32.6 | 2.0 |
| 250 | 31,125 | 610 | 3.5 | 6.6 |
| 500 | 124,750 | 2,221 | 6.1 | 15.5 |
| 1,000 | 499,500 | 9,114 | 10.0 | 74.6 |
| 5,000 | 12,497,500 | 228,304 | 105.1 | 3,066.9 |

Simple words: In Step 6, I changed how we find nearby planes. Instead of measuring the distance between every possible pair of planes, the code uses a spatial lookup that only checks planes that are actually close, like looking at the neighbours on your street instead of calling every house in the city.

Observations:
- With 5,000 aircraft, the tree search took about 0.1 s versus about 3 s for just the all-pairs distance step, and the gap grows as N grows.
- At N = 100 brute force is faster, because the tree has a fixed setup cost. The tree pays off at larger N.
- The number of edges grows roughly with N times the average neighbours, not N², which supports the sparse-graph argument. Real traffic is clustered around airports, so real degree will be higher; Step 7 measures it on the data.

## Phase 4, Step 7 — Counts and Average Degree per Snapshot

**What is recorded:** `build_graph` in [`src/graph/sparse_graph.py`](src/graph/sparse_graph.py) builds the whole graph for one snapshot (nodes, candidate edges, edge features) and returns its counts. `snapshot_graph_counts` repeats it for every snapshot, recording aircraft, all possible pairs, candidate edges, and average degree (2 × edges ÷ aircraft, since each undirected edge touches two aircraft). Run `python -m src.graph.sparse_graph` to write one CSV per session to `data/processed/graph_stats/` (Git-ignored, regenerated from `cleaned_states/`).

| Session | Snapshots | Mean aircraft | Mean all possible pairs | Mean candidate edges (max) | Mean average degree (max) |
|---|---|---|---|---|---|
| backfill 1790375809 | 349 | 265.7 | 35,192 | 1,754 (2,037) | 13.2 (14.7) |
| session 06:39 AM | 167 | 103.0 | 5,339 | 238 (445) | 4.4 (7.0) |
| session 10:18 AM | 145 | 289.7 | 41,865 | 2,369 (2,661) | 16.4 (18.7) |
| session 02:30 PM | 168 | 236.6 | 27,894 | 1,356 (1,669) | 11.4 (13.3) |
| session 07:39 PM | 169 | 161.7 | 13,012 | 762 (996) | 9.4 (11.6) |
| **All** | **998** | **219.5** | | **1,354** | **11.3** (median 12.4, max 18.7) |

Simple words: In Step 7, I counted how big the graph is in every snapshot: how many planes, how many connections, and how many connections each plane has on average.

Observations:
- Across all 998 snapshots, the 15 NM rule keeps only about 5.2% of all possible pairs.
- The average plane has about 11 neighbours (maximum 18.7 in any snapshot), which is close to the "about 10 neighbours" in the professor's Ho example(in the email). The graph size grows with the number of aircraft times neighbours, not with N².
- Busier sessions have a higher degree (10:18 AM: 16.4; 06:39 AM: 4.4), so the saving is smaller in busy airspace but still large.
- These counts are over the full cleaned data, not only the labeled rows, so they include the pre-conflict and ongoing pairs that Phase 3 excluded from labels.

## Phase 4, Step 8 — Candidate-Generation Recall

**What is measured:** for every positive (future-conflict) pair, the graph is rebuilt from the cleaned states of that snapshot exactly as at prediction time (`build_nodes`, then `build_candidate_edges` at 15 NM), and the pair is checked for membership among the edges. Code: [`src/graph/candidate_recall.py`](src/graph/candidate_recall.py); run `python -m src.graph.candidate_recall` (writes `data/processed/graph_stats/candidate_recall.csv`, Git-ignored). Episodes are the Phase 3 Step 7 groups (new episode after a gap above 30 s). Two episode measures are reported: **any row** (the episode is flagged at least once before the conflict) and **first row** (it is flagged at its earliest warning time).

| Split | Positive rows | Rows in candidates | Row recall | Episodes | Episode recall (any row) | Episode recall (first row) |
|---|---|---|---|---|---|---|
| Train | 15,450 | 15,433 | 99.89% | 3,104 | 100% | 99.65% (3,093) |
| Validation | 3,197 | 3,195 | 99.94% | 727 | 100% | 99.72% (725) |
| Test | 1,577 | 1,577 | 100% | 355 | 100% | 100% |
| **All** | **20,224** | **20,205** | **99.91%** | **4,186** | **100%** | **99.69% (4,173)** |

Simple words: In Step 8, I checked whether the graph throws away real conflicts. If a conflict pair is not connected in the graph, the model never gets to score it, so this number is the upper limit on what the model can catch.

Observations:
- The 15 NM graph keeps 99.91% of future-conflict rows (19 of 20,224 are missed), and every one of the 4,186 conflict episodes appears as an edge at least once before the conflict.
- At the very first warning moment, 13 episodes (0.31%) were still outside 15 NM, but they came within range in a later snapshot.
- The test session has 100% recall. The radius was chosen by looking at all sessions together, so the test figure is not fully independent; if the radius is retuned, use the training sessions only.
- Limitation: the Phase 3 labels only contain pairs within 50 NM, so a conflict pair that was farther than 50 NM at prediction time is outside the labeled data and not counted here.

## Phase 4 Deliverable — Graph Construction and Report

**Graph-construction function:** `build_graph(snapshot)` in [`src/graph/sparse_graph.py`](src/graph/sparse_graph.py). For one snapshot it returns the nodes (Step 1), undirected candidate edges within 15 NM (Steps 2, 3, 6), edge features (Step 4), and the counts (Step 7). It uses only that snapshot's information (Step 5).

| Item | Result |
|---|---|
| Construction method | BallTree (haversine) radius search; no all-pairs distance table. Matches brute force exactly (tested). 5,000 aircraft: about 0.1 s versus about 3 s for the all-pairs distance step alone. |
| Candidate rule | Lateral distance of at most 15 NM, undirected, each pair stored once |
| Candidate counts (998 snapshots) | Mean 219.5 aircraft and 1,354 candidate edges per snapshot (maximum 2,661 edges) |
| Graph density | Candidate edges are about 5.2% of all possible pairs; average degree 11.3 (median 12.4, maximum 18.7) |
| Candidate-generation recall | 99.91% of future-conflict rows (20,205 of 20,224); 100% of the 4,186 conflict episodes appear as an edge at least once; 99.69% at their first warning time. Test split: 100% |

Simple words: The graph now keeps about 1 in 20 possible pairs, builds without checking every pair, and still keeps almost every real future conflict, so the model has few missed conflicts to worry about.

Observations:
- Sparse and complete enough: the graph is about 20 times smaller than all pairs while losing under 0.1% of conflict rows.
- The 15 NM radius, 60-second horizon and the label thresholds are provisional until the professor confirms them. Rerun `python -m src.graph.sparse_graph` and `python -m src.graph.candidate_recall` if they change.

## Phase 5, Step 1 — Logistic Regression Trained on the Future-Conflict Label

**What changed:** the baseline is still plain logistic regression (scikit-learn `StandardScaler` followed by `LogisticRegression(max_iter=5000, random_state=42)`, no class weighting or SMOTE), but its target is now `future_conflict` from Phase 3 instead of the current-proximity label. Code: [`src/baselines/future_logistic_regression.py`](src/baselines/future_logistic_regression.py); run `python -m src.baselines.future_logistic_regression`. The model is saved to `models/future_logistic_regression.joblib` (Git-ignored).

**Training data:** known-label pairs from the training sessions only, kept only if they are Phase 4 candidate edges (lateral distance of at most 15 NM). That gives 828,423 pairs, of which 15,433 are positive (1.86%). The 17 training positives outside 15 NM are not available to either model. The scaler is fitted inside the pipeline on these training rows only.

Simple words: In Step 1, I kept the simple model but changed what it learns. It now learns to predict whether two planes will get too close in the next 60 seconds, not whether they are too close right now. It only studies the training sessions, and only pairs that would be connected in the graph.

Observations:
- The training set is small compared with the 5.7 million rows in the Phase 3 training split, because the 15 NM rule keeps only the nearby pairs, and the positive rate rises to 1.86%.
- No test or validation data was used. Predictions, thresholds and evaluation come in the next steps.

## Phase 5, Step 2 — Prediction-Time Information Only

**Check:** the trained model's input columns were read back from the saved file, and they are exactly the six pair features in `MODEL_FEATURES`: `lateral_distance_nm`, `vertical_separation_m`, `closing_speed_mps`, `bearing_difference_deg`, `log_time_to_cpa`, `has_cpa`. All six are computed from the two aircraft's reported state at the prediction snapshot, with the same formulas as the GraphSAGE edge features (Phase 4, Step 4). The label (`future_conflict`), its status, and the snapshot and aircraft identifiers are separated out by `prepare_future_model_inputs` and are never inputs. An existing test, `test_future_targets_and_status_are_not_model_features` in `tests/test_future_conflicts.py`, enforces this, and the scaler is fitted on training rows only.

Simple words: In Step 2, I checked that the simple model only sees what is known right now: how far apart two planes are, their height difference, how fast they are closing, their heading difference, and the estimated closest-approach time. It never sees the answer or anything from the next 60 seconds.

Observations:
- The model's six input columns match the expected list exactly, so no label or future column slipped in.
- Distance and vertical separation define the label's thresholds, so this baseline can partly rebuild the labelling rule. The professor's email raised this concern. Dropping them is an open option for the comparison.
- No new code was needed for this step, only the check and this record.

## Phase 5, Step 3 — Same Pairs, Splits and Target as GraphSAGE

**One shared definition:** `load_split(split)` in [`src/baselines/future_logistic_regression.py`](src/baselines/future_logistic_regression.py) defines the evaluation set, and GraphSAGE must score exactly these pairs. A pair is **eligible** when (1) its future-conflict label is known (`positive` or `negative`; ongoing and unknown-follow-up pairs are excluded as in Phase 3), (2) it is a Phase 4 candidate edge (lateral distance of at most 15 NM), and (3) its six features are finite. The target is `future_conflict` (60-second horizon), and the splits are the Phase 3 chronological session splits.

| Split | Sessions | Eligible pairs | Positive | Positive rate |
|---|---|---|---|---|
| Train | backfill, 06:39 AM, 10:18 AM | 828,423 | 15,433 | 1.86% |
| Validation | 02:30 PM | 186,418 | 3,195 | 1.71% |
| Test | 07:39 PM | 105,856 | 1,577 | 1.49% |

**Consistency check:** the positive counts (15,433, 3,195, 1,577) equal the "rows in candidates" counts from the Phase 4 recall measurement, which used the BallTree edges. So the distance filter used here selects the same positives as the graph's candidate edges.

Simple words: In Step 3, I fixed the exam for both models. They are trained, tuned and tested on the same sessions, the same pairs (only those connected in the graph), and the same question (will this pair get too close in 60 seconds?). That way any difference in score comes from the model, not from different data.

Observations:
- The test session has the lowest conflict rate (1.49%), so the test task is slightly harder than training in terms of class balance, and test scores should be read with that in mind.
- The 19 conflict rows that fall outside 15 NM are not eligible for either model. Both models share that limit.
- GraphSAGE should not use `load_split` for its own features, only to decide which pairs to score and with which labels.

## Phase 5, Step 4 — Probability for Each Candidate Pair

**What is produced:** `save_predictions` in [`src/baselines/future_logistic_regression.py`](src/baselines/future_logistic_regression.py) scores every eligible pair of the validation and test splits (the Step 3 set) with `predict_proba` and writes one row per pair: `snapshot_time`, `icao24_a`, `icao24_b`, the true `future_conflict` label, and `probability` (the predicted chance of entering a proximity conflict within 60 seconds). Run `python -m src.baselines.future_logistic_regression`; files are saved to `data/processed/future_predictions/logreg_validation_predictions.csv` and `logreg_test_predictions.csv` (Git-ignored, regenerated by the command). The model was fitted on training data only.

| Split | Pairs scored | Probabilities in 0–1 | Missing | Duplicate pairs | Mean probability | Actual positive rate |
|---|---|---|---|---|---|---|
| Validation | 186,418 | yes | 0 | 0 | 0.0171 | 1.71% |
| Test | 105,856 | yes | 0 | 0 | 0.0151 | 1.49% |

Simple words: In Step 4, the model gave every nearby pair of planes a score between 0 and 1: its estimate of how likely the pair is to get too close within 60 seconds. These scores are saved so they can be ranked, thresholded and compared with GraphSAGE.

Observations:
- Every eligible pair got exactly one probability, with no gaps or duplicates.
- The average predicted probability is almost the same as the real conflict rate (1.71% versus 1.71%, and 1.51% versus 1.49%), so the model's scores are well calibrated on average.
- The probabilities are not yet turned into yes/no decisions. The threshold is chosen from validation data in Step 5, and results are measured afterwards.

## Phase 5, Step 5 — Threshold Chosen on Validation Data Only

**Method:** the threshold is picked by `fit_threshold` in [`src/evaluation/threshold.py`](src/evaluation/threshold.py), the project's existing rule (a missed conflict costs 5 times a false alarm), moved out of `src/gnn/train.py` into a module that does not need PyTorch, so GraphSAGE and the baseline use the same code. It reads only the validation predictions (`logreg_validation_predictions.csv`) and never sees the test set. The chosen value is saved with `"chosen_on": "validation"` in `data/processed/future_predictions/logreg_threshold.json` by `python -m src.baselines.future_logistic_regression`.

**Chosen threshold: 0.1557.** A pair is flagged as a likely conflict when its probability is at least this value. As a sanity check, the same fixed threshold gives:

| Split | Pairs flagged | True conflicts caught | False alarms | Missed | Precision | Recall |
|---|---|---|---|---|---|---|
| Validation (used to choose it) | 6,018 | 2,288 | 3,730 | 907 | 0.380 | 0.716 |
| Test (applied, not tuned) | 2,860 | 1,096 | 1,764 | 481 | 0.383 | 0.695 |

Simple words: In Step 5, I decided how high a score must be before the model raises an alarm: 0.1557. I picked that number using only the validation session. The test session was kept hidden until I applied that fixed number. Missing a real conflict is treated as five times worse than a false alarm, so the number is low enough to catch most conflicts.

Observations:
- Validation and test behave almost the same (precision 0.380 versus 0.383, recall 0.716 versus 0.695), which suggests the threshold is not overfitted to the validation session.
- Roughly 2 of every 3 alarms are false, which is the cost of catching about 70% of conflicts. The full metric set (F1, average precision, Recall@K, false positives per time window) comes in the later evaluation phase.
- The 5:1 cost is a project choice carried over from the earlier phases, not a value from the professor, so it is worth confirming.

## Phase 5, Step 6 — Recorded Features, Preprocessing, Settings and Prediction Time

**Where:** `write_run_record` in [`src/baselines/future_logistic_regression.py`](src/baselines/future_logistic_regression.py) saves everything to `data/processed/future_predictions/logreg_run_record.json` each time `python -m src.baselines.future_logistic_regression` runs (Git-ignored; regenerated by the command). The trained model is `models/future_logistic_regression.joblib`.

| Item | Recorded value |
|---|---|
| Features (6) | `lateral_distance_nm`, `vertical_separation_m`, `closing_speed_mps`, `bearing_difference_deg`, `log_time_to_cpa`, `has_cpa` |
| Feature prep | Time to closest approach capped at 3,600 s, then log(1 + t); `has_cpa` = 1 if a closest approach exists |
| Scaling | `StandardScaler` fitted on the 828,423 training pairs only; the mean and scale of every feature are stored in the record |
| Eligible pairs | Known label (positive or negative) and lateral distance of at most 15 NM |
| Model | scikit-learn `LogisticRegression`: L2 penalty (default), C = 1.0, solver lbfgs, max_iter = 5000, random_state = 42, no class weights, no SMOTE |
| Threshold | 0.1557, chosen on validation only (5:1 miss-to-false-alarm cost) |
| Prediction time | Features are taken from the snapshot at time *t* (current state only) and the model predicts conflict onset within 60 s after *t* |
| Scoring time | Scoring the test set (105,856 pairs in 166 snapshots) took 0.014 s, about 0.08 ms per snapshot (model scoring only, after the pairs were loaded) |

Simple words: In Step 6, I wrote down everything needed to rebuild this model and get the same results: which six facts it uses, how they are prepared and scaled, the model settings, the alarm threshold, and the moment it predicts from (now, looking 60 seconds ahead). I also timed how fast it scores, for the speed comparison later.

Observations:
- Learned weights (on scaled features): vertical separation −14.6 and lateral distance −3.0 are by far the largest. So the baseline relies mostly on current distance and height gap, which are exactly the label's thresholds. This supports the professor's concern and the plan to run a version without them last.
- The scoring time covers only the model step. The professor's inference-time comparison should also include building the pair features, since the sparse graph removes most of that work. That belongs in the later runtime phase.
- Re-running the command reproduces the same model, because the data, splits and `random_state` are fixed.

## Phase 5, Step 6b — Second Version Without Distance and Vertical Separation

**What it is:** the same logistic regression, data, splits, scaler, and validation-only threshold rule, but with `lateral_distance_nm` and `vertical_separation_m` removed. Those two define the label thresholds (5 NM, 1,000 ft), so the main baseline can partly rebuild the rule from them. The variant keeps only `closing_speed_mps`, `bearing_difference_deg`, `log_time_to_cpa` and `has_cpa`. It comes from `feature_names(include_label_features=False)`; both versions are produced by `python -m src.baselines.future_logistic_regression` (variant files end in `_no_distance`, for example `logreg_no_distance_run_record.json`).

**Test results** (each at its own threshold chosen on validation only; 105,856 pairs, 1,577 positive, 1.49% positive rate):

| Model | Features | Threshold | Flagged | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|---|---|---|
| Main baseline | 6 | 0.1557 | 2,860 | 0.383 | 0.695 | 0.494 | 0.439 |
| Without distance and vertical separation | 4 | 0.0417 | 0 | 0.000 | 0.000 | 0.000 | 0.026 |

Validation average precision: 0.476 (main) and 0.034 (variant). A model that guesses at random would score about 0.015 (the positive rate).

Simple words: I took away the two facts that define the label (how close, and how far apart in height) and asked the same simple model to try again. Without them it can barely tell dangerous pairs from safe ones. It scores only a little better than guessing, and at the chosen alarm level it raises almost no alarms.

Observations:
- The main baseline's skill comes almost entirely from current distance and vertical separation. Closing speed, heading difference and closest-approach time alone carry very little signal in this model.
- This is why the professor's concern matters: a strong baseline here is mostly the labelling rule, so the fairer test of GraphSAGE is whether surrounding traffic adds information beyond those two features.
- The four-feature variant is a weak reference, not a competitor. If GraphSAGE is also run without the two features, the comparison of interest is GraphSAGE against this near-chance baseline.
- The variant's threshold (0.0417) flags almost nothing because no probability level separates conflicts well under the 5:1 cost rule, so look at average precision for it.

## Phase 5 Deliverable — Reproducible Logistic Regression Baseline

**Reproduce:** `python -m src.baselines.future_logistic_regression` trains both versions on the training sessions, scores validation and test, picks each threshold on validation only, and writes everything below. Code: [`src/baselines/future_logistic_regression.py`](src/baselines/future_logistic_regression.py) and [`src/evaluation/threshold.py`](src/evaluation/threshold.py). All outputs are under `data/processed/future_predictions/` and `models/` (Git-ignored, regenerated by the command).

| Deliverable item | Where |
|---|---|
| Test predictions (one probability per eligible pair) | `logreg_test_predictions.csv` (main), `logreg_no_distance_test_predictions.csv` |
| Evaluation results | `test_results` and `validation_results` in `logreg_run_record.json` and `logreg_no_distance_run_record.json`, summarized in Step 6b |
| Feature list, preprocessing, settings, prediction time | `logreg_run_record.json` (Step 6) |
| Threshold (validation only) | `logreg_threshold.json` |

Headline test result (main baseline, six features): precision 0.383, recall 0.695, F1 0.494, average precision 0.439 on 105,856 eligible pairs. Remaining metrics from the professor's list (Recall@K, false positives per time window, lead time, runtime scaling) are for the later comparison phase, where GraphSAGE is scored on exactly these pairs.

## Phase 5 Deliverable — Full Report (Separate Write-Up)

**Decision:** the **main baseline is the six-feature logistic regression**, which keeps lateral distance and vertical separation. GraphSAGE receives the same six edge features, so the comparison is fair. The four-feature version (without those two) is a secondary reference that shows how much the baseline depends on them.

**Reproduce:** run `python -m src.baselines.future_logistic_regression` from the project root, after the Phase 3 labels exist. It trains both versions on the training sessions only, scores the validation and test sessions, picks each threshold on validation only, and writes all outputs. Code: [`src/baselines/future_logistic_regression.py`](src/baselines/future_logistic_regression.py) and [`src/evaluation/threshold.py`](src/evaluation/threshold.py). The data, splits and `random_state` (42) are fixed, so re-running gives the same model and predictions. Outputs are under `data/processed/future_predictions/` and `models/` (Git-ignored, regenerated by the command).

**Setup (main baseline)**

| Item | Value |
|---|---|
| Target | `future_conflict`: enters 5 NM and 1,000 ft within 60 s after prediction time (provisional definition) |
| Features (6) | `lateral_distance_nm`, `vertical_separation_m`, `closing_speed_mps`, `bearing_difference_deg`, `log_time_to_cpa`, `has_cpa`, all from the snapshot at prediction time |
| Eligible pairs | Known label and lateral distance of at most 15 NM (the Phase 4 candidate edges), the same pairs GraphSAGE is scored on |
| Splits | Train: backfill, 06:39 AM, 10:18 AM sessions. Validation: 02:30 PM. Test: 07:39 PM |
| Model | `StandardScaler` (fitted on training pairs only) then `LogisticRegression` (C = 1.0, lbfgs, max_iter = 5000, random_state = 42, no class weights, no SMOTE) |
| Threshold | 0.1557, chosen on validation only (a missed conflict costs 5 times a false alarm) |

**Test results** (test session: 105,856 eligible pairs, 1,577 positive, 1.49% positive rate; each model uses its own validation-chosen threshold)

| Model | Pairs flagged | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|---|
| **Main baseline (6 features)** | 2,860 | **0.383** | **0.695** | **0.494** | **0.439** |
| Reference (4 features, no distance) | 0 | 0.000 | 0.000 | 0.000 | 0.026 |

For reference, random guessing gives an average precision of about 0.015. On the validation session the main baseline scored precision 0.380, recall 0.716, F1 0.497 and average precision 0.476, close to its test result.

**Files**

| Item | Where |
|---|---|
| Test predictions (one probability per eligible pair) | `data/processed/future_predictions/logreg_test_predictions.csv` (main), `logreg_no_distance_test_predictions.csv` |
| Validation predictions | `logreg_validation_predictions.csv`, `logreg_no_distance_validation_predictions.csv` |
| Evaluation results, feature list, preprocessing, settings, prediction time | `logreg_run_record.json` (main), `logreg_no_distance_run_record.json` |
| Threshold | `logreg_threshold.json`, `logreg_no_distance_threshold.json` |
| Trained models | `models/future_logistic_regression.joblib`, `models/future_logistic_regression_no_distance.joblib` |

Simple words: I retrained the simple model to predict whether two planes will get too close in the next 60 seconds. It is tested fairly, on the same pairs and sessions that GraphSAGE will use. On the test session it catches about 70% of the future conflicts, and about 38% of its alarms are real. Everything needed to rebuild it is saved, and one command reproduces it.

Observations:
- The baseline's skill comes almost entirely from current distance and vertical separation. Without them the model is close to guessing. This matches the professor's point that logistic regression can largely rebuild the labelling rule.
- The fair question for GraphSAGE is therefore whether surrounding traffic adds information beyond those two features, not only whether it beats 0.439 average precision.
- Remaining metrics from the professor's list (Recall@K, false positives per time window, lead time, inference-time and runtime scaling) belong to the later comparison phase, where GraphSAGE is scored on exactly these pairs.
- The 60-second horizon, 5 NM / 1,000 ft thresholds, 15 NM radius and 5:1 cost are provisional project choices, still to be confirmed with the professor.

## Phase 6, Step 1 — Provide GraphSAGE the Sparse Graph

**Implementation:** `sparse_snapshot_to_graph` in [`src/gnn/data.py`](src/gnn/data.py) converts one prediction-time snapshot to the PyTorch Geometric `Data` object used by [`src/gnn/model.py`](src/gnn/model.py). It uses the Phase 4 15 NM BallTree candidate edges, the six current-state node features (latitude, longitude, altitude, speed, and heading sin/cos), and the six current pair features. Each undirected candidate pair is stored once in `edge_label_index` for scoring and in both directions in `edge_index` for GraphSAGE message passing. No label or future data is included.

Aircraft without a finite node feature (for example, no reported altitude) and candidate pairs without finite pair features are omitted, matching the usable-feature requirement of the logistic-regression comparison. The function provides the graph inputs only; future-conflict labels are added separately for training in a later step.

Simple words: In Step 1, I connected the graph we already built to GraphSAGE. GraphSAGE now receives each plane's current position, altitude, speed and heading, plus links to nearby planes and facts about each linked pair. The links are sparse, so far-away pairs are not included.

Observations:
- GraphSAGE receives one graph per snapshot, with every candidate link available in both directions for information sharing.
- Pair labels are deliberately absent at this step, so future outcomes cannot leak into the model inputs.
- A focused test checks the node features, candidate-pair indices, two-way message-passing edges and pair-feature dimensions. Run `python -m unittest tests.test_gnn` when the PyTorch and PyTorch Geometric dependencies are installed.

## Phase 6, Step 2 — Contextualized Aircraft Embeddings

The existing `GraphSAGEEdgeClassifier.encode` method in [`src/gnn/model.py`](src/gnn/model.py) passes each node's features through its GraphSAGE convolution layers, using the sparse graph's `edge_index`. Each layer combines an aircraft's current representation with aggregated representations from its direct neighbors; stacking layers lets information travel farther through the graph. The output is one contextualized embedding per aircraft. This step uses the graph from `sparse_snapshot_to_graph` and adds no new model component.

Simple words: GraphSAGE starts with what is known about each plane. It then lets each plane gather information from the nearby planes connected to it. The result is a richer summary for each plane that includes some of its neighbors' situation.

Observations:
- The model already had the GraphSAGE encoder, so Step 2 reuses it rather than adding duplicate code.
- A focused test checks that encoding returns one finite embedding per node and that using neighbor edges changes the embeddings compared with encoding without edges. Run `python -m unittest tests.test_gnn` when PyTorch and PyTorch Geometric are available.

## Phase 6, Step 3 — Candidate-Pair Representations

The existing `pair_representations` method in [`src/gnn/model.py`](src/gnn/model.py) creates one representation for each candidate pair in `edge_label_index`. It combines the two aircraft embeddings symmetrically—sum, absolute difference, and elementwise product—then appends the six current pair features from `pair_attr` (distance, vertical separation, closing speed, bearing difference, log time to closest approach, and its availability flag). Thus swapping the aircraft order does not change the pair representation, and every candidate edge has one representation.

Simple words: GraphSAGE first makes a neighbor-aware summary for each plane. For every candidate pair, the model puts the two summaries together, adds the facts about their current separation and movement, and makes one combined description of that pair.

Observations:
- This pair-combination code already existed in the GraphSAGE model, so I reused it without adding another implementation.
- A focused test checks that there is one representation per candidate pair, that its size includes both endpoint summaries and pair features, and that the pair features are included unchanged. Run `python -m unittest tests.test_gnn` when PyTorch and PyTorch Geometric are available.

## Phase 6, Step 4 — Future-Conflict Edge Classification

The existing `GraphSAGEEdgeClassifier` in [`src/gnn/model.py`](src/gnn/model.py) turns each candidate pair representation into one logit. `sparse_snapshot_to_graph(snapshot, future_labels)` in [`src/gnn/data.py`](src/gnn/data.py) now aligns known `future_conflict` labels with candidate pairs for that snapshot. The full sparse candidate graph remains available for message passing; only pairs with known positive/negative labels are included in `edge_label_index`, `pair_attr`, and `edge_label` for supervised classification. Unknown or unlabeled candidate edges can still provide graph context but are not used as training targets. Sigmoid converts classifier logits to probabilities; training and the probability evaluation pipeline come in subsequent steps.

Simple words: In Step 4, GraphSAGE gets one answer for each labeled nearby pair: how likely the pair is to enter a conflict within the next 60 seconds. It can still learn context from nearby aircraft whose future answer is unknown, but it does not train on those unknown answers.

Observations:
- Labels are matched to candidate edges by the two aircraft identifiers, regardless of pair order, and must belong to the same snapshot.
- The classifier returns one logit per labeled candidate pair; applying sigmoid gives a probability from 0 to 1.
- A focused test checks label alignment and probability output. Run `python -m unittest tests.test_gnn` when PyTorch and PyTorch Geometric are available.

## Phase 6, Step 5 — Tune Model Settings on Validation Only

The small tuning runner is [`src/gnn/future_tuning.py`](src/gnn/future_tuning.py). Run `python -m src.gnn.future_tuning`. It trains each configuration on the training sessions and selects the best by **validation average precision**. It does not load or inspect the test split. Scaling statistics are fitted on training graphs only. The saved tuning history and selected configuration go to `data/processed/graphsage_tuning/` (Git-ignored).

| Hidden channels | Learning rate | Best epoch (out of 5) | Validation average precision |
|---:|---:|---:|---:|
| 32 | 0.0010 | 5 | 0.2356 |
| 32 | 0.0005 | 4 | 0.2160 |
| **64** | **0.0010** | **5** | **0.2550** |
| 64 | 0.0005 | 5 | 0.2453 |

**Selected settings for Step 6:** 64 hidden channels, learning rate 0.001, 2 GraphSAGE layers, dropout 0.2, mean aggregation, and 5 epochs. The final settings were selected only by validation average precision (0.2550). The selection run used weighted binary cross-entropy to account for the rare positive labels; that training procedure was held constant across configurations.

**Fairness check:** the tuner built 657 training graphs with 828,423 labeled candidate pairs (15,433 positive) and 167 validation graphs with 186,418 labeled candidate pairs (3,195 positive). These exactly match the eligible pair counts used by the Phase 5 logistic-regression baseline. Test data was not used for tuning.

Simple words: In Step 5, I tried four small model settings, changing the embedding size and learning speed. I compared them using only the validation sessions and kept the one that ranked future conflicts best. The test session stayed untouched.

Observations:
- 64 hidden channels and a 0.001 learning rate gave the best validation average precision of the four tried settings.
- The result is a tuning choice, not a test result. Step 6 retrains using the selected settings, saves the model and only then generates test predictions.
- The grid is intentionally small to keep tuning practical; it does not claim to find the globally best GraphSAGE configuration.

## Phase 6, Step 6 — Save the Best Model, Configuration and Test Predictions

Run `python -m src.gnn.future_tuning --finalize` after Step 5's tuning command. It loads the validation-selected configuration, fits feature scaling on training graphs only, trains on training data, and keeps the epoch with the best validation average precision. The test split is scored only after model selection.

| Saved item | Location |
|---|---|
| Trained model weights, configuration, selected epoch, validation score and training-only scaler statistics | `models/future_graphsage.pt` |
| Readable model configuration and pair counts | `data/processed/graphsage_tuning/best_config.json` |
| One future-conflict probability per test pair, with snapshot time, aircraft IDs and target | `data/processed/graphsage_tuning/test_predictions.csv` |

The final model used 64 hidden channels, learning rate 0.001, 2 layers, dropout 0.2, mean aggregation, and the best validation epoch (5). Best validation AP in the latest final training run was 0.2577. The test output contains 105,856 probabilities for 1,577 positive pairs; all probabilities are finite and between 0 and 1, with no duplicate pair rows.

**Same-pair check:** the GraphSAGE test predictions have exactly the same 105,856 `(snapshot_time, icao24_a, icao24_b)` rows and labels as the Phase 5 six-feature logistic-regression test predictions: no missing or extra pairs. This also verifies Step 7's candidate-pair comparison requirement.

Simple words: In Step 6, I saved the trained GraphSAGE model, wrote down its settings, and made a probability for every test pair. I checked that it scored exactly the same pairs as the main logistic-regression baseline, so the comparison is fair.

Observations:
- Model selection used validation data only. Test labels were not used to select the settings or best epoch; they are included beside probabilities only for later evaluation.
- The model and generated predictions are Git-ignored. Rerun the tuning command followed by `python -m src.gnn.future_tuning --finalize` to regenerate them.
- The selected model achieved a final-run validation AP of 0.2577, while the tuning-grid run reported 0.2550 for the same settings. Each figure comes from a separate training run; neither number uses test data.

## Phase 6, Step 7 — Confirm Candidate-Pair Alignment

The finalization command now checks [`data/processed/graphsage_tuning/test_predictions.csv`](data/processed/graphsage_tuning/test_predictions.csv) against the Phase 5 six-feature baseline's [`logreg_test_predictions.csv`](data/processed/future_predictions/logreg_test_predictions.csv). It compares the full test candidate-pair identifiers (`snapshot_time`, the two aircraft IDs, treated as an unordered pair) and the `future_conflict` labels, and raises an error if either prediction file has duplicates or if any pair or label differs.

The check passed: both models score exactly **105,856 test candidate pairs**, with identical IDs and labels (1,577 positive pairs). There are no missing pairs, extra pairs or duplicate rows. Run `python -m src.gnn.future_tuning --finalize` to regenerate GraphSAGE predictions and repeat the check. It requires the Phase 5 baseline test-predictions file to exist first.

Simple words: In Step 7, I checked that GraphSAGE and logistic regression took the same test. Both scored the same aircraft pairs at the same times and used the same answers. That makes their comparison fair.

Observations:
- The check ignores pair order (A–B and B–A are treated as the same pair), but it does check the snapshot time and label.
- Pair alignment is now checked automatically every time the finalization command runs, not just by a one-time manual comparison.

## Phase 6 Deliverable — Reproducible GraphSAGE Future-Conflict Pipeline

**Reproduce the pipeline:**

1. Run `python -m src.gnn.future_tuning` to compare the four documented settings using training data for fitting and validation average precision for selection only. This saves the tuning table and selected settings under `data/processed/graphsage_tuning/`.
2. Ensure the Phase 5 baseline test predictions exist at `data/processed/future_predictions/logreg_test_predictions.csv`.
3. Run `python -m src.gnn.future_tuning --finalize` to fit the selected model, select its best epoch with validation data, save the model and configuration, produce test probabilities, and verify that the GraphSAGE predictions contain exactly the same candidate pairs and labels as the logistic-regression comparison.

**Pipeline files:** [`src/gnn/future_tuning.py`](src/gnn/future_tuning.py) loads the split data, trains and tunes GraphSAGE, and writes predictions. [`src/gnn/data.py`](src/gnn/data.py) builds sparse PyTorch Geometric snapshot graphs and aligns future labels to candidate edges. [`src/gnn/model.py`](src/gnn/model.py) creates contextualized aircraft embeddings and edge-classifier scores.

| Deliverable item | Saved location |
|---|---|
| Tuning results and selected configuration | `data/processed/graphsage_tuning/tuning_results.csv`, `best_config.json` |
| Trained model weights, model settings and training-only scaler values | `models/future_graphsage.pt` |
| Test future-conflict probabilities, labels, snapshot times and aircraft pair IDs | `data/processed/graphsage_tuning/test_predictions.csv` |
| Candidate-pair alignment check | Runs during finalization against `data/processed/future_predictions/logreg_test_predictions.csv` |

The current test prediction file contains **105,856 candidate pairs**, including **1,577 positive future-conflict labels**, and one finite probability between 0 and 1 for every pair. The pair IDs and labels match the logistic-regression test set exactly. Model and generated outputs are Git-ignored and can be regenerated with the commands above.

Simple words: The GraphSAGE pipeline can be run again from the saved project data. It first chooses settings using validation data, then trains and saves the selected model, and finally gives a future-conflict probability to every test candidate pair. It checks that logistic regression got the same test pairs.

Observations:
- The test set is used only after settings and the best training epoch have been selected with validation data.
- The final probability file contains aircraft IDs and snapshot times, so every score can be traced to its candidate pair.
- The same-pair check makes the GraphSAGE and logistic-regression comparison reproducible and fair.

## Phases 4–6 in Simple Words

### Phase 4 — Sparse Interaction Graph

Phase 4 builds a graph where each aircraft is a node and nearby aircraft are connected by edges. It uses a 15 NM search radius to keep the graph sparse, then measures how many candidate pairs and future conflicts the graph captures.

### Phase 5 — Logistic Regression Baseline

Phase 5 trains logistic regression to predict whether a candidate pair will enter a proximity conflict within 60 seconds. It gives each pair a probability and chooses the alarm threshold using validation data only, keeping the test set for final evaluation.

### Phase 6 — GraphSAGE Model

Phase 6 trains GraphSAGE to represent each aircraft using its current features and information from nearby aircraft. An edge classifier then predicts a future-conflict probability for each candidate pair, using the same pairs as logistic regression for a fair comparison.
## Phase 7 — Evaluate Prediction Quality and Ranking

### Step 1 — Evaluate both models on the same held-out test scenarios

**Simple words:** Both models are scored on exactly the same test pairs (105,856 pairs, 1,577 real future conflicts, the same pairs confirmed in Phase 6 Step 7). Each uses a threshold chosen on validation data only, so the test set is never used to tune anything.

**Command:** `python -m src.evaluation.compare_models` (code: `src/evaluation/compare_models.py`; output: `data/processed/graphsage_tuning/test_comparison.csv`). The GraphSAGE threshold is fitted on validation predictions from the saved model and written to `graphsage_threshold.json`.

| Model | Threshold | Flagged | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|---|---|
| Logistic regression (6 features) | 0.1557 | 2,860 | 0.383 | 0.695 | 0.494 | 0.439 |
| Logistic regression (4 features, reference) | 0.0417 | 0 | 0.000 | 0.000 | 0.000 | 0.026 |
| GraphSAGE | 0.9340 | 4,311 | 0.264 | 0.720 | 0.386 | 0.244 |

**Observations:**
- On this task logistic regression is the stronger model (F1 0.494 vs 0.386, AP 0.439 vs 0.244). GraphSAGE has slightly higher recall but flags more pairs, so precision is lower.
- This matches the professor's concern: the six-feature baseline sees lateral distance and vertical separation, which nearly define the label.
- The four-feature baseline is near random, so GraphSAGE has to be judged against both the strong and the weak baseline.
- Thresholds, ranking, lead time and traffic-condition analysis are covered in the next Phase 7 steps.

### Step 2 — Report precision, recall, F1 and average precision

**Simple words:** Precision asks "of the pairs we flagged, how many were real conflicts?", recall asks "of the real conflicts, how many did we catch?", and F1 combines the two. Average precision (AP) scores the whole ranking of probabilities and does not depend on a threshold. Accuracy is not reported because only about 1.5% of test pairs are positive, so a model that flags nothing would look about 98.5% accurate.

The values are the ones in the Step 1 table, computed on the same 105,856 test pairs (1,577 positive). The counts behind them:

| Model | True positives | False positives | Missed (FN) | True negatives |
|---|---|---|---|---|
| Logistic regression (6 features) | 1,096 | 1,764 | 481 | 102,515 |
| GraphSAGE | 1,136 | 3,175 | 441 | 101,104 |

**Observations:**
- GraphSAGE catches 40 more real conflicts (1,136 vs 1,096) but raises 1,411 more false alarms (3,175 vs 1,764), which is why its precision and F1 are lower.
- AP is also lower for GraphSAGE (0.244 vs 0.439), so the gap is in the ranking itself and not just in the threshold.

### Step 3 — Report the decision threshold and how it was selected

**Simple words:** A decision threshold converts a probability into an alert: a pair is flagged when its probability is at least the threshold. Each threshold was selected using validation data only, then held fixed while evaluating the test set.

The shared rule chooses the validation threshold with the lowest normalized cost, `(5 × false negatives + false positives) / (5 × number of validation positives)`. This assigns a missed conflict five times the cost of a false alarm. Logistic regression's six-feature threshold is **0.1557**; GraphSAGE's is **0.9340**. The four-feature logistic-regression reference threshold is **0.0417**. The thresholds differ because each model produces differently calibrated probability scores; the numeric values should not be compared as if they were measures of model quality.

**Observations:**
- GraphSAGE's threshold was calculated from validation predictions made by the saved model, not from test labels or test metrics.
- The chosen thresholds and their validation-only provenance are saved in `logreg_threshold.json` and `graphsage_threshold.json` (the four-feature threshold is in `logreg_no_distance_threshold.json`).

### Step 4 — Calculate Recall@5 and Recall@10 for ranked candidate pairs

**Simple words:** Each model ranks candidate pairs separately within every test snapshot, from highest to lowest predicted probability. Recall@K measures how many of all positive pair-snapshot cases appear in the top K of their snapshot; Precision@K is the fraction of selected top-K pair-snapshot cases that are positive. If a snapshot has fewer than K candidates, all its candidates are selected. Ties are resolved by aircraft IDs for repeatable results.

| Model | Recall@5 | Precision@5 | Recall@10 | Precision@10 |
|---|---:|---:|---:|---:|
| Logistic regression (6 features) | 0.285 | 0.550 | 0.478 | 0.464 |
| Logistic regression (4 features, reference) | 0.010 | 0.020 | 0.022 | 0.022 |
| GraphSAGE | 0.115 | 0.222 | 0.272 | 0.264 |

These are micro-aggregated across 166 test snapshots: hits in the per-snapshot top K divided by all 1,577 positive pair-snapshot cases for Recall@K, and hits divided by all selected pairs for Precision@K. Repeated appearances across snapshots count as separate cases here; encounter-level deduplication will be addressed separately.

The ranking metrics are also saved in `data/processed/graphsage_tuning/test_comparison.csv` by rerunning `python -m src.evaluation.compare_models`.

### Step 5 — Define per-snapshot ranking and repeated-alert handling

**Simple words:** At each snapshot, rank all eligible candidate pairs by predicted conflict probability, highest first. Break exact probability ties by the two aircraft IDs in ascending order. Select up to the first 5 or 10 pairs for the corresponding top-K metrics; snapshots are not pooled together because each is a separate airspace decision.

For encounter-level alert reporting, treat a pair as unordered (the same two aircraft are one encounter regardless of ID column order). Group consecutive alerts for that pair into one alert episode when the gap between alert snapshots is at most 30 seconds; a gap greater than 30 seconds starts a new episode. Count only the first alert in each episode, and credit an episode as a detection if at least one of its alert rows has a positive future-conflict label. Apply the same 30-second gap rule to positive rows to identify separate labeled conflict episodes, consistent with Phase 4. A single encounter must not be counted repeatedly just because it triggered alerts in multiple snapshots.

The Recall@5/10 and Precision@5/10 values in Step 4 are snapshot-level metrics and intentionally count repeated pair appearances as separate pair-snapshot cases. The 30-second deduplication rule is for encounter-level alert, false-positive and lead-time reporting in subsequent steps; those measures must not be inferred from the current top-K values.

### Step 6 — Report false positives per 10-minute window

**Simple words:** An alert is a candidate pair whose probability meets its model's validation-selected threshold. Alerts for the same unordered aircraft pair are grouped into one alert episode when consecutive alerts are no more than 30 seconds apart. An episode is a false positive if none of its rows has a positive future-conflict label.

The test session contains three non-overlapping 10-minute windows, anchored at its first test snapshot; the final window is partial. False-positive alert episodes by window:

| Model | Window 1 | Window 2 | Window 3 | Mean per window |
|---|---:|---:|---:|---:|
| Logistic regression (6 features) | 138 | 120 | 94 | 117.3 |
| Logistic regression (4 features, reference) | 0 | 0 | 0 | 0.0 |
| GraphSAGE | 152 | 175 | 125 | 150.7 |

The four-feature reference's zero false alerts are because it produced no thresholded alerts; it also detected no conflict episodes. These counts are saved in `data/processed/graphsage_tuning/test_false_positives_by_window.csv`.

### Step 7 — Calculate average lead time before observed conflict onset

**Simple words:** The label files say a conflict will occur within 60 seconds, but do not record its exact onset time. To estimate onset, inspect the test session's observed aircraft states and mark the first snapshot where the pair is at or below both separation limits (5 NM lateral and 1,000 ft vertical). Group repeated breach snapshots for the same unordered pair into one conflict episode; a gap greater than 30 seconds starts another episode. Because observations are discrete and irregular, this is the first *observed* breach time, not an exact continuous-time onset.

For each model, a thresholded alert row with a positive future-conflict label is matched to the next observed onset for that pair within the 60-second forecast horizon. Repeated qualifying predictions for one pair/onset count as one detected episode. Lead time is `observed onset snapshot time − earliest qualifying alert snapshot time`; the mean is reported only over detected episodes, not missed conflicts.

| Model | Observed conflict episodes | Detected episodes | Mean lead time |
|---|---:|---:|---:|
| Logistic regression (6 features) | 460 | 300 | 41.4 s |
| Logistic regression (4 features, reference) | 460 | 0 | Not available |
| GraphSAGE | 460 | 312 | 41.6 s |

The event counts and average lead times are saved in `data/processed/graphsage_tuning/test_alert_event_metrics.csv`. Both output files are regenerated by `python -m src.evaluation.compare_models`.

### Step 8 — Compare performance under different traffic conditions

**Simple words:** The test data supports a low/high traffic comparison. For each prediction snapshot, traffic is the number of unique aircraft in the cleaned state data. Split the 166 evaluated snapshots at their median of 161 aircraft: low traffic is at or below 161; high traffic is above 161. Keep each model's overall validation-selected threshold fixed in both groups; do not tune thresholds on the test subsets.

| Model | Traffic | Snapshots | Candidate pairs | Positive pairs | Precision | Recall | F1 | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression (6 features) | Low (≤161 aircraft) | 96 | 54,747 | 813 | 0.394 | 0.675 | 0.497 | 0.472 |
| Logistic regression (6 features) | High (>161 aircraft) | 70 | 51,109 | 764 | 0.373 | 0.716 | 0.491 | 0.413 |
| Logistic regression (4 features, reference) | Low | 96 | 54,747 | 813 | 0.000 | 0.000 | 0.000 | 0.025 |
| Logistic regression (4 features, reference) | High | 70 | 51,109 | 764 | 0.000 | 0.000 | 0.000 | 0.027 |
| GraphSAGE | Low | 96 | 54,747 | 813 | 0.272 | 0.717 | 0.395 | 0.256 |
| GraphSAGE | High | 70 | 51,109 | 764 | 0.255 | 0.724 | 0.377 | 0.235 |

The test labels are rare in both groups (about 1.5% positive). Accuracy is therefore not used as a standalone measure; the comparison reports precision, recall, F1 and average precision instead. These traffic-stratified metrics are saved in `data/processed/graphsage_tuning/test_traffic_condition_metrics.csv` and regenerated by `python -m src.evaluation.compare_models`.

### Step 9 — Report only measured results; do not rely on accuracy alone

**Simple words:** All values in this Phase 7 report are from completed runs of `python -m src.evaluation.compare_models` and the resulting saved CSV files; no placeholder or estimated model scores are presented as experiment results. Because the positive class is rare (1,577 of 105,856 test pairs, about 1.5%), accuracy is not used alone. The comparison reports precision, recall, F1 and average precision, with ranking, false-alert, lead-time and traffic-stratified measures where computed.

The reported outputs are `test_comparison.csv`, `test_false_positives_by_window.csv`, `test_alert_event_metrics.csv`, and `test_traffic_condition_metrics.csv` in `data/processed/graphsage_tuning/`. Rerun the comparison command to reproduce them from the saved model, predictions, validation thresholds and test-session data.

## Phase 8 — Create the Ranked Conflict Output

### Steps 1–2 — Rank candidate pairs and show probabilities and current separation

**Simple words:** The ranking function orders candidate aircraft pairs from highest to lowest predicted conflict probability within each snapshot. Its output shows each pair's rank, aircraft IDs, probability, current lateral separation in nautical miles, current vertical separation in feet, and the actual future-conflict label.

Run `python -m src.evaluation.ranked_conflicts` to generate the full ranked test output at `data/processed/graphsage_tuning/ranked_test_pairs.csv`. The function is `rank_candidate_pairs` in `src/evaluation/ranked_conflicts.py`; it checks that each predicted pair has matching current-separation features and sorts equal probabilities by aircraft IDs for deterministic ranks.

### Steps 3–4 — Time-to-conflict availability

The output does **not** claim a predicted time to conflict. The model predicts whether a conflict will occur within the next 60 seconds, not its exact onset time, and the dataset has no separate time-to-conflict model. The observed future-conflict label can be used to evaluate a prediction retrospectively, but it is not an advance estimate of time-to-conflict; therefore no time-to-conflict value is shown in the ranked output.

### Step 5 — Compare top-ranked pairs with observed future conflicts

For a readable example, the table below uses snapshot **1791427688** (2026-10-08 02:48:08 UTC), selected by a fixed rule: the evaluated test snapshot with the most positive future-conflict labels, with the earliest snapshot breaking ties. “Actual conflict within 60 s” is the held-out label, determined from later observations; it is ground truth, not a model prediction.

| Model | Rank | Aircraft pair | Predicted probability | Current lateral | Current vertical | Actual conflict within 60 s |
|---|---:|---|---:|---:|---:|---|
| Logistic regression | 1 | a2a6ad–a814bc | 0.819 | 5.35 NM | 375 ft | Yes |
| Logistic regression | 2 | a2036b–a2afe1 | 0.789 | 5.32 NM | 150 ft | Yes |
| Logistic regression | 3 | a01012–a1272d | 0.708 | 5.72 NM | 400 ft | Yes |
| Logistic regression | 4 | a2dddf–aadbe1 | 0.706 | 1.71 NM | 1,200 ft | No |
| Logistic regression | 5 | ad60d8–adbabd | 0.642 | 5.89 NM | 75 ft | Yes |
| GraphSAGE | 1 | a2dddf–aadbe1 | 0.989 | 1.71 NM | 1,200 ft | No |
| GraphSAGE | 2 | a7e580–a82824 | 0.986 | 0.74 NM | 1,225 ft | No |
| GraphSAGE | 3 | a2a6ad–a814bc | 0.986 | 5.35 NM | 375 ft | Yes |
| GraphSAGE | 4 | a24931–a658d8 | 0.984 | 1.62 NM | 1,550 ft | No |
| GraphSAGE | 5 | ad554c–ad8e69 | 0.984 | 3.37 NM | 1,300 ft | No |

This example shows that a high score is not always a future conflict; the actual label column makes that comparison visible. The same-snapshot top-10 example is saved at `data/processed/graphsage_tuning/ranked_test_example.csv`.

**Deliverable:** The full ranked output and sample table use actual saved test predictions and current separation features. The full file contains one ranked row per model and candidate pair-snapshot.

### Phase 7 Deliverable — Test-Set Model Comparison

**Simple words:** This table compares logistic regression and GraphSAGE on the same held-out test pairs. Logistic regression has higher precision, F1 and average precision, while GraphSAGE has slightly higher recall.

| Model | Precision | Recall | F1 | Average precision |
|---|---:|---:|---:|---:|
| Logistic regression (6 features) | 0.383 | 0.695 | 0.494 | 0.439 |
| GraphSAGE | 0.264 | 0.720 | 0.386 | 0.244 |

Both models were evaluated on the same 105,856 test pairs, including 1,577 positive pairs. Thresholds were selected on validation data only; the four-feature logistic-regression reference is available in the full Phase 7 results above.

## Phase 9 — Benchmark Computational Practicality and Scaling

### Steps 1–3 and 6–7 — Scenarios, candidate counts and plots

**Simple words:** The real held-out session contains only 152–173 aircraft per snapshot, so it cannot provide real snapshots at N=250, 500 or 1,000. The larger sizes below are controlled synthetic scenarios, generated uniformly within a 250-by-250-NM area with fixed seeds. They are runtime tests only—not real traffic and not predictive-quality experiments.

For each N, exhaustive pairs are `N(N−1)/2`. Sparse candidate edges are unique unordered aircraft pairs within the configured 15 NM radius:

| Aircraft N | Exhaustive pairs | Sparse candidate edges | Candidate reduction |
|---:|---:|---:|---:|
| 100 | 4,950 | 65 | 98.7% |
| 250 | 31,125 | 376 | 98.8% |
| 500 | 124,750 | 1,337 | 98.9% |
| 1,000 | 499,500 | 5,418 | 98.9% |

### Steps 4–5 — Repeated runtime measurements

Each fixed scenario was run seven times after one unrecorded warm-up. Values below are mean ± sample standard deviation in milliseconds per snapshot. Exhaustive construction includes node cleaning, enumeration of all unordered pairs, and pair-feature construction; sparse construction includes graph building, candidate-edge features, feature scaling and PyG graph conversion. Inference is timed separately, and end-to-end is construction plus model inference. Timings are local CPU measurements and will vary with hardware and load.

| N | Pipeline | Construction (ms) | Inference (ms) | End-to-end (ms) |
|---:|---|---:|---:|---:|
| 100 | Exhaustive + logistic regression | 19.3 ± 1.7 | 1.8 ± 0.4 | 21.1 ± 1.7 |
| 100 | Sparse graph + GraphSAGE | 17.7 ± 1.2 | 1.1 ± 0.5 | 18.8 ± 1.7 |
| 250 | Exhaustive + logistic regression | 33.4 ± 0.6 | 3.3 ± 0.9 | 36.7 ± 1.3 |
| 250 | Sparse graph + GraphSAGE | 19.0 ± 1.5 | 1.2 ± 0.1 | 20.3 ± 1.6 |
| 500 | Exhaustive + logistic regression | 112.1 ± 5.9 | 9.4 ± 0.9 | 121.6 ± 6.1 |
| 500 | Sparse graph + GraphSAGE | 22.7 ± 2.8 | 2.5 ± 0.4 | 25.1 ± 3.2 |
| 1,000 | Exhaustive + logistic regression | 525.0 ± 7.9 | 29.1 ± 1.2 | 554.2 ± 7.4 |
| 1,000 | Sparse graph + GraphSAGE | 28.2 ± 2.5 | 8.3 ± 0.6 | 36.4 ± 2.4 |

The plot `data/processed/graphsage_tuning/scaling_benchmark.png` shows aircraft count against exhaustive/sparse candidate counts and end-to-end runtime (error bars show run-to-run standard deviation).

**Measurement scope:** This is a practical pipeline timing comparison, not a pure model-architecture comparison: the exhaustive path constructs and scores every pair with the saved logistic-regression pipeline; the sparse path constructs 15 NM edges and scores them with the saved GraphSAGE model. The six-feature logistic model was trained on the sparse-eligible candidate distribution; its scores outside the 15 NM training range are timed only and must not be interpreted as valid predictions. Synthetic scenarios have no labels, so no synthetic predictive-quality results are claimed.

### Step 8 — Compare measured end-to-end performance

The exhaustive pair count follows the expected quadratic formula and grows from 4,950 to 499,500. In these fixed-seed synthetic scenarios, the sparse graph grows from 65 to 5,418 edges; its end-to-end measured time at N=1,000 is 36.4 ± 2.4 ms, compared with 554.2 ± 7.4 ms for exhaustive pair evaluation on this machine. These results are specific to the generated spatial density, 15 NM radius, implementations and hardware; graph construction and message passing are included in the sparse cost.

### Step 9 — Report prediction quality alongside speed

Efficiency must be considered with predictive quality from **real held-out test data**, not the synthetic benchmark. On the shared real test set, logistic regression had precision 0.383, recall 0.695, F1 0.494 and AP 0.439; GraphSAGE had precision 0.264, recall 0.720, F1 0.386 and AP 0.244. Thus this benchmark does not establish that the faster sparse pipeline is more accurate; the real-data quality trade-off remains as reported in Phase 7.

Run `python -m src.evaluation.benchmark_scaling` to reproduce the experiment. It writes seven-repeat measurements to `scaling_benchmark_runs.csv`, summary means and standard deviations to `scaling_benchmark_summary.csv`, and the plot to `scaling_benchmark.png`, all under `data/processed/graphsage_tuning/`.

## Phase 10 — Results and Conclusion

### Research question and motivation

This study asks: **Can graph-based modeling of surrounding air-traffic interactions improve early identification and ranking of future proximity conflicts compared with evaluating aircraft pairs independently?** Early warnings could help prioritize controller attention, while a sparse graph could avoid scoring every possible aircraft pair as traffic grows.

The original same-time classification task was not a fair test of graph context: current lateral and vertical separations were both model inputs and the direct rules defining the positive class. A classifier could therefore reconstruct the answer from those inputs without learning future risk or using surrounding-aircraft information. The project reframed the target as future conflict onset and retained the six-feature logistic regression as the main reference, while also reporting a four-feature variant without the two label-defining distances.

### Future-conflict target and data

The provisional target is whether a pair that is not already within the limits at prediction time enters **both 5 NM lateral and 1,000 ft vertical separation during the next 60 seconds**. A positive requires an observed later paired state with at least one new aircraft position report. A negative requires observation through the full horizon without a paired-observation gap exceeding 30 seconds; insufficient follow-up, excessive tracking gaps, ongoing conflicts and unknown current separation are excluded rather than called negative. These are rule-defined proximity labels, not confirmed collision events, and the horizon and thresholds still need professor confirmation.

The project cleaned five Southern California ADS-B sessions, retained repeated position reports across snapshots, and separated whole sessions chronologically: the September 25 backfill and October 7 morning sessions for training, the October 7 2:30 PM session for validation, and the October 7 7:39 PM session for test. Training-only scaling, validation-only configuration/threshold selection, prediction-time-only model inputs, and a shared eligible-pair set were used to reduce leakage. The test set contains **105,856 candidate pair-snapshot rows and 1,577 positives (1.49%)**. Some aircraft-pair identities recur across splits, so this is not a test of entirely unseen pairs.

### Models and candidate graph

The logistic-regression baseline uses six current pair features: lateral separation, vertical separation, closing speed, bearing difference, log time to closest approach, and a closest-approach availability flag. GraphSAGE uses the same candidate pairs and six pair features, plus aircraft node features and a sparse interaction graph. Nodes are aircraft; unique undirected candidate edges connect aircraft within 15 NM using a BallTree haversine search. GraphSAGE computes contextualized aircraft embeddings and an edge classifier scores each candidate pair.

The 15 NM candidate rule retained **20,205 of 20,224 positive forecast rows (99.91%)** across all splits. It retained every positive episode at least once and 99.69% at the episode's first warning snapshot. There were 19 missed positive rows overall; the test split had 100% candidate recall. However, the radius was selected after examining all sessions, including test, so the test candidate-recall result is not fully independent. Labels also only cover pairs initially within 50 NM.

### Prediction, ranking, alerts, and lead time

The main test comparison uses thresholds selected on validation: **0.1557** for logistic regression and **0.9340** for GraphSAGE, both using the project's 5:1 miss-to-false-alarm cost rule.

| Model | Precision | Recall | F1 | Average precision | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression (6 features) | 0.383 | 0.695 | 0.494 | 0.439 | 0.285 | 0.478 |
| GraphSAGE | 0.264 | 0.720 | 0.386 | 0.244 | 0.115 | 0.272 |

Recall@K ranks pairs separately within each of 166 test snapshots and counts repeated pair appearances as separate pair-snapshot cases. At the selected thresholds, logistic regression produced **352 false-positive alert episodes**, or **117.3 per 10-minute window** averaged over three windows; GraphSAGE produced **452**, or **150.7 per window**. Alerts for an unordered aircraft pair within 30 seconds are grouped into one alert episode. The final 10-minute window is partial.

Exact conflict onset is not stored in the target files. For an approximate lead-time evaluation, the first observed snapshot at which a pair breaches both separation limits is used as onset, and repeated breach snapshots are grouped with a 30-second gap rule. A thresholded positive alert is matched to the next observed onset for that pair within 60 seconds; multiple qualifying predictions for one pair/onset count once, using the earliest qualifying alert. Of 460 observed onset episodes in the candidate set, logistic regression detected 300 with a mean estimated lead of **41.4 seconds**, while GraphSAGE detected 312 with a mean of **41.6 seconds**. These are sampled-snapshot estimates, not continuous-time onset measurements. No exact time-to-conflict is predicted or reported: the models classify onset within 60 seconds, and the ranking output includes no separate time-to-conflict model.

The ranked output includes rank, aircraft IDs, predicted probability, current lateral/vertical separation, and the actual held-out future-conflict label. In the illustrative shared snapshot in Phase 8, four of logistic regression's top five were positive within 60 seconds, compared with one of GraphSAGE's top five. That is one example, not an aggregate ranking result; the Recall@K table above is the aggregate comparison.

### Computational practicality and scaling

Across 998 real-data snapshots, the 15 NM sparse graph averaged **219.5 aircraft, 1,354 candidate edges, 11.3 neighbors per aircraft, and about 5.2% of all possible pairs**. Candidate-generation recall is high, but not perfect across all sessions.

The held-out session contains only 152–173 aircraft, so larger sizes were benchmarked on fixed-seed synthetic scenarios, not real traffic. Seven repeated CPU runs per scenario gave:

| N | Exhaustive pairs | Sparse edges | Exhaustive end-to-end | Sparse end-to-end |
|---:|---:|---:|---:|---:|
| 100 | 4,950 | 65 | 21.1 ± 1.7 ms | 18.8 ± 1.7 ms |
| 250 | 31,125 | 376 | 36.7 ± 1.3 ms | 20.3 ± 1.6 ms |
| 500 | 124,750 | 1,337 | 121.6 ± 6.1 ms | 25.1 ± 3.2 ms |
| 1,000 | 499,500 | 5,418 | 554.2 ± 7.4 ms | 36.4 ± 2.4 ms |

The benchmark times pair/graph construction and model inference end to end; details, separate timings, run variability, and the count/runtime plot are in the Phase 9 tables and [`data/processed/graphsage_tuning/scaling_benchmark.png`](data/processed/graphsage_tuning/scaling_benchmark.png). These synthetic timings are runtime evidence only. They are implementation-, hardware-, spatial-density-, and 15 NM radius-dependent, and do not establish predictive quality at those sizes.

### Limitations

- The test metrics come from one roughly 30-minute session on October 7; the broader data consists of only five sessions, with a September 25 backfill and four samples from one day. It does not support strong conclusions across dates, seasons, regions, or operational conditions.
- The label encodes chosen proximity thresholds; it is not an independently verified safety outcome. The 60-second horizon, 5 NM / 1,000 ft thresholds, 15 NM candidate radius, and 5:1 error cost remain provisional.
- Irregular sampling, repeated position reports, and tracking gaps affect onset and label certainty. Excessive gaps create unknown labels, while discrete observations make observed onset times approximate.
- Some pair identities recur across train and test. Whole sessions are separated, but the evaluation does not establish generalization to entirely unseen pairs or aircraft.
- Candidate selection missed 19 positive rows across the full dataset, and pairs beyond the 50 NM labeling range were not evaluated. The radius was chosen using all sessions, limiting the independence of the candidate-recall estimate.
- The benchmark's larger scenarios are synthetic and lack labels. They support a runtime comparison only, not a claim that prediction quality holds at N=250–1,000.
- GraphSAGE's probabilities and validation threshold differ in scale from logistic regression's; threshold values are not directly comparable as quality scores.

### Conclusion

**Does surrounding-traffic context improve future-conflict detection or ranking?** Not overall in this experiment. GraphSAGE has slightly higher thresholded recall (0.720 vs. 0.695) and detects 12 more estimated onset episodes, but its precision, F1, average precision, Recall@5, and Recall@10 are all lower than the six-feature logistic-regression baseline. Its mean estimated lead time is nearly the same. Therefore, these results do not show that surrounding-traffic context improves overall prediction quality or ranking on this dataset; the modest recall gain comes with more false alerts.

**Does the sparse-graph pipeline provide practical computational benefits?** The controlled benchmarks show a substantial measured runtime and candidate-count advantage as N grows under the tested synthetic spatial distribution: at N=1,000, it evaluated 5,418 edges rather than 499,500 pairs and completed in 36.4 ms versus 554.2 ms end-to-end on this machine. This is promising evidence of computational practicality, not proof of production readiness or real-world performance at 1,000 aircraft. The conclusion is limited by the short, single-region dataset, rule-defined labels, the provisional candidate radius, and the synthetic nature of larger benchmark scenarios.

### Reproducibility

From the project root, run `python -m src.evaluation.compare_models`, `python -m src.evaluation.ranked_conflicts`, and `python -m src.evaluation.benchmark_scaling` to regenerate the Phase 7 metrics, Phase 8 ranked output, and Phase 9 runtime tables/plot. Model training and test predictions are reproduced with the Phase 5 and Phase 6 commands documented above. Generated CSVs, model files, and plots are saved under `data/processed/` and `models/`; the input sessions must be available to rebuild them.

## Phases 7–10 in Simple Words

### Phase 7 — Evaluate Prediction Quality and Ranking

Phase 7 compares logistic regression and GraphSAGE on the same held-out test pairs. It reports how well each model finds and ranks future conflicts, how many false alerts it produces, and how early it warns before an observed conflict.

### Phase 8 — Create the Ranked Conflict Output

Phase 8 sorts candidate aircraft pairs from most to least likely to enter a conflict. The output shows each pair, its probability, current separation, and whether a conflict actually followed; it does not claim an exact time-to-conflict.

### Phase 9 — Benchmark Computational Practicality and Scaling

Phase 9 measures how candidate counts and runtimes change as the number of aircraft grows. Larger traffic sizes use clearly labeled synthetic scenarios, so those results show runtime only and not prediction quality.

### Phase 10 — Write the Results and Conclusion

Phase 10 brings the methods, measured results, tables, plots, and limitations together into a final report. It concludes that GraphSAGE did not improve overall prediction quality here, while the sparse pipeline was faster in the tested synthetic scaling scenarios.

## Weeks 11–12 — TFT Ablations and Interpretation

- **Week 11:** Compared the full TFT with fixed equal variable weights and a 15-frame encoder; the no-static-covariates variant was deferred. On the held-out test set, the full TFT had average precision (AP) **0.947**. Equal weighting reduced AP to **0.933** (paired aircraft-pair bootstrap difference −0.0139; 95% CI −0.0224 to −0.0073), while the 15-frame model had similar AP (**0.948**; difference +0.0005; 95% CI −0.0052 to +0.0060).
- **Week 12:** Extracted attention and variable-selection scores for 2,000 class-stratified validation windows, aggregated them into charts, and compared the top and bottom prediction-probability quartiles. Vertical-separation selection weight averaged **0.279** in the high-risk group versus **0.186** in the low-risk group. All 500 high-risk windows were positive under the TFT's six-observation target, and 441 were already risky at input end. These are exploratory model-behavior results from a balanced sample, not causal findings or estimates of natural prevalence; distance features also define the label. Figures and tables are under `data/processed/week12_interpretability/`.

## Week 13, Step 1: Choosing the time windows

For the drift analysis, I kept the same train, validation, and test split used
in the earlier experiments. Each window below is one collection session.

| Session | Used for | First snapshot (UTC) | Last snapshot (UTC) | Snapshots |
|---|---|---|---|---:|
| September 25 backfill | Training reference | 2026-09-25 21:38:50 | 2026-09-25 22:36:50 | 349 |
| October 7 morning | Training reference | 2026-10-07 13:39:49 | 2026-10-07 14:09:57 | 167 |
| October 7 late morning | Training reference | 2026-10-07 17:18:24 | 2026-10-07 17:48:22 | 145 |
| October 7 afternoon | Performance baseline (validation) | 2026-10-07 21:30:49 | 2026-10-07 22:00:47 | 168 |
| October 7 evening | Later comparison (test) | 2026-10-08 02:39:07 | 2026-10-08 03:09:18 | 169 |

The three training sessions will be combined as the reference for comparing
features. They are separate sessions, so the gaps between them are not treated
as collected data. The table shows the first and last snapshot in each
session; it does not mean there is a snapshot at every instant between them.

The afternoon validation session is the first held-out session with known
labels, so it will be the baseline for performance. The evening test session
will be the later comparison. Both were held out from training, but validation
was used for model selection and test results have already been examined.
Neither should be described as a new, untouched evaluation set.

The future-conflict label manifest lists 3,197 positive and 1,158,185 negative
pair rows for the validation session, and 1,577 positive and 660,419 negative
rows for the test session. These counts exclude unknown and excluded labels,
but come before model-specific candidate and history filtering. The final
evaluation may therefore use fewer rows. TFT also uses a different training
target and a 30-frame input history, so the shared evaluation must account
for target alignment and available history.

The full window list is in
[`week13_drift_windows.csv`](experiments/eda/week13_drift_windows.csv).
It was created from the saved frame split, the future-label manifest, and the
session timestamps using [`week13_windows.py`](src/evaluation/week13_windows.py).
The script checks the split assignments, time order, session overlap, label
files, and known held-out label counts. To regenerate the list without
overwriting the existing file:

```powershell
python -m src.evaluation.week13_windows --output experiments\eda\week13_drift_windows_new.csv
```

Step 1 only defined the windows. There is only one later held-out session,
which limits what we can conclude from a comparison.

### Week 13, Step 2: Comparing feature distributions

I compared each held-out session with the three training sessions combined.
The comparison covers the six GraphSAGE aircraft features, the six features
of its 15 NM candidate pairs, and the same six pair features for observations
within 50 NM. The 50 NM observations are relevant to TFT, but they are not
the exact set of 30-frame TFT input windows.

For continuous features, I used two measures:

- **KS distance** compares the shapes of the distributions. Zero means the
  sampled distributions match; the maximum possible value is one.
- **Wasserstein distance** describes how far the distributions have shifted,
  in the feature's own units.

For `has_cpa`, which is a yes/no feature, I compared the percentage of rows
with a value of one instead. Aircraft track is represented by its sine and
cosine, as in GraphSAGE, rather than comparing raw compass angles. The
`log_time_to_cpa` values include the model's capped value for unavailable
closest approaches, so it is useful to read that result alongside `has_cpa`.

The files are large, so I used a reproducible random sample of up to 100,000
rows for each population and period, with seed 42. Every eligible row had
the same chance of selection. The reference combines training rows, so longer
or busier sessions contribute more. Aircraft and pairs can appear in many
snapshots; these rows are not independent encounters.

| Population | Training rows | Validation rows | Test rows |
|---|---:|---:|---:|
| GraphSAGE aircraft observations | 151,895 | 39,740 | 27,332 |
| GraphSAGE 15 NM candidate pairs | 994,404 | 227,642 | 128,735 |
| 50 NM pair observations | 6,568,524 | 1,352,992 | 763,009 |

All validation and test aircraft observations were used; the other
populations were sampled down to 100,000 rows per period. The GraphSAGE
comparison includes usable nodes and candidate edges before filtering for
known future labels. The 50 NM comparison uses prepared pair observations
before sequence-window construction and without SMOTE. These choices let us
look at current input features, but the populations are not identical to the
examples used for final model scoring.

The largest continuous-feature KS distance in each group was:

| Population | Validation: feature and KS | Test: feature and KS |
|---|---|---|
| GraphSAGE aircraft | Longitude: 0.061 | Speed: 0.121 |
| GraphSAGE 15 NM pairs | Bearing difference: 0.020 | Bearing difference: 0.044 |
| 50 NM pairs | Vertical separation: 0.055 | Vertical separation: 0.085 |

For example, sampled mean aircraft speed was 110.18 m/s in the training
reference and 128.02 m/s in the test session. Its Wasserstein distance was
18.18 m/s. For `has_cpa`, the test-session proportion was about 3.06
percentage points higher than the training reference for 15 NM pairs and
3.02 points higher for 50 NM pairs. The corresponding validation differences
were 0.42 and 0.76 points.

![Feature-distribution comparison](experiments/figures/week13_feature_drift.png)

The chart shows KS distances for continuous features; the binary `has_cpa`
comparison is in the results table. The chart's horizontal axis is zoomed in
to make the observed differences easier to see; the full possible KS range
is 0 to 1.

The [full results](experiments/eda/week13_feature_drift/feature_drift.csv)
include both measures, sample sizes, means, medians, and the binary rate
changes. They are estimates from one fixed sample, not significance tests.
With repeated observations and only two held-out sessions, these differences
do not establish a cause or tell us whether prediction performance degraded.
That comparison comes in the next steps.

To repeat the analysis without overwriting the existing output:

```powershell
python -m src.evaluation.week13_feature_drift --output-dir experiments\eda\week13_feature_drift_repeat --figure experiments\figures\week13_feature_drift_repeat.png
```

The script is [`week13_feature_drift.py`](src/evaluation/week13_feature_drift.py).
It needs the original session and future-label files, which are kept outside
Git.

### Week 13, Step 3: Evaluating the trained models

I evaluated the existing GraphSAGE and TFT models on the two held-out
sessions from Step 1. The three training sessions remain the feature
reference; I did not treat them as new held-out evaluation windows.

I reused the predictions saved for the earlier Week 10 comparison: the
five-epoch, 64-hidden-dimension GraphSAGE checkpoint and the Week 9 TFT
checkpoint from epoch 9. Neither model was retrained, and the full sessions
were not scored again. To check the saved scores, I ran the checkpoints on
selected examples: three GraphSAGE snapshots from each session and 60 TFT
windows from each session. The scores matched the saved values within
0.00001. This was a spot check, not a repeat of every prediction.

For a fair comparison, I kept only aircraft-pair snapshots scored by both
models and used the same `future_conflict` label for both. The shared
evaluation harness then calculated the metrics below. The GraphSAGE threshold
was **0.9339785** and the TFT threshold was **0.7762741**. Both were already
chosen on validation using the project's 5:1 missed-conflict-to-false-alarm
cost rule, and the same thresholds were applied to the test session.

| Window | Model | Shared pairs | Positive pairs | Precision | Recall | F1 | Average precision | AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | GraphSAGE | 85,023 | 1,324 | 0.252 | 0.710 | 0.372 | 0.227 | 0.969 |
| Validation | TFT | 85,023 | 1,324 | 0.519 | 0.871 | 0.650 | 0.769 | 0.995 |
| Test | GraphSAGE | 52,549 | 791 | 0.241 | 0.707 | 0.359 | 0.218 | 0.970 |
| Test | TFT | 52,549 | 791 | 0.525 | 0.850 | 0.649 | 0.789 | 0.995 |

These are pair-snapshot rows, not independent conflict events. The shared
set covers about 45.6% of GraphSAGE's labeled validation pairs and 49.6% of
its labeled test pairs; other pairs did not have a matching TFT window. The
two models were originally trained with different target definitions. On the
shared rows, their target labels disagree for 275 validation rows and 137
test rows. The table consistently uses the GraphSAGE future-conflict label,
so the TFT results here are not the same as its results on its original target.

Validation was used to choose the checkpoints and thresholds, so its
threshold-based results are optimistic as an independent performance
estimate. The test session was also examined in earlier work. These are not
results from fresh, untouched sessions, and there is only one later held-out
window. Step 4 will look at the change relative to the validation baseline;
this table alone does not establish that feature drift caused any change.

The [complete metrics](experiments/eda/week13_model_evaluation.csv) include
confusion counts and false-positive and false-negative rates. The
[evaluation metadata](experiments/eda/week13_model_evaluation_metadata.json)
records the input hashes, thresholds, overlap, and target agreement. To
recalculate the table from the saved predictions without overwriting it:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.week13_model_evaluation --output experiments\eda\week13_model_evaluation_repeat.csv --metadata experiments\eda\week13_model_evaluation_metadata_repeat.json
```

The script is [`week13_model_evaluation.py`](src/evaluation/week13_model_evaluation.py).
The saved checkpoints and prediction files are Git-ignored and must be kept
separately to reproduce this evaluation.

### Week 13, Step 4: Comparing performance over time

I compared the validation baseline with the later test session using the
shared-pair results from Step 3. The models and their decision thresholds
stayed the same. In the table, the change is **test minus validation**,
expressed in percentage points. For precision, recall, F1, average precision,
and AUROC, higher is better. For the two error rates, lower is better.

| Metric | GraphSAGE validation | GraphSAGE test | Change (points) | TFT validation | TFT test | Change (points) |
|---|---:|---:|---:|---:|---:|---:|
| Precision | 0.2523 | 0.2406 | -1.16 | 0.5187 | 0.5250 | +0.63 |
| Recall | 0.7100 | 0.7067 | -0.33 | 0.8708 | 0.8496 | -2.13 |
| F1 | 0.3723 | 0.3590 | -1.33 | 0.6501 | 0.6490 | -0.12 |
| Average precision | 0.2268 | 0.2175 | -0.93 | 0.7691 | 0.7890 | +1.99 |
| AUROC | 0.9686 | 0.9701 | +0.15 | 0.9946 | 0.9946 | -0.0003 |
| False negative rate | 0.2900 | 0.2933 | +0.33 | 0.1292 | 0.1504 | +2.13 |
| False positive rate | 0.0333 | 0.0341 | +0.08 | 0.0128 | 0.0117 | -0.10 |

Changes were calculated before rounding the displayed values. For example,
GraphSAGE average precision fell by **0.93 percentage points**, or about
**4.09% relative to its baseline**. TFT recall fell by **2.13 percentage
points**, or about **2.44% relative to its baseline**, but its average
precision increased by **1.99 points**. So the later results do not show a
uniform decline across every metric.

The project's normalised 5:1 error cost also increased: from **0.7109 to
0.7393** for GraphSAGE and from **0.2908 to 0.3042** for TFT. Lower cost is
better. This is a cost ratio, not a percentage-point measure.

![Performance change across held-out windows](experiments/figures/week13_performance_change.png)

In the figure, bars to the right mean a worse result and bars to the left
mean an improvement. The figure reverses the sign for metrics where higher
is better, so its direction differs from the raw change in the table.
Normalised cost is not included in the figure.

These are descriptive comparisons, not proof that drift caused the changes.
The validation set was used for model and threshold selection, and the test
set had already been examined. The sessions also contain different traffic:
the positive rate in the shared rows was **1.56%** in validation and **1.51%**
in test. Average precision and precision can be affected by prevalence.
The rows contain repeated observations of aircraft pairs, and with only one
later held-out session we cannot tell whether the changes would repeat on
other days. No confidence intervals were calculated here.

The [full comparison](experiments/eda/week13_performance_change.csv) includes
unrounded values, raw changes, and relative changes. Its `degradation` column
is positive for a worse result and negative for an improvement; a relative
change is left blank if the baseline is zero. To regenerate without
overwriting the existing files:

```powershell
python -m src.evaluation.week13_performance_change --output experiments\eda\week13_performance_change_repeat.csv --figure experiments\figures\week13_performance_change_repeat.png
```

The comparison script is
[`week13_performance_change.py`](src/evaluation/week13_performance_change.py).

### Week 13, Step 5: Aircraft positions and predicted risk

For an illustrative example, I used the central ten minutes of the test
session: **October 8, 2026, 02:49:12.5 to 02:59:12.5 UTC**. The figure shows
the first snapshot in that interval, the one closest to its midpoint, and the
last snapshot. I chose the times by their position in the session, not by
looking for the highest risk scores. Three snapshots cannot show everything
that happened during the ten minutes, and this one interval is not proof
that the same pattern occurs in other sessions.

![Aircraft positions and GraphSAGE scores](experiments/figures/week13_position_risk.png)

Each grey dot is a usable aircraft position. A coloured line connects a pair
whose saved GraphSAGE score is at or above the validation-selected threshold
of **0.9339785**; white circles mark aircraft in those displayed pairs. The
colour bar shows the score and starts at that threshold, not at zero. The top
row shows the full observed area; the bottom row zooms in around the median
aircraft position across the three snapshots, so some aircraft and lines are
outside the zoom.

| Snapshot (UTC) | Aircraft | Scored pairs | Pairs shown |
|---|---:|---:|---:|
| 02:49:19 | 167 | 785 | 31 |
| 02:54:11 | 169 | 790 | 33 |
| 02:59:11 | 152 | 573 | 28 |

These are saved GraphSAGE scores, not TFT scores or confirmed conflicts. The
plot includes only candidate pairs with known future-conflict labels from the
earlier evaluation; pairs below the threshold and pairs without eligible saved
scores are not shown. In particular, having no line does **not** mean an
aircraft is safe. The scores should not be treated as calibrated real-world
collision probabilities. The plot is a retrospective illustration, not a
live warning system: it does not show altitude, aircraft trajectories, or
what actually happened after each prediction.

The [figure](experiments/figures/week13_position_risk.png) is in the figures
folder, and the [example metadata](experiments/eda/week13_position_risk.json)
records the times, counts, threshold, and input hashes. To regenerate without
overwriting the existing files:

```powershell
python -m src.evaluation.week13_position_risk --figure experiments\figures\week13_position_risk_repeat.png --metadata experiments\eda\week13_position_risk_repeat.json
```

The script is [`week13_position_risk.py`](src/evaluation/week13_position_risk.py).
It needs the saved test predictions and original test session, which are
Git-ignored.

## Week 14: Manuscript draft

The [manuscript draft](paper/final_draft.md) brings together the methods and
results through Week 13. It includes the comparison, ablations,
interpretability and time-window analysis, along with their limitations.
The earlier [midterm draft](paper/midterm_draft.md) remains unchanged.
Final review and submission are Week 15 tasks.
