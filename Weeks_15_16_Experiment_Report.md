# Weeks 15–16: GraphSAGE and TFT Experiment Report

## 1. Overview

For Weeks 15 and 16, I focused on whether the way I construct the graph—and the information included from nearby aircraft—actually helps GraphSAGE predict future proximity events. I also evaluated TFT on an onset-only task and compared the models' runtime.

I completed the five requested pieces of work: the multi-seed ablation, the neighborhood-radius study, the message-passing explanation, the TFT onset-only evaluation, and a controlled runtime comparison. I also tested a history-aware GraphSAGE model and ran a separate synthetic scaling experiment.

The main takeaway is that the results for neighboring-aircraft context are mixed. GraphSAGE came closer to TFT after I added past pair history, but TFT still had higher average precision on the shared test cases. The runtime experiments are a useful starting point, although they do not yet show whether the sparse graph itself provides an advantage at large scale.

| Request from the email | Work completed | Important qualification |
|---|---|---|
| Repeat GraphSAGE ablation across seeds | Full-neighbor, no-message-passing, and pair-only models trained with five seeds each | The pair-only implementation also changes dropout sampling, so differences cannot be attributed entirely to neighbors |
| Vary the neighborhood distance | Tested 10, 15, and 20 NM message radii with five seeds each | Prediction candidates remained fixed at 15 NM; timings depend on implementation and machine load |
| Explain message passing | Documented node inputs, graph connections, and the role of pair features | The later edge-feature experiment is a different model from the original GraphSAGE |
| Evaluate TFT on onset only | Evaluated the saved TFT checkpoint on 60-second observed-onset labels using past-only input windows | TFT was not retrained on the onset target; observation gaps limit certainty about the exact onset |
| Compare model runtime | Repeated same-case CPU comparisons and tested synthetic traffic up to 1,000 aircraft | Candidate selection and file loading were excluded; sparse-graph scalability is not isolated |
| Bring GraphSAGE closer to TFT | Added past pair history and repeated the history models across five seeds | The improvement is exploratory, and the history-only comparison does not isolate history as the sole change |

## 2. How to read the metrics

The models predict proximity events under the project's separation rule; they do not predict confirmed collisions.

| Metric | Meaning |
|---|---|
| Average precision (AP) | Summarizes how well the model ranks positive cases above negative cases across decision thresholds. Higher is better. |
| Precision | Of the pair-snapshot cases flagged as positive, the proportion that were positive. |
| Recall | Of the positive pair-snapshot cases, the proportion the model flagged. |
| F1 | The harmonic mean of precision and recall. |
| Recall@5 / Recall@10 | At each snapshot, rank the eligible pairs by score and select the top 5 or 10; report the number of positive pair-snapshot cases selected divided by all positive pair-snapshot cases. |

Unless noted otherwise, the value after ± is the **sample standard deviation across five random seeds**. The same aircraft pair can appear at several snapshots, so Recall@K counts pair-snapshot cases rather than separate encounters. Precision, recall, and F1 depend on the chosen threshold; AP summarizes performance across thresholds.

## 3. Multi-seed GraphSAGE ablation

### 3.1 Experimental design

I trained three variants using seeds 42–46:

1. **Full-neighbor:** The graph contains the target pair and surrounding connected aircraft, and GraphSAGE performs message passing.
2. **No-message-passing:** The graph model is evaluated without neighbor message passing.
3. **Pair-only:** The target pair is isolated from other aircraft in the graph.

All three used the same training, validation, and test splits and the same general training settings. For each run, I selected the checkpoint with the best validation AP. The results below use a fixed classification threshold of **0.5**.

The test set contained **105,856 labeled pair-snapshot cases**, including **1,577 positives**. The validation set contained **186,418 cases**, including **3,195 positives**.

### 3.2 Test results

| Variant | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| Full-neighbor | 0.6332 ± 0.0124 | 0.1779 ± 0.0120 | 0.9886 ± 0.0013 | 0.3014 ± 0.0173 | 0.3573 ± 0.0054 | 0.5807 ± 0.0088 |
| No-message-passing | 0.6315 ± 0.0078 | 0.1595 ± 0.0058 | 0.9938 ± 0.0026 | 0.2748 ± 0.0085 | 0.3637 ± 0.0088 | 0.5872 ± 0.0087 |
| Pair-only | 0.6063 ± 0.0215 | 0.2021 ± 0.0144 | 0.9926 ± 0.0013 | 0.3356 ± 0.0201 | 0.3552 ± 0.0053 | 0.5967 ± 0.0070 |

### 3.3 Interpretation

Pair-only had a higher F1 than full-neighbor in all five matched seeds, but its AP was higher in only one seed. On average, full-neighbor ranked cases better by AP, while pair-only had better precision and F1 at the fixed threshold. In other words, the result depends on which metric we look at; pair-only did not consistently win across the board.

There is also a limitation in the implementation: isolating pairs changes dropout sampling as well as neighbor context. I therefore cannot attribute the differences solely to the surrounding aircraft. The test session had also been examined before, so this is not an independent replication. The [per-run metrics](experiments/eda/graphsage_multiseed_ablation/runs.csv) and [summary](experiments/eda/graphsage_multiseed_ablation/summary.csv) contain the full results.

## 4. Neighborhood-distance experiment

### 4.1 Experimental design

I tested message-passing radii of **10, 15, and 20 NM**, with five seeds for each radius. The target pairs stayed fixed at **15 NM** so that the models were predicting on the same set of candidates. This let me vary the surrounding message context without changing the prediction task.

The test set contained **166 snapshots**, **105,856 labeled target pairs**, and **1,577 positives**. Each message edge below is counted once as an undirected connection. Density is the number of observed message edges divided by the number of possible undirected aircraft pairs in a snapshot.

### 4.2 Graph size and density

| Message radius | Average edges per test snapshot | Total edges across test snapshots | Average degree | Average density |
|---|---:|---:|---:|---:|
| 10 NM | 362.3 | 60,134 | 4.47 | 0.0277 |
| 15 NM | 763.3 | 126,709 | 9.41 | 0.0584 |
| 20 NM | 1,226.1 | 203,531 | 15.11 | 0.0938 |

The total edge counts are summed across snapshots; they are not counts of unique aircraft pairs over the whole session.

### 4.3 Test predictive performance

Values are mean ± sample standard deviation over five seeds, using the fixed 0.5 threshold for precision, recall, and F1.

| Message radius | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| 10 NM | 0.6039 ± 0.0192 | 0.1851 ± 0.0098 | 0.9924 ± 0.0014 | 0.3120 ± 0.0139 | 0.3488 ± 0.0142 | 0.5740 ± 0.0126 |
| 15 NM | 0.6332 ± 0.0124 | 0.1779 ± 0.0120 | 0.9886 ± 0.0013 | 0.3014 ± 0.0173 | 0.3573 ± 0.0054 | 0.5807 ± 0.0088 |
| 20 NM | 0.6012 ± 0.0318 | 0.1758 ± 0.0242 | 0.9930 ± 0.0027 | 0.2980 ± 0.0351 | 0.3439 ± 0.0131 | 0.5688 ± 0.0161 |

### 4.4 Runtime measurements

| Message radius | Graph build, ms per test snapshot | Test inference, seconds per pass | Training and per-epoch evaluation, seconds |
|---|---:|---:|---:|
| 10 NM | 57.6 ± 23.4 | 0.353 ± 0.165 | 483 ± 161 |
| 15 NM | 41.5 ± 20.5 | 0.487 ± 0.306 | 616 ± 338 |
| 20 NM | 84.6 ± 23.2 | 0.870 ± 0.278 | 1,118 ± 246 |

Inference time covers one warmed-up pass over all 166 test graphs; it does not include graph construction or preprocessing. Graph-build time includes node cleaning, construction of target and message edges, feature creation, and label alignment, but not file loading. The measurements varied considerably on this machine.

### 4.5 Interpretation

The 15 NM radius had the highest mean AP and Recall@5/10, while 10 NM had the highest mean F1. Increasing the radius to 20 NM added many edges without improving mean AP or F1. In this experiment, more neighbors did not automatically mean better results, although I cannot say from these numbers alone that the extra neighbors caused noise.

The build-time comparison also needs some care: the 10 and 20 NM implementations build target and message edges separately, while the 15 NM version can reuse edges. Since I kept the target candidates at 15 NM, this experiment also does not tell us whether changing the candidate radius would capture more or fewer events.

Results: [per-run metrics](experiments/eda/graphsage_radius_study/runs.csv) and [summary](experiments/eda/graphsage_radius_study/summary.csv).

## 5. What GraphSAGE propagates

### 5.1 Graph construction

I construct one graph for each snapshot. Each usable aircraft is a node, and two aircraft are connected when their horizontal separation is within the selected message radius. Connections are supplied in both directions. The original baseline uses a **15 NM** horizontal radius. A connection identifies a nearby pair; it does not mean the pair is already in conflict.

### 5.2 Node information used in the original message passing

| Node feature | Description |
|---|---|
| Latitude and longitude | Aircraft position |
| Altitude | Barometric altitude, or geometric altitude if barometric altitude is unavailable |
| Ground speed | Aircraft speed |
| Track sine and track cosine | Representation of direction that handles the 0/360-degree wraparound |

The original model has two GraphSAGE layers. At each layer, an aircraft's representation is combined with the average representation of its neighbors. The second layer uses the updated representations, so information can travel up to two edges through the graph.

### 5.3 Relative features in the original model

The original GraphSAGE aggregation uses **node representations and graph connections**, not edge-feature vectors. After message passing, the pair classifier receives the two aircraft embeddings together with:

- Horizontal and vertical separation.
- Closing speed.
- Difference between aircraft tracks.
- Log-transformed time to horizontal closest point of approach (CPA), with a cap.
- A flag indicating whether a future CPA exists under the calculation.

The radius controls which aircraft are connected. However, the original model sends the numerical relative features above to the **pair classifier**; it does not directly aggregate them as edge messages.

### 5.4 Later edge-message variant

I later tested a different model that kept pair history and added learned contributions from the six current relationship features to mean aggregation at both GraphSAGE layers. These features were calculated for each directed message edge. Section 8 reports how that variant performed.

## 6. TFT onset-only evaluation

### 6.1 Evaluation definition

I used the existing Week 9 TFT checkpoint without retraining it. Each input contains 30 pair observations at or before the prediction time, with no more than 30 seconds between consecutive observations.

At the end of each input window, the pair must be **outside** the joint proximity region: the aircraft are not simultaneously at or below **5 NM horizontally and 1,000 ft vertically**. A positive means an entry is observed after the input window ends and within the next **60 seconds**. Currently inside cases and cases with unknown labels were excluded; a negative requires sufficient follow-up without an excessive observation gap.

I selected windows from input history without requiring six future observations. Future follow-up is still needed to assign a label. A positive represents an **observed** entry, and some positive cases can have earlier tracking gaps. An entry could therefore have occurred during a gap or briefly between observations.

### 6.2 Evaluation population

| Split | Input-history windows | Already inside | Incomplete follow-up | Included | Positives |
|---|---:|---:|---:|---:|---:|
| Validation | 500,605 | 3,899 | 65,404 | 431,302 | 1,448 |
| Test | 291,391 | 2,052 | 39,068 | 250,271 | 850 |

These are TFT candidates within 50 NM. The later matched cross-model comparison uses a smaller common 15 NM subset.

### 6.3 TFT performance

The threshold was selected on onset-only validation cases using the project's 5:1 missed-positive-to-false-positive cost rule and then applied unchanged to test.

| Split | Threshold | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.7763 | 0.7840 | 0.5405 | 0.8750 | 0.6682 | 0.4033 | 0.6581 |
| Test | 0.7763 | 0.8011 | 0.5436 | 0.8588 | 0.6658 | 0.5918 | 0.8294 |

On the test split, this threshold produced **730 true positives**, **120 false negatives**, **613 false positives**, and **248,808 true negatives**.

One important distinction is that TFT was originally trained to predict proximity in the next six observations, not the 60-second onset target used for this evaluation. I also used a test session that had been examined before. The full [metrics](experiments/eda/tft_onset_history/metrics.csv) and [metadata](experiments/eda/tft_onset_history/metadata.json) include the exclusions and other details.

## 7. Same-case comparison: better-trained GraphSAGE and TFT

For a closer comparison, I evaluated the saved GraphSAGE ablation checkpoints and TFT on cases present in both the 15 NM GraphSAGE candidates and the history-eligible TFT onset set. That left **52,940 test cases**, including **850 positives**, across **134 snapshots**. The common validation subset contained **85,523 cases**, including **1,448 positives**.

Each model and seed used its own threshold selected on the common validation cases with the 5:1 cost rule. Consequently, these threshold-dependent numbers should not be directly compared with the fixed-0.5 values in Sections 3 and 4.

| Test model | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| Full-neighbor GraphSAGE | 0.6291 ± 0.0170 | 0.4449 ± 0.0272 | 0.7981 ± 0.0297 | 0.5705 ± 0.0184 | 0.4614 ± 0.0115 | 0.7320 ± 0.0137 |
| No-message-passing | 0.6387 ± 0.0199 | 0.4366 ± 0.0248 | 0.8504 ± 0.0367 | 0.5761 ± 0.0179 | 0.4664 ± 0.0132 | 0.7536 ± 0.0172 |
| Pair-only GraphSAGE | 0.6270 ± 0.0269 | 0.4717 ± 0.0289 | 0.8238 ± 0.0245 | 0.5991 ± 0.0205 | 0.4889 ± 0.0165 | 0.7666 ± 0.0165 |
| TFT, one existing checkpoint | 0.8011 | 0.5436 | 0.8588 | 0.6658 | 0.5918 | 0.8294 |

GraphSAGE values are means and sample standard deviations across five seeds; TFT is a single checkpoint. On these common cases, better-trained full-neighbor GraphSAGE had mean AP **0.6291**, compared with **0.8011** for TFT. The earlier five-epoch GraphSAGE checkpoint had AP **0.2332** on these same cases.

The evaluation cases and onset labels match, but the training setup does not: TFT was trained on a different target and uses pair history. The [comparison summary](experiments/eda/graphsage_tft_shared_onset/summary.csv) contains the full results.

## 8. Additional work: bringing GraphSAGE closer

### 8.1 History-aware model

To give GraphSAGE some of the past information available to TFT, I kept the current 15 NM spatial graph and added a GRU to encode **30 past/current observations** of the target pair's six relationship features. The pair classifier receives that history along with current pair features and aircraft embeddings. I did not add temporal edges between successive graphs.

Both history-aware variants were trained over five seeds on **420,729 history-eligible training cases**, including **7,627 positives**. Checkpoints were selected by validation AP; each threshold was selected on validation and applied to the common test cases.

### 8.2 Five-seed comparison

| Model on common test cases | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| GraphSAGE + pair history | 0.7316 ± 0.0134 | 0.5033 ± 0.0340 | 0.8732 ± 0.0220 | 0.6376 ± 0.0217 | 0.5421 ± 0.0118 | 0.8101 ± 0.0113 |
| GraphSAGE + history + edge messages | 0.7131 ± 0.0040 | 0.5276 ± 0.0326 | 0.8445 ± 0.0332 | 0.6484 ± 0.0197 | 0.5296 ± 0.0101 | 0.8059 ± 0.0140 |
| TFT, one checkpoint | 0.8011 | 0.5436 | 0.8588 | 0.6658 | 0.5918 | 0.8294 |

The history-aware model's mean AP of **0.7316** came closer to TFT's **0.8011** than the earlier full-neighbor mean of **0.6291**. On the shared test cases, the AP gap decreased from about **0.1720** to **0.0695**. TFT still had the higher AP.

I would not attribute all of that improvement to history alone. The history model was trained only on history-eligible cases, whereas the earlier snapshot model used a broader training set, and the classifier architecture also changed. The test set had already been examined and was used during this exploration.

The edge-message variant had lower mean AP than history-only, although its mean precision and F1 were higher and its recall was lower. History-only AP was higher in four of the five matched seeds, so the extra edge messages did not show a consistent AP benefit.

## 9. Controlled runtime comparison

### 9.1 Real-session comparison

I ran five repetitions on the same **52,940 shared test cases** across **134 snapshots**, using the same machine and one CPU thread. I used the history-only GraphSAGE checkpoint from seed 42 and one saved TFT checkpoint. I rotated the model order between repetitions.

The measured time begins with raw observations already in memory. It includes cleaning, pair-feature construction, history preparation for models that use it, graph construction for GraphSAGE, and model scoring. It excludes file I/O, model loading, warmup, threshold fitting, and the retrospective selection of shared evaluation cases.

History-aware models rebuilt observations across 163 session snapshots up to the last scoring snapshot; logistic regression built current observations for the 134 scoring snapshots. The existing 50 NM pair-observation generator uses exhaustive pair construction, so this is not an optimized sparse-history pipeline.

| Model | AP | F1 |
|---|---:|---:|
| Logistic regression | 0.4278 | 0.4992 |
| History GraphSAGE, seed 42 | 0.7119 | 0.6211 |
| TFT, one checkpoint | 0.8011 | 0.6658 |

Under these conditions, history GraphSAGE was slower than logistic regression but faster than TFT, and its AP fell between the two. The mean session runtimes were 5.37 ± 0.52 seconds for logistic regression, 11.16 ± 0.39 seconds for GraphSAGE, and 43.95 ± 3.73 seconds for TFT. These describe the tested offline procedure, not real-time per-snapshot latency. The GraphSAGE row uses one checkpoint, not a five-seed average.

There is a software-version caveat: the TFT scaler was loaded with a different scikit-learn version from the one used to save it. This is unsupported, although I checked the newly computed TFT scores against the saved predictions. The test session had also been examined before, and the TFT training target differed.

### 9.2 Synthetic scaling

I also timed the same checkpoints on synthetic traffic with 30 one-second snapshots and straight-line, constant-velocity trajectories. At each traffic size, all models scored the same predefined outside-proximity 15 NM candidate pairs. Each result is the mean ± sample standard deviation of three repetitions.

| Aircraft | 15 NM graph edges | Scored pairs | Logistic seconds | History GraphSAGE seconds | TFT seconds |
|---:|---:|---:|---:|---:|---:|
| 100 | 65 | 64 | 0.033 ± 0.002 | 0.679 ± 0.035 | 0.787 ± 0.102 |
| 250 | 376 | 373 | 0.158 ± 0.102 | 1.712 ± 1.254 | 2.625 ± 2.088 |
| 500 | 1,337 | 1,325 | 0.144 ± 0.087 | 2.371 ± 0.607 | 3.020 ± 0.078 |
| 1,000 | 5,418 | 5,349 | 0.271 ± 0.004 | 6.342 ± 0.164 | 10.061 ± 0.097 |

These synthetic inputs have no ground-truth onset labels, so the table measures runtime only. History models rebuild 30 frames of pair observations; logistic regression builds only the current frame. The timing excludes generation of synthetic inputs, initial selection of shared candidates, model loading, and warmup. The 250-aircraft timing was especially variable.

All models used the existing exhaustive pair generator, and I excluded initial candidate selection from the timed section. As a result, this test does **not** isolate the benefit of sparse graph construction. Larger real-traffic and streaming tests are still needed. The [real-session reports](experiments/eda/history_runtime/) and [synthetic scaling report](experiments/eda/history_runtime/synthetic_scaling.json) contain the individual measurements.

## 10. Conclusion and remaining work

The requested experiments are complete, and the results give a clearer picture of where the models stand:

1. **Neighboring-aircraft context:** Results are mixed. Pair-only had higher F1 in all five original matched ablation seeds, but full-neighbor had higher mean AP. This does not prove that neighboring information consistently helps or harms.
2. **Neighborhood radius:** In the tested setup, 15 NM had the highest mean AP, while 20 NM added many edges without improving mean AP or F1.
3. **Message content:** Original GraphSAGE aggregates node representations; relative pair features enter the classifier later. An additional experimental variant incorporated relative features into messages.
4. **TFT onset evaluation:** The saved TFT was evaluated on input windows ending outside the threshold, with observed future entry within 60 seconds as the positive target. Its test AP was 0.8011 on the evaluated population.
5. **GraphSAGE versus TFT:** On common test cases, the history-aware GraphSAGE mean AP was 0.7316, closer to TFT's 0.8011 than the earlier full-neighbor mean of 0.6291. TFT remained ahead in AP.
6. **Runtime:** In the tested real-session procedure, history GraphSAGE fell between logistic regression and TFT in both AP and measured total runtime. This does not establish a production or sparse-graph scalability advantage.

Overall, I would describe the original neighboring-context hypothesis as **not conclusively supported or disproved**. The history-aware result is encouraging, but a stronger follow-up would use matched architectures and training populations for the neighbor ablations, train TFT and GraphSAGE on the same onset target, and evaluate both on independent sessions. For the runtime question, the next step would be to include candidate discovery and incremental inference on larger real traffic.
