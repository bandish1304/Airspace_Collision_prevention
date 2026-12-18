# Comparing Graph and Temporal Models for Aircraft-Pair Proximity Prediction

Manuscript draft. Author, affiliation, and date to be added.

## Abstract

This study compares two ways of predicting when aircraft will come close to one another using ADS-B data from Southern California. The first model, GraphSAGE, represents each traffic snapshot as a graph. The second, a Temporal Fusion Transformer (TFT), uses the recent history of each aircraft pair. On 52,549 test observations available to both models, the TFT achieved an average precision (AP) of 0.789, compared with 0.218 for the original GraphSAGE model. The models were trained on different targets, however, and the shared observations covered only about half of the labeled GraphSAGE test candidates. In a separate TFT experiment, replacing learned variable-selection weights with equal weights reduced AP by 0.0139; shortening the input from 30 to 15 observations made little difference to AP. Longer training improved GraphSAGE validation performance, although the neighbor experiments did not show a clear benefit from surrounding traffic. We also observed feature shifts and mixed changes in performance between the validation and test sessions. The labels describe proximity according to a chosen rule, not confirmed collisions, and the results are not evidence that either model is ready for operational use.

## 1. Introduction

Two aircraft can be well separated at one moment and much closer a short time later. Predicting that change requires more than their current distance: altitude, speed, and direction also matter. The surrounding traffic may matter too, although it is not clear how much it adds to the information already available for the pair.

Conflict detection and resolution have a long history in air traffic research [1]. This project looks at a narrower problem: predicting whether an observed aircraft pair will meet a chosen proximity rule. We compare two approaches. The graph model represents aircraft as nodes and nearby pairs as edges, giving each aircraft access to information from its neighbors. The temporal model follows the recent history of a pair instead.

We compare the models on observations available to both, then examine their components and the possible contribution of graph neighbors. We also look at the TFT's internal weights, changes between the validation and test sessions, and a small synthetic scaling benchmark. Throughout the paper, "proximity" refers to our rule-based label rather than a confirmed collision or incident.

## 2. Related Work

Kuchar and Yang [1] review methods for detecting and resolving air traffic conflicts. Our study addresses only the prediction side of that broader problem; it does not propose a resolution system.

GraphSAGE [2] learns a representation for each node by combining its features with information from nearby nodes. That makes it a useful starting point for a traffic snapshot. To score a pair of aircraft, we add a decoder that uses both aircraft representations and their pairwise features.

The Temporal Fusion Transformer [3] combines recurrent processing, attention, gating, and variable selection for time-series forecasting. We adapt it here to predict a binary label for each pair. Its attention and variable-selection weights give us a way to inspect the model, although those weights are not causal explanations. For the imbalanced TFT training data, we use SMOTE [4] to create synthetic minority examples. We use Optuna [5] to explore hyperparameters.

## 3. Data and Targets

The data comes from OpenSky Network ADS-B state vectors collected in Southern California. It contains a backfill from September 25, 2026 and four sessions from October 7, 2026. We train on the first three sessions, validate on the afternoon session, and test on the evening session. The test session falls on October 8 in UTC. Keeping sessions together preserves their order in time and avoids randomly splitting observations from the same session.

Cleaning removes ground observations, invalid and duplicate aircraft records within a snapshot, and position reports older than 15 seconds. The graph model also requires finite values for its input features. Aircraft identifiers are used for matching observations and labels, not as model features.

We use two related but **different** target definitions:

1. **GraphSAGE future-conflict target.** A pair that is not already within both separation limits is positive if it enters a state with lateral distance at most 5 nautical miles (NM) and vertical separation at most 1,000 feet within the next 60 seconds, with at least one new aircraft position report. Negatives require sufficient follow-up without excessive gaps. Ongoing conflicts and incomplete or unknown cases are excluded.
2. **TFT target.** For a 30-observation input sequence, the label is positive if the current-proximity rule is met at least once in the next six observations. Windows are broken at pair changes, gaps longer than 30 seconds, session boundaries, and split boundaries. A pair can already be within the limits at the end of the input.

The 5 NM and 1,000 ft limits are labeling choices for this project. Meeting them is not the same as a confirmed collision, and we do not treat them as the applicable operational separation standard in every situation.

## 4. Methodology and Experimental Setup

### 4.1 Graph construction and GraphSAGE

For each snapshot, we build an undirected graph in which each usable aircraft is a node. Aircraft within 15 NM horizontally are connected. A haversine BallTree finds these nearby pairs without constructing every possible pair. An edge identifies a candidate for prediction, not a confirmed conflict. Each connection is supplied in both directions for message passing.

Each node has six features: latitude, longitude, altitude, ground speed, and the sine and cosine of track. Each candidate pair has six features: lateral distance, vertical separation, closing speed, bearing difference, capped log time to horizontal closest approach, and an indicator of whether a future closest approach exists. Node and pair scaling statistics are fitted on training data.

The saved GraphSAGE model has two layers, each with 64 hidden dimensions. It uses mean neighbor aggregation, ReLU activation, and 0.2 dropout during training. Each layer combines an aircraft's own representation with information from its neighbors. After two layers, information can travel up to two edges through the graph. The pair features are used later by the decoder, not in message passing.

To score a pair, the decoder takes the elementwise sum, absolute difference, and product of the two 64-dimensional aircraft embeddings. It joins those values with the six pair features, giving 198 inputs. These pass through a 64-unit linear layer, ReLU and dropout, followed by a final linear layer and sigmoid. Swapping the two aircraft leaves the decoder input unchanged.

The original saved model used Adam with learning rate 0.001 and weighted binary cross-entropy for five epochs. There was no early stopping; the best validation-AP checkpoint was epoch 5. The original run did not retain per-epoch loss curves or training time.

To check whether the original model had enough training and capacity, we varied its depth and hidden size in a small validation-only study. Each run used one seed, up to 30 epochs, and early stopping after five epochs without validation-AP improvement. We also compared the full graph with a graph without message-passing edges and a pair-only graph. In the pair-only version, nodes are duplicated for each pair, so the two aircraft remain connected but have no other neighbors. This also changes dropout sampling, so the comparison does not isolate the neighbor effect perfectly.

### 4.2 Temporal model and ablations

The TFT takes 30 observations of a pair's six kinematic features. The selected Week 9 model uses hidden size 64, two attention heads, and dropout of approximately 0.242. Its best saved checkpoint was at epoch 9. The tuning search used 12 Optuna trials of three epochs on subsets of the training and validation windows.

For full training, negative windows were sampled and SMOTE was applied to flattened training sequences, which were then reshaped. This produced 351,090 training windows, including 117,030 positives, of which 93,624 were synthetic. Validation and test windows were not resampled. Interpolating flattened trajectories does not guarantee physically realistic aircraft motion.

For the Week 11 ablation, we retrained a full TFT and two variants. One replaced the learned variable-selection weights with fixed equal weights; the other used only the most recent 15 observations. All three used the same splits and training settings, with up to 18 epochs and validation-loss early stopping. We evaluated the shorter model on the same eligible windows as the full model. Static covariates were not implemented, so we did not test a no-static-covariate variant. The retrained full-TFT checkpoint is different from the Week 9 checkpoint used in the main comparison.

### 4.3 Evaluation

For the main comparison, we match the saved Week 9 TFT and GraphSAGE predictions by aircraft pair and snapshot time. We evaluate both against the GraphSAGE 60-second future-conflict label on those matched rows. This makes the evaluation target common, but it does not change the fact that the TFT was trained on its six-observation target. The two labels disagree on 275 matched validation rows and 137 matched test rows.

We choose each model's decision threshold on validation data using a cost that counts a missed positive five times as heavily as a false alarm. Precision, recall, and F1 are reported at that threshold. AP and area under the receiver operating characteristic curve (AUROC) instead measure score ranking across thresholds. Positives are rare, which makes AP and precision useful to examine, although both also depend on prevalence.

For the main test comparison, we calculate 95% intervals for the differences using 2,000 paired bootstrap resamples of aircraft-pair clusters. The Week 11 ablations use the same approach on windows labeled with the TFT target. Resampling pairs accounts for repeated observations of a pair, but different pairs can still share aircraft and snapshots. The intervals therefore do not replace evaluation across independent sessions.

### 4.4 Interpretation and time-window analysis

For Week 12, we extracted attention and variable-selection weights from the separately retrained Week 11 full TFT on 2,000 validation windows, stratified to contain 1,000 positives and 1,000 negatives under the TFT target. We compared the 500 highest- and 500 lowest-scoring windows. This deliberately balanced sample does not represent the natural class prevalence.

For Week 13, the three training sessions were pooled as the feature-distribution reference. The validation session served as the earliest held-out performance baseline, and the test session was the single later window. We evaluated saved predictions without retraining. Continuous features were compared with Kolmogorov-Smirnov (KS) and Wasserstein distances; the binary closest-approach indicator was compared using a percentage-point change in rate. For each population and period, sampling was uniform with a fixed seed and at most 100,000 rows. The three populations were aircraft nodes, 15 NM graph edges, and 50 NM pair observations. The last population is relevant to TFT inputs but is not identical to the TFT sequence-window population.

## 5. Results

### 5.1 Main GraphSAGE and TFT comparison

The shared test set contains 52,549 aligned pair-observations, including 791 positives, over 134 snapshots. It covers 49.6% of the 105,856 labeled GraphSAGE test candidates; pairs without matching TFT history are excluded. Rows are repeated observations, not independent encounters.

| Model | Validation-selected threshold | Precision | Recall | F1 | AP | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| GraphSAGE | 0.9340 | 0.241 | 0.707 | 0.359 | 0.218 | 0.970 |
| Week 9 TFT | 0.7763 | 0.525 | 0.850 | 0.649 | 0.789 | 0.995 |

**Table 1.** Shared test performance against the GraphSAGE target. Source: [shared evaluation results](../experiments/eda/week10_shared_harness_metrics.csv).

The TFT ranked positive examples more effectively than the original GraphSAGE model on these matched rows. Its AP was higher by 0.571, with a 95% pair-cluster bootstrap interval of [0.508, 0.621] across 2,693 clusters. This comparison concerns the two saved checkpoints on the shared subset. It does not tell us how much of the difference comes from architecture, history length, training budget, or the different training targets.

![Precision-recall curves and paired metric differences for GraphSAGE and TFT](../experiments/figures/week10_gnn_vs_tft.png)

**Figure 1.** Shared test comparison. Points on the precision-recall curves use validation-selected thresholds; intervals show paired aircraft-pair bootstrap differences. The no-skill AP line reflects the test positive rate.

On a different, larger set of 105,856 labeled GraphSAGE candidate pairs, a six-feature logistic regression achieved AP 0.4387, compared with 0.2435 for GraphSAGE. These values should not be compared directly with Table 1 because the evaluation populations differ.

### 5.2 GraphSAGE training and neighbor studies

| Configuration | Best validation epoch | Validation AP |
|---|---:|---:|
| 1 layer, 32 hidden | 23 | 0.5341 |
| 2 layers, 32 hidden | 27 | 0.5592 |
| 2 layers, 64 hidden | 28 | 0.5994 |
| 2 layers, 128 hidden | 29 | 0.6034 |
| 3 layers, 64 hidden | 23 | 0.6032 |

**Table 2.** Validation-only architecture study. See the [GraphSAGE study report](../README5.md) for losses, training times, and curves.

In the new two-layer, 64-dimensional run, validation AP rose from 0.2552 at epoch 5 to 0.5994 at epoch 28. This suggests that five epochs may not have been enough for the original model. The newer run, however, is not the checkpoint evaluated in Table 1. A hidden size of 128 and a three-layer model both reached slightly higher AP, but the differences are small and come from only one seed and one validation session.

The originally reported GraphSAGE model already uses surrounding neighbors. In the validation neighbor study, the full graph reached AP 0.5994, the version without message-passing edges reached 0.6136, and the pair-only graph reached 0.6290. We did not find a benefit from surrounding traffic in this experiment. Still, graph construction and dropout sampling differ between the setups, and the study used only one seed and validation session. None of these newer models replaced the original model in the test comparison.

### 5.3 TFT component ablations

The three Week 11 models were evaluated on the same 234,282 test windows, with 2,442 positives under the TFT's own six-observation target. These numbers and models are not directly comparable to Table 1.

| Variant | Test AP | AP difference from full TFT | 95% paired bootstrap interval |
|---|---:|---:|---:|
| Full TFT, 30 observations | 0.9471 | - | - |
| Fixed equal variable weights | 0.9333 | -0.0139 | [-0.0224, -0.0073] |
| 15-observation encoder | 0.9477 | +0.0005 | [-0.0052, +0.0060] |

**Table 3.** TFT ablation results. Intervals use 2,000 resamples of 8,307 aircraft-pair clusters. Sources: [metrics](../experiments/eda/week11_ablation_metrics.csv) and [bootstrap intervals](../experiments/eda/week11_ablation_comparison_ci.csv).

The equal-weight model had lower AP than the full TFT. The shorter encoder's AP was close to the full model's, and its interval included zero. That does not prove that the two input lengths are equivalent.

### 5.4 TFT interpretation

All 500 high-score windows in the stratified validation sample were positive under the TFT target, and 441 were already within the proximity limits at the end of the input. The mean vertical-separation selection weight was 0.279 in the high-score group and 0.186 in the low-score group. Mean attention on the oldest input frame was 0.064 and 0.315, respectively.

![Difference in TFT variable-selection weights between high-score and low-score validation groups](../experiments/figures/week12_risk_group_variable_difference.png)

**Figure 2.** Difference in mean encoder variable-selection weights, high-score minus low-score group, across input frames. The groups are drawn from a class-balanced sample and are not representative of normal traffic prevalence.

These weights describe the model's behavior; they do not show what caused a prediction. Vertical separation is part of the proximity rule itself, and many high-score windows were already within the limits before the forecast interval. We therefore cannot conclude from this analysis that the TFT learned precursors to a new conflict.

### 5.5 Feature shifts and performance over time

Relative to the pooled training reference, the largest continuous-feature KS differences in the test window were 0.121 for node speed, 0.044 for bearing difference among 15 NM graph edges, and 0.085 for vertical separation among 50 NM pair observations. The binary closest-approach indicator increased by about 3.06 percentage points for graph edges and 3.02 points for 50 NM pair observations. Measurements include repeated aircraft and pair observations.

![Feature-distribution shifts relative to the training reference](../experiments/figures/week13_feature_drift.png)

**Figure 3.** Feature shifts for the validation and test windows. See the [full drift table](../experiments/eda/week13_feature_drift/feature_drift.csv) for KS, Wasserstein, and binary-rate results.

| Model and metric | Validation baseline | Later test window | Change, percentage points |
|---|---:|---:|---:|
| GraphSAGE AP | 0.2268 | 0.2175 | -0.93 |
| GraphSAGE recall | 0.7100 | 0.7067 | -0.33 |
| Week 9 TFT AP | 0.7691 | 0.7890 | +1.99 |
| Week 9 TFT recall | 0.8708 | 0.8496 | -2.13 |

**Table 4.** Shared-set performance using the same validation-selected thresholds. Source: [time-window evaluation](../experiments/eda/week13_model_evaluation.csv).

![Changes in performance from the validation baseline to the later test window](../experiments/figures/week13_performance_change.png)

**Figure 4.** Differences relative to the validation performance baseline. Not every metric worsened.

The positive rates were 1.56% and 1.51% on the aligned validation and test sets, respectively. Validation was used for model and threshold selection, and the test session had already been examined in earlier experiments. With only one later session and no interval for these changes, we cannot attribute the performance differences to the measured feature shifts.

### 5.6 Illustrative traffic view and scaling

![Aircraft positions and GraphSAGE risk scores in the test session](../experiments/figures/week13_position_risk.png)

**Figure 5.** Three snapshots from the central ten minutes of the test session, with full-area and zoomed views. Grey points are usable aircraft; lines connect saved eligible GraphSAGE pairs scoring at or above the validation-selected threshold of 0.9340. The figure is retrospective and does not display trajectories or altitude. Lines are model flags, not confirmed conflicts; the absence of a line is not evidence of safety.

In a separate fixed-seed synthetic benchmark with 1,000 aircraft, graph construction plus GraphSAGE inference took a mean of 36.4 ms per snapshot, compared with 554.2 ms for exhaustive pair construction plus logistic regression, over seven repetitions on the test machine.

![Synthetic scaling benchmark comparing candidate construction and inference](../experiments/figures/graphsage_scaling_benchmark.png)

**Figure 6.** Synthetic candidate counts and end-to-end times. The pipelines use different candidate sets: 5,418 sparse edges versus 499,500 exhaustive pairs at 1,000 aircraft. The result is not a comparison of predictive quality or a real-world latency guarantee.

## 6. Discussion

The Week 9 TFT performed better than the original GraphSAGE model on the matched test observations. Logistic regression also outperformed that GraphSAGE checkpoint on the larger graph candidate set. The longer training study suggests that a better-trained graph model deserves a fresh test. The present comparison alone cannot establish that graphs are inherently less predictive: the models also differ in their targets, inputs, and training budgets.

The neighbor experiment leaves an important question open. The full graph did not beat the simpler variants on validation, but one seed is not enough to decide whether traffic context helps. A stronger test would repeat the comparison across seeds and sessions while keeping the rest of the computation as similar as possible.

The labels are based on observed separation, not incident reports or operational conflict assessments. Some TFT interpretation windows were already inside the limits, and the proximity inputs are closely related to the labeling rule. The two models also have different forecast targets and coverage: the matched test set excludes pairs without the required TFT history. Repeated observations and shared aircraft limit independence even when we bootstrap by pair. Finally, the data comes from a small number of sessions in one region, and both validation and test sessions have been reused during the project.

Future work should use a common forecast target and observation horizon for all models, evaluate longer-trained graph models and controlled neighbor ablations across multiple seeds, and reserve additional days and regions for genuinely new testing. Calibration, realistic synthetic-sequence generation, candidate coverage, and operational evaluation also need study before any deployment claim.

## 7. Conclusion

The Week 9 TFT outperformed the original GraphSAGE checkpoint on the matched test subset, though the models' different training targets and incomplete alignment limit that comparison. Learned variable selection helped the TFT in the ablation, while the neighbor experiments did not show a clear benefit from surrounding traffic. Longer training improved GraphSAGE on validation, making it worth testing again on new data. Broader, independently held-out evaluation is needed before these results can support an operational claim.

## References

1. J. K. Kuchar and L. C. Yang, "A review of conflict detection and resolution modeling methods," *IEEE Transactions on Intelligent Transportation Systems*, vol. 1, no. 4, pp. 179-189, 2000. [https://doi.org/10.1109/6979.898217](https://doi.org/10.1109/6979.898217).
2. W. Hamilton, Z. Ying, and J. Leskovec, "Inductive representation learning on large graphs," *Advances in Neural Information Processing Systems 30*, 2017. [Proceedings page](https://proceedings.neurips.cc/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html).
3. B. Lim, S. O. Arik, N. Loeff, and T. Pfister, "Temporal Fusion Transformers for interpretable multi-horizon time series forecasting," *International Journal of Forecasting*, 2021. [https://doi.org/10.1016/j.ijforecast.2021.03.012](https://doi.org/10.1016/j.ijforecast.2021.03.012).
4. N. V. Chawla, K. W. Bowyer, L. O. Hall, and W. P. Kegelmeyer, "SMOTE: Synthetic Minority Over-sampling Technique," *Journal of Artificial Intelligence Research*, vol. 16, pp. 321-357, 2002. [https://doi.org/10.1613/jair.953](https://doi.org/10.1613/jair.953).
5. T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, "Optuna: A next-generation hyperparameter optimization framework," 2019. [arXiv:1907.10902](https://arxiv.org/abs/1907.10902).
