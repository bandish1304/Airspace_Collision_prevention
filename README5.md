# GraphSAGE: Steps 1 and 2

## Step 1: Describe the model

### 1.1 How I build the graph

I make one graph for each aircraft snapshot. Each usable aircraft is a node.
I connect two aircraft when their horizontal distance is 15 nautical miles
or less. The code finds nearby aircraft with a haversine BallTree instead of
calculating every possible pair.

Before making the graph, the data-cleaning code removes ground observations,
invalid records, duplicate aircraft records within a snapshot, and positions
older than 15 seconds. The model also drops aircraft without finite values
for its node features. ICAO24 is used to identify aircraft and match labels;
it is not a model input.

Each connection is stored once, then supplied in both directions for
message passing. A connection means that the pair is a candidate for
prediction. It does not mean the pair is in conflict. The 15 NM rule uses
horizontal distance, not altitude separation.

### 1.2 Features for each aircraft

Each node has six features from the current snapshot:

| Feature | What it represents |
|---|---|
| `latitude` | Latitude in degrees |
| `longitude` | Longitude in degrees |
| `altitude_m` | Barometric altitude, or geometric altitude if barometric is missing, in metres |
| `velocity_mps` | Ground speed in metres per second |
| `track_sin` | Sine of the aircraft's track |
| `track_cos` | Cosine of the aircraft's track |

Track is represented with sine and cosine because directions wrap around.
For example, 359 degrees is close to 1 degree. The model scales node and
pair features using statistics calculated from training data only.

### 1.3 Features for each pair

For each candidate pair, the model calculates six features from the two
aircraft's current states:

| Feature | What it represents |
|---|---|
| `lateral_distance_nm` | Horizontal distance in nautical miles |
| `vertical_separation_m` | Difference in altitude in metres |
| `closing_speed_mps` | How quickly the aircraft are moving together or apart |
| `bearing_difference_deg` | Smallest difference between their tracks, from 0 to 180 degrees |
| `log_time_to_cpa` | Log of the time to horizontal closest approach, capped at 3,600 seconds |
| `has_cpa` | Whether the constant-velocity calculation finds a future closest approach |

If that calculation finds no future closest approach, the capped time is
used and `has_cpa` is 0. Pairs with missing or non-finite model features
are removed.

These six pair features go into the pair classifier. GraphSAGE itself uses
the aircraft features and graph connections to create aircraft embeddings;
it does not use pair features in neighbor aggregation.

### Example using a real snapshot

I took these aircraft from one snapshot in the cleaned 7:39 PM session. The
snapshot timestamp is `1791427147` (October 8, 2026, 02:39:07 UTC).

| Aircraft | ICAO24 | Latitude | Longitude |
|---|---|---:|---:|
| A | `0d0c86` | 33.5479 | -118.1745 |
| B | `a146ce` | 33.7289 | -118.0439 |
| C | `47880d` | 33.9960 | -118.3220 |

I calculated the distances from their recorded coordinates using the
project's haversine formula. A-B are about **12.68 NM** apart, A-C about
**27.89 NM**, and B-C about **21.20 NM**. So only A-B are connected under
the 15 NM rule. This example shows how the rule works; it does not say that
any of these pairs were in conflict. I calculated these distances separately
and did not run the graph-building function for this example.

The source observations are in
[`states_socal_session_1791427160_07-39PM.csv`](data/processed/cleaned_states/states_socal_session_1791427160_07-39PM.csv).

### 1.4 GraphSAGE layers and settings

The saved model has two GraphSAGE layers, with 64 hidden values in each
layer. The first layer combines each aircraft's features with information
from its directly connected neighbors. The next layer does the same using
the updated features, so information can travel two edges through the graph.
The result is a 64-value embedding for each aircraft.

| Setting | Value |
|---|---|
| GraphSAGE layers | 2 |
| Hidden dimensions | 64 |
| Aggregation | Mean |
| Activation | ReLU after each layer |
| Dropout | 0.2 during training |

Mean aggregation averages the neighbor information. Each layer also uses the
aircraft's own representation. ReLU sets negative values to zero. Dropout
randomly disables 20% of activations during training; it is off during
evaluation.

The pair classifier also has a ReLU layer and 0.2 dropout. These settings
describe the saved future-conflict model. The experiments in Step 2 compare
other layer counts and hidden sizes.

### 1.5 How the model scores a pair

For a candidate pair, the model takes the two aircraft embeddings and
calculates their element-by-element sum, absolute difference, and product.
It joins these three 64-value results with the six pair features. The
classifier therefore receives **198 values** (64 + 64 + 64 + 6).

This representation is the same if the aircraft are swapped. The classifier
then uses a linear layer with 64 values, ReLU, and dropout, followed by a
final linear layer that returns one score (a logit). Applying sigmoid to the
score gives a probability for the future-conflict label.

The target is a rule-based entry into the project's separation limits within
the next 60 seconds. It is not a confirmed collision.

### What is propagated during message passing?

For the full-neighbor model used in the five-seed experiments, the data flow
for a target pair A-B is:

1. **Build the graph.** Aircraft with usable current-state features are
   nodes. At the baseline radius, aircraft within 15 NM horizontally are
   connected; connections are supplied in both directions. Pair features
   must be finite for a connection to be retained. The graph can include
   connections whose labels are unknown, even though only labeled pairs
   are scored for training and evaluation. In the radius study, message
   connections instead use the chosen 10, 15, or 20 NM radius, while target
   pairs remain within 15 NM.
2. **Aggregate node information.** The first `SAGEConv` layer receives
   `graph.x` and `graph.edge_index`: the six standardized node features in
   Section 1.2 and the list of connections. For example, A receives
   information from connected aircraft C; mean aggregation combines all of
   A's neighbors, and the layer also uses A's own features. The second layer
   repeats this process using learned first-layer representations, not the
   original six values directly. Thus, two layers can incorporate information
   from aircraft up to two connections away.
3. **Score A-B.** The classifier combines A's and B's final embeddings with
   the six standardized **A-B** pair features in Section 1.3. It does not
   receive a separate list of the surrounding neighbors' pair features.

| Information | Used to construct or filter message connections? | Explicit input to aggregation? | Input to target-pair classifier? |
|---|---|---|---|
| Current aircraft latitude, longitude, altitude, ground speed, and track sine/cosine | Positions determine the radius; usable node features are required | Yes, as node features in the first layer; later layers use learned representations | Indirectly through the two endpoint embeddings |
| Horizontal separation | Yes, to select connections by radius and through finite-feature filtering | No | Yes, for A-B |
| Vertical separation, closing speed, and track difference | Checked for finite values when retaining connections | No | Yes, for A-B |
| Time to horizontal CPA and `has_cpa` | Transformed pair features are checked for finite values when retaining connections | No | Yes, for A-B |

The numerical edge features are **not** passed to `SAGEConv` as message
inputs or edge weights. Distance still affects *which* aircraft can exchange
messages, and the network may learn relationships from the node features and
connectivity; it is not given explicit relative-feature values during
aggregation. CPA here means **time to horizontal closest approach**, estimated
from current positions and ground velocities under constant velocity. It is
capped at 3,600 seconds, transformed as `log1p`, and paired with `has_cpa`;
closest-approach distance is not a separate classifier feature. The CPA
calculation uses current-state inputs, not observed future trajectories.

This is a clarification of the existing implementation, not a new experiment
or a change to the model. The relevant code is in
[`data.py`](src/gnn/data.py), [`sparse_graph.py`](src/graph/sparse_graph.py),
[`kinematics.py`](src/features/kinematics.py), and
[`model.py`](src/gnn/model.py).

### Code and saved settings

- Graph and features: [`sparse_graph.py`](src/graph/sparse_graph.py)
- Model inputs and graph labels: [`data.py`](src/gnn/data.py)
- Model layers and pair classifier: [`model.py`](src/gnn/model.py)
- Tuning and saved configuration: [`future_tuning.py`](src/gnn/future_tuning.py), [`best_config.json`](data/processed/graphsage_tuning/best_config.json)

## Step 2: Check if GraphSAGE was undertrained or too small

### What the original run did

The original saved model trained for **5 epochs** with Adam and a learning
rate of **0.001**. It used weighted binary cross-entropy to account for the
small number of positive examples. Training used one snapshot graph per
optimizer update; the number of labeled pairs in a graph varies.

There was no early stopping in that run. It trained for the chosen number
of epochs and saved the epoch with the best validation average precision
(AP). The saved model's best epoch was epoch 5, with validation AP **0.2577**.
The model is saved at [`future_graphsage.pt`](models/future_graphsage.pt).

The original run did not save per-epoch training and validation losses or
training time, so those cannot be reported for that run.

### Earlier hidden-size comparison

The earlier tuning run compared 32 and 64 hidden dimensions at two learning
rates. All settings used two layers and up to five epochs.

| Hidden dimensions | Learning rate | Best epoch | Validation AP |
|---:|---:|---:|---:|
| 32 | 0.001 | 5 | 0.2356 |
| 64 | 0.001 | 5 | 0.2550 |
| 32 | 0.0005 | 4 | 0.2160 |
| 64 | 0.0005 | 5 | 0.2453 |

In this small comparison, 64 dimensions did better than 32 at both learning
rates. It did not test deeper models or larger hidden sizes.

### New training and model-size experiment

I ran five more configurations on the same training and validation splits:

| GraphSAGE layers | Hidden dimensions |
|---:|---:|
| 1 | 32 |
| 2 | 32 |
| 2 | 64 |
| 2 | 128 |
| 3 | 64 |

All five used Adam (learning rate 0.001), mean aggregation, dropout 0.2,
and seed 42. Like the original run, each update used one snapshot graph,
not a fixed number of aircraft pairs. Each run could train for up to 30 epochs. I stopped a run if
validation AP did not improve for five epochs and saved its best-AP
checkpoint.

The training and validation losses are class-weighted binary cross-entropy,
averaged over labeled pairs. Precision, recall, and F1 use a fixed
probability threshold of 0.5. AP uses the full ranking of scores and does
not depend on that threshold. The reported time includes training and
per-epoch evaluation, but not loading the data or preparing the graphs.
The test split was not used.

### Results

Each row reports results at that model's best validation-AP epoch. Time is
the total time for the run, including any epochs after the best epoch before
early stopping or the 30-epoch limit.

| Layers | Hidden | Epochs run | Best epoch | Validation AP | Validation loss | Precision | Recall | F1 | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 28 | 23 | 0.5341 | 0.2860 | 0.1443 | 0.9941 | 0.2520 | 439.6 |
| 2 | 32 | 30 | 27 | 0.5592 | 0.2649 | 0.1633 | 0.9934 | 0.2806 | 516.9 |
| 2 | 64 | 30 | 28 | 0.5994 | 0.2296 | 0.1803 | 0.9912 | 0.3051 | 623.1 |
| 2 | 128 | 30 | 29 | 0.6034 | 0.2236 | 0.1971 | 0.9897 | 0.3288 | 426.8 |
| 3 | 64 | 28 | 23 | 0.6032 | 0.2638 | 0.1576 | 0.9944 | 0.2721 | 261.3 |

The 1-layer/32 and 3-layer/64 runs stopped after five epochs without an AP
improvement. The other three reached the 30-epoch limit. Run times are from
this machine and should not be treated as a general speed comparison.

The [loss curves](data/processed/graphsage_training_study/loss_curves.png)
show that the losses generally fell, but moved up and down between epochs.
For the original 2-layer/64 model in this experiment, training loss fell
from 0.8722 at epoch 1 to 0.2521 at its best-AP epoch (28). Validation loss
fell from 0.8372 to 0.2296. Both were higher again at epoch 30. The
[per-epoch results](data/processed/graphsage_training_study/layers2_hidden64_history.csv)
include the full loss, AP, precision, recall, and F1 history.

### What these results suggest

The 2-layer/64 model's validation AP was **0.2552 at epoch 5** and reached
**0.5994 at epoch 28** in the new run. This suggests that five epochs were
not enough for this setup.

With two layers, validation AP rose from 0.5592 at 32 dimensions to 0.5994
at 64 and 0.6034 at 128. The 3-layer/64 model reached 0.6032, close to the
2-layer/64 result. The larger-model differences are small. These results
come from one seed and one validation session, so they are preliminary.

Precision is low and recall is high at the fixed 0.5 threshold. In other
words, the model catches most positive pairs but also flags many negative
pairs. These are validation results, not test results, and the scores should
not be treated as calibrated real-world probabilities.

The experiment code is [`training_study.py`](src/gnn/training_study.py).
The summary, per-epoch histories, curves, and checkpoints are in
[`graphsage_training_study/`](data/processed/graphsage_training_study/).
This output folder is Git-ignored, so keep a separate copy if you need to
share or retain the results.

## Step 3: Does neighbor information help?

I trained the same two-layer, 64-dimension model in two ways. Both runs used
the same training and validation data and the same model settings.

- **With neighbors:** the model could use information from nearby aircraft.
- **Without neighbors:** I removed all graph connections. The model still
  used each aircraft's own features and the six features for the pair being
  scored.

I trained each version for up to 30 epochs and kept the one that did best on
the validation data. I stopped if its validation score did not improve for
five epochs. I did not use the test data. Precision, recall, and F1 below
use a probability cutoff of 0.5. Average precision (AP) measures how well the
model ranks positive pairs above negative pairs.

### Results

| Setting | Best epoch | Validation AP | Validation loss | Precision | Recall | F1 | Training time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| With neighbors | 28 | 0.5994 | 0.2296 | 0.1803 | 0.9912 | 0.3051 | 478.5 |
| Without neighbors | 28 | 0.6136 | 0.2409 | 0.1733 | 0.9953 | 0.2952 | 454.0 |

Both versions reached the 30-epoch limit. The version without graph
connections had slightly higher AP, but its validation loss was also higher.
At the 0.5 cutoff, the version with neighbors had slightly better precision
and F1; the version without neighbors had slightly higher recall.

### What I take from this

In this run, adding neighbor information did **not** improve AP. The
difference was small, and I ran each version once on one validation split.
More runs are needed before drawing a firm conclusion.

I removed every connection in the no-neighbor version, including the
connection between the two aircraft being scored. Their relationship was
still described by the six pair features. This means the experiment compares
using all graph connections with using none. It does not tell us whether
aircraft around the target pair help, separately from the connection between
the target aircraft themselves. I tested that more specific question below.

The [loss curves](data/processed/graphsage_neighbor_ablation/loss_curves.png)
and per-epoch histories are saved in
[`graphsage_neighbor_ablation/`](data/processed/graphsage_neighbor_ablation/).
The experiment is implemented in
[`neighbor_ablation.py`](src/gnn/neighbor_ablation.py). The output folder is
Git-ignored, so keep a separate copy if you need to share or retain it.

### Pair-only comparison

I ran a third version that keeps the connection between the two aircraft
being scored but removes all other aircraft from that pair's graph. Each
target pair gets its own two-aircraft graph, so an aircraft shared by
several pairs cannot carry information between them. The aircraft features,
pair features, labels, splits, and model settings are the same as in the
earlier comparison.

| Setting | Best epoch | Validation AP | Validation loss | Precision | Recall | F1 | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full graph, with neighbors | 28 | 0.5994 | 0.2296 | 0.1803 | 0.9912 | 0.3051 | 478.5 |
| Target pair only | 21 | 0.6290 | 0.1950 | 0.2207 | 0.9903 | 0.3610 | 1068.1 |
| No message-passing edges | 28 | 0.6136 | 0.2409 | 0.1733 | 0.9953 | 0.2952 | 454.0 |

As before, the table uses the best validation-AP checkpoint and a 0.5
cutoff for precision, recall, and F1. The pair-only run stopped at epoch 26
after five epochs without an AP improvement; the other two reached the
30-epoch limit. Times include training and per-epoch evaluation, not graph
preparation, and should not be treated as a controlled speed comparison.

The pair-only model had higher validation AP and F1 than the full-graph
model in this run. This does not show that surrounding traffic is always
unhelpful or prove why the scores differ. It is one seed and one validation
session, and the models were trained separately. In the pair-only version,
aircraft are copied for each target pair, which also changes how dropout is
sampled during training. More seeds and independent data are needed before
drawing a firm conclusion.

### Five-seed follow-up

Run `python -m src.gnn.multiseed_ablation` to repeat all three variants with
seeds 42–46. Each seed uses the same training, validation, and test splits,
two-layer/64-channel architecture, training settings, and train-only feature
scaler. The best validation-AP checkpoint is evaluated on both validation and
test data. Precision, recall, and F1 use the original fixed 0.5 cutoff.

The report includes AP, precision, recall, F1, Recall@5, and Recall@10 for
each run and their mean and sample standard deviation across seeds. Recall@K
selects the top K pairs in each snapshot and divides all selected positives
by all positive pair-snapshot cases. Ties are resolved by aircraft IDs.
Repeated observations of the same pair are separate cases.

Results and the aggregate summary are saved under
`experiments/eda/graphsage_multiseed_ablation/`; training histories and
checkpoints are saved under `data/processed/graphsage_multiseed_ablation/`,
which is Git-ignored. Completed seed/variant evaluations are retained if the
command is restarted. The test split has been used in prior model comparisons;
these results are not an independent new-data replication. The pair-only
graph also changes dropout sampling, so differences cannot be attributed
solely to surrounding neighbors.

#### Five-seed results

The study completed all 15 training runs. The tables report mean ± sample
standard deviation over seeds 42–46. Test evaluation covers 105,856 labeled
pair-snapshot cases, including 1,577 positives. Validation covers 186,418
cases, including 3,195 positives.

| Test setting | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| Full-neighbor | 0.6332 ± 0.0124 | 0.1779 ± 0.0120 | 0.9886 ± 0.0013 | 0.3014 ± 0.0173 | 0.3573 ± 0.0054 | 0.5807 ± 0.0088 |
| No message passing | 0.6315 ± 0.0078 | 0.1595 ± 0.0058 | 0.9938 ± 0.0026 | 0.2748 ± 0.0085 | 0.3637 ± 0.0088 | 0.5872 ± 0.0087 |
| Pair-only | 0.6063 ± 0.0215 | 0.2021 ± 0.0144 | 0.9926 ± 0.0013 | 0.3356 ± 0.0201 | 0.3552 ± 0.0053 | 0.5967 ± 0.0070 |

| Validation setting | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| Full-neighbor | 0.6128 ± 0.0096 | 0.1829 ± 0.0101 | 0.9932 ± 0.0016 | 0.3088 ± 0.0143 | 0.1987 ± 0.0037 | 0.3574 ± 0.0044 |
| No message passing | 0.6162 ± 0.0104 | 0.1716 ± 0.0067 | 0.9959 ± 0.0011 | 0.2927 ± 0.0097 | 0.2001 ± 0.0040 | 0.3570 ± 0.0052 |
| Pair-only | 0.6109 ± 0.0144 | 0.2147 ± 0.0156 | 0.9909 ± 0.0011 | 0.3527 ± 0.0212 | 0.1926 ± 0.0067 | 0.3603 ± 0.0068 |

On the test split, pair-only has higher F1 than full-neighbor for all five
matched seeds, but higher AP for only one of five. It does not consistently
beat full-neighbor across metrics: at the fixed 0.5 cutoff, it improves
precision and F1, while full-neighbor has higher mean AP. These outcomes
alone do not establish whether surrounding aircraft add noise, particularly
because pair isolation also changes dropout sampling.

The [per-run metrics](experiments/eda/graphsage_multiseed_ablation/runs.csv)
and [summary](experiments/eda/graphsage_multiseed_ablation/summary.csv)
include both splits. Training times in the per-run file include training and
per-epoch evaluation, not graph preparation; they are not a controlled
runtime comparison. These GraphSAGE results do not establish a fair
comparison with TFT until the models' task definitions are aligned.

### Neighborhood-radius study

The radius study varies message-passing distance over 10, 15, and 20 NM
while keeping the candidate prediction pairs fixed at 15 NM for training,
validation, and test. Each distance is trained separately with seeds 42–46.
For example, a pair 12 NM apart is still scored at the 10 NM message radius,
even though its members do not directly exchange messages. The 20 NM graph
can include context aircraft beyond the prediction-pair radius.

Each invocation runs only one combination, so it is safe to stop between
runs. For example, run `python -m src.gnn.radius_study --radius 10 --seed 42`.
Results are saved in `experiments/eda/graphsage_radius_study/`; completed
runs are not overwritten. The summary shows how many seeds are complete
and uses sample standard deviations when at least two are available.
Fingerprints check that the labeled prediction pairs remain unchanged
across radii. Training and model settings match the five-seed study above;
test results use the fixed 0.5 cutoff and the same Recall@5/10 definitions.

Graph counts treat each message-passing connection as one undirected edge.
Reported degree and density are means over snapshots, with density defined as
edges divided by possible undirected pairs. Graph-build timing includes node
cleaning, fixed target-pair and message-edge construction, feature creation,
and label alignment, but excludes file loading. For non-15 NM radii this
implementation builds target and message edges separately. Inference timing
is a warmed-up mean of three CPU passes over labeled snapshots, excluding
construction and preprocessing; training time includes per-epoch evaluation.
These are local measurements, not controlled cross-model runtime comparisons.
The 15 NM runs were also rerun so runtime measurements use the same
instrumentation and environment.

#### Results

All 15 runs completed. The following test results are mean ± sample standard
deviation across five seeds. The test set contains 166 snapshots and 105,856
labeled target pairs, including 1,577 positives.

| Message radius | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| 10 NM | 0.6039 ± 0.0192 | 0.1851 ± 0.0098 | 0.9924 ± 0.0014 | 0.3120 ± 0.0139 | 0.3488 ± 0.0142 | 0.5740 ± 0.0126 |
| 15 NM | 0.6332 ± 0.0124 | 0.1779 ± 0.0120 | 0.9886 ± 0.0013 | 0.3014 ± 0.0173 | 0.3573 ± 0.0054 | 0.5807 ± 0.0088 |
| 20 NM | 0.6012 ± 0.0318 | 0.1758 ± 0.0242 | 0.9930 ± 0.0027 | 0.2980 ± 0.0351 | 0.3439 ± 0.0131 | 0.5688 ± 0.0161 |

| Message radius | Mean test edges per snapshot | Total test edges | Mean test degree | Mean test density |
|---|---:|---:|---:|---:|
| 10 NM | 362.3 | 60,134 | 4.47 | 0.0277 |
| 15 NM | 763.3 | 126,709 | 9.41 | 0.0584 |
| 20 NM | 1,226.1 | 203,531 | 15.11 | 0.0938 |

Total edges are summed across test snapshots, not unique aircraft pairs.
Graph counts are identical across seeds because the data and graph
construction are fixed.

| Message radius | Graph build, ms/test snapshot | Test inference, seconds/pass | Training and per-epoch evaluation, seconds |
|---|---:|---:|---:|
| 10 NM | 57.6 ± 23.4 | 0.353 ± 0.165 | 483 ± 161 |
| 15 NM | 41.5 ± 20.5 | 0.487 ± 0.306 | 616 ± 338 |
| 20 NM | 84.6 ± 23.2 | 0.870 ± 0.278 | 1,118 ± 246 |

Times are mean ± sample standard deviation across the five runs; inference
per pass covers the full set of 166 test graphs. Timing varied substantially
between runs, so these are descriptive local measurements, not controlled
hardware benchmarks. In particular, validation inference for the 15 NM,
seed 44 run took 123.8 seconds per pass on average, an extreme outlier that
is retained in the saved results. Graph construction for 10 and 20 NM also
builds the fixed target graph and message graph separately, whereas 15 NM
reuses the same edges; build times therefore reflect implementation as well
as graph size.

The 15 NM radius achieved the highest mean test AP and Recall@5/10; 10 NM
had the highest mean F1 at the fixed 0.5 cutoff. Increasing to 20 NM did not
improve mean AP or F1 in this experiment, despite substantially more edges.
These results do not prove why performance differs, and the previously used
test split is not an independent replication. This experiment varies message
context only; it does not measure changes in candidate-pair coverage outside
the fixed 15 NM prediction radius.

The [per-run results](experiments/eda/graphsage_radius_study/runs.csv)
and [summary](experiments/eda/graphsage_radius_study/summary.csv) include
validation and test metrics, graph statistics, and timing.

The pair-only [summary](data/processed/graphsage_pair_only_ablation/summary.csv),
[epoch history](data/processed/graphsage_pair_only_ablation/pair_only_layers2_hidden64_history.csv),
and [best checkpoint](data/processed/graphsage_pair_only_ablation/pair_only_layers2_hidden64_best.pt)
are saved in a Git-ignored folder. The code is
[`pair_only_ablation.py`](src/gnn/pair_only_ablation.py); keep a separate
copy of the outputs if they need to be shared or retained.

## Step 4: Fair comparison and remaining work

The architecture and neighbor experiments above used the same training and
validation splits. The best validation AP among the runs shown is **0.6290**
for the two-layer, 64-dimension pair-only model. The best full-graph run had
AP **0.6034** with two layers and 128 dimensions.
These results are from one seed; the difference alone does not establish
which will perform better on new data.

The original five-epoch GraphSAGE model has already been evaluated on the
existing test session. Its test AP was **0.2435**, compared with **0.4387**
for the six-feature logistic-regression baseline on the same candidate pairs.
Their precision and recall used thresholds selected on validation data. The
new models have not been evaluated on that test session. Since the earlier
test results have already been examined, the session is not an untouched
test set for all subsequent research decisions.

The existing scalability benchmark should also be kept. For synthetic
snapshots with 1,000 aircraft, its average end-to-end time was **0.0364 s**
for sparse GraphSAGE and **0.5542 s** for exhaustive pair processing with
logistic regression. This benchmark used the original saved GraphSAGE
model; it does not measure the new checkpoints. It compares different
pipelines and candidate sets, and its result is not a real-world latency
guarantee.

The next comparison should fix a model and threshold using validation data,
then assess it on independent data. The surrounding-aircraft comparison in
Step 3 also needs more runs to check whether the result is consistent. The existing
[`test_comparison.csv`](data/processed/graphsage_tuning/test_comparison.csv)
and [`scaling_benchmark_summary.csv`](data/processed/graphsage_tuning/scaling_benchmark_summary.csv)
contain the earlier results.

## TFT 60-second onset-only evaluation: initial saved-window subset

The initial results in this section are superseded by the input-history-only
evaluation below. They are retained for transparency.

I evaluated the saved Week 9 TFT checkpoint using its previously saved
validation and test window scores. I matched each scored pair and window
end time to the existing 60-second future-conflict labels, without using the
TFT's original six-observation target as the evaluation label. No model was
retrained or rescored.

At the end of every included window, the pair is outside the joint proximity
region: it is **not simultaneously** at or below 5 NM horizontally and
1,000 ft vertically. A positive means entry is observed after the window end
and within 60 seconds, with at least one new aircraft position report.
A negative requires paired follow-up through the horizon with no gap over
30 seconds. Windows already inside, with unknown current separation, or
with incomplete negative follow-up are excluded rather than labeled
negative. These are first *observed* entries after the window end, not
continuous-time measurements; the existing labeler accepts a positive even
when an earlier tracking gap occurred. An unobserved earlier entry or a
brief entry between observations cannot be ruled out.

| Split | Saved TFT windows | Already inside | Incomplete follow-up | Included | Positives |
|---|---:|---:|---:|---:|---:|
| Validation | 403,376 | 3,135 | 2,451 | 397,790 | 1,324 |
| Test | 234,282 | 1,617 | 2,837 | 229,828 | 791 |

No saved windows had unknown current separation or lacked a matching label.
Each included window's outside status was checked against its actual
horizontal and vertical separation. A previously selected threshold
should not be assumed appropriate for this changed evaluation: the threshold
below was selected on these onset-only validation windows using the
project's 5:1 missed-positive-to-false-positive cost rule, then applied
unchanged to test.

| Split | Threshold | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.7763 | 0.7691 | 0.5187 | 0.8708 | 0.6501 | 0.4169 | 0.6699 |
| Test | 0.7763 | 0.7890 | 0.5250 | 0.8496 | 0.6490 | 0.6106 | 0.8306 |

Recall@K ranks eligible pairs within each snapshot and counts positive
pair-snapshot cases, not unique encounters. The test confusion counts are
672 true positives, 119 false negatives, 608 false positives, and 228,429
true negatives. The [metrics file](experiments/eda/tft_onset_evaluation/metrics.csv)
also includes AUROC, error rates, and results at a fixed 0.5 threshold. The
[metadata](experiments/eda/tft_onset_evaluation/metadata.json) records
exclusion counts, label settings, source hashes, and the threshold. Matched
per-window predictions are in `data/processed/tft_onset_evaluation/`,
which is Git-ignored.

**Limitations:** The saved TFT windows require 30 input observations and six
subsequent pair observations with no gap over 30 seconds; consequently this
is not an exhaustive evaluation of all windows eligible from past data
alone, and the future-observation requirement can bias the sample. The TFT
was trained to predict proximity in the next six observations, not the
60-second onset target used here, so its score is not necessarily calibrated
for this target. It used the existing test session, which has been examined
before. The full TFT evaluation includes pairs within 50 NM and is not the
same population as the 15 NM GraphSAGE evaluation; use the previously
documented shared-pair subset for a matched comparison. Repeat on new
sessions and input-only-selected windows before drawing broader conclusions.

Run `python -m src.evaluation.tft_onset_evaluation` to reproduce the report.
The script refuses to overwrite an existing report or per-window output.

## TFT 60-second onset-only evaluation: input-history selection

To remove the previous six-future-observation selection requirement, I
rebuilt eligible TFT input windows using **only the 30 pair observations at
or before each prediction time**, with no more than 30 seconds between
consecutive observations. I then joined each window to the existing
60-second onset labels. As above, currently inside pairs and pairs with
unknown labels are excluded; negative labels require sufficient follow-up.
The history selection itself does not require any future observations.

| Split | History windows | Already inside | Incomplete follow-up | Included | Positives |
|---|---:|---:|---:|---:|---:|
| Validation | 500,605 | 3,899 | 65,404 | 431,302 | 1,448 |
| Test | 291,391 | 2,052 | 39,068 | 250,271 | 850 |

These counts include no missing current-separation labels. Compared with the
initial saved-window subset, the input-history approach added 33,512
eligible validation windows and 20,443 eligible test windows. Their TFT
scores were computed with the saved Week 9 checkpoint. Existing scores were
reused for identical windows; 100 reconstructed windows per split were
rescored to check agreement, with maximum absolute error below 0.00001.

| Split | Threshold | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 0.7763 | 0.7840 | 0.5405 | 0.8750 | 0.6682 | 0.4033 | 0.6581 |
| Test | 0.7763 | 0.8011 | 0.5436 | 0.8588 | 0.6658 | 0.5918 | 0.8294 |

The threshold was selected on onset-only validation using the 5:1 cost rule
and then applied unchanged to test. Test counts are 730 true positives,
120 false negatives, 613 false positives, and 248,808 true negatives.
Recall@K is calculated per snapshot, counting repeated pair-snapshot cases.

The outcome remains an **observed** entry, not proof of continuous-time
first entry: positive labels can have earlier tracking gaps and observations
may miss brief entries. The saved model was trained on its original
six-observation target, not this 60-second onset target, and was not
retrained. Evaluation uses the previously examined validation and test
sessions, with TFT pairs within 50 NM; it is not directly comparable to a
GraphSAGE result on a different candidate set.

The [metrics](experiments/eda/tft_onset_history/metrics.csv) and
[metadata](experiments/eda/tft_onset_history/metadata.json) contain the
complete report, exclusions, score checks, and source hashes. Per-window
outputs are in `data/processed/tft_onset_history/` (Git-ignored). To
reproduce the evaluation, run
`python -m src.evaluation.tft_onset_history_evaluation`; it refuses to
overwrite existing outputs.

## Controlled runtime comparison: preliminary first run

The first run used the same 52,940 test pair-snapshot cases (850 positives)
across all three saved models, selected from the intersection of 15 NM
GraphSAGE candidates and eligible TFT history-only onset windows. There were
134 snapshots, with 152-173 usable aircraft per snapshot. Thresholds were
selected separately for each model on the common validation cases. The
60-second onset labels and their tracking-gap caveat are the same as above.
The existing TFT was not trained on this target; the saved five-epoch
GraphSAGE and logistic model were.

The measurement includes per-snapshot model scoring and model-specific
scaling/collation, but excludes raw feature and history preparation, graph
construction, model loading, and disk I/O. It is not end-to-end runtime or a
large-scale benchmark. One CPU thread was used, and the first snapshot was
used as an untimed warmup. Fresh predictions were checked against saved
scores. The previously examined test session is not an untouched test.

The [first-run results](experiments/eda/controlled_runtime/run_1.json) are
**preliminary, not a final runtime comparison**. The logistic checkpoint
required scikit-learn 1.9.1 while TFT's saved scalers were from 1.6.1.
TFT preprocessing emitted repeated feature-name warnings inside the timed
section, so its recorded time includes warning overhead.

The runner is `python -m src.evaluation.controlled_runtime --run 1`; it
requires the saved checkpoints and Git-ignored intermediate predictions,
and refuses to overwrite a run. Use the compatible scikit-learn version for
the logistic checkpoint; an incompatible checkpoint version raises an error.

### Second run: corrected feature names

The second run passed fitted feature names to the TFT scalers, avoiding the
repeated warnings in the timed section. On the common test cases:

| Model | Scoring time (s) | ms/snapshot | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.565 | 4.21 | 0.428 | 0.388 | 0.701 | 0.499 | 0.361 | 0.602 |
| GraphSAGE | 2.299 | 17.15 | 0.233 | 0.255 | 0.720 | 0.377 | 0.156 | 0.394 |
| TFT | 85.506 | 638.10 | 0.801 | 0.544 | 0.859 | 0.666 | 0.592 | 0.829 |

These are scoring times for all 134 snapshots, not end-to-end times. They
are a single measurement and should be repeated before judging stability.
The results do not prove how the models scale to larger traffic volumes.
The TFT scalers were still loaded across scikit-learn versions, an
unsupported operation: the fresh TFT scores differed from previously saved
scores by at most 0.00000635, with no changed threshold decisions on this
test set. This verification limits, but does not eliminate, the version
compatibility concern. See [run 2](experiments/eda/controlled_runtime/run_2.json)
for settings, score checks, and additional metrics. Do not combine run 1 and
run 2 for timing statistics because their preprocessing procedures differ.

### Third run: repeat of corrected procedure

The [third run](experiments/eda/controlled_runtime/run_3.json) repeated the
same procedure and produced identical reported predictive metrics. Scoring
times for runs 2 and 3 were respectively 0.565 and 0.575 seconds for logistic
regression, 2.299 and 2.363 seconds for GraphSAGE, and 85.506 and 82.995
seconds for TFT. Two runs give only a limited view of timing variability;
the same cross-version TFT caveat remains.

### Three corrected scoring repetitions

Runs 2, 3, and [4](experiments/eda/controlled_runtime/run_4.json) used the
same procedure and model checkpoints. Mean and sample standard deviation of
total scoring time across these three runs:

| Model | Seconds (mean +/- SD) | Mean ms/snapshot | AP | F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 0.561 +/- 0.015 | 4.19 | 0.428 | 0.499 |
| GraphSAGE | 2.317 +/- 0.039 | 17.29 | 0.233 | 0.377 |
| TFT | 85.467 +/- 2.452 | 637.81 | 0.801 | 0.666 |

These are repeated measurements on the same session, not independent test
datasets. They do not include graph construction or the history needed by
TFT, nor do they include candidate discovery; the shared cases were selected
retrospectively using available labels and input histories. The cross-version
TFT scaler warning, original TFT training target, observation gaps, and prior
test-set use remain limitations.

### Fourth corrected repetition

[Run 5](experiments/eda/controlled_runtime/run_5.json) was a fourth corrected
repetition. Across runs 2-5, scoring time (mean +/- sample SD) was
0.567 +/- 0.017 seconds for logistic regression, 2.332 +/- 0.043 seconds for
GraphSAGE, and 85.931 +/- 2.207 seconds for TFT. Predictive metrics and all
the above limitations are unchanged.

### Five corrected repetitions

[Run 6](experiments/eda/controlled_runtime/run_6.json) added a fifth
corrected repetition. Across runs 2-6:

| Model | Scoring seconds (mean +/- sample SD) | Mean ms/snapshot | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.565 +/- 0.015 | 4.21 | 0.428 | 0.388 | 0.701 | 0.499 | 0.361 | 0.602 |
| GraphSAGE | 2.345 +/- 0.048 | 17.50 | 0.233 | 0.255 | 0.720 | 0.377 | 0.156 | 0.394 |
| TFT | 86.289 +/- 2.072 | 643.95 | 0.801 | 0.544 | 0.859 | 0.666 | 0.592 | 0.829 |

These are repeated scoring runs on one previously examined test session,
not end-to-end timings or a scalability study. The TFT cross-version
scaler warning and all other limitations above still apply.

## Better-trained GraphSAGE vs TFT on shared onset cases

The existing five-seed ablation checkpoints were scored without retraining
on the same 60-second onset cases used for the cross-model scoring
comparison. This intersection contains 52,940 test pair-snapshot cases
(850 positives) across 134 snapshots, and 85,523 validation cases (1,448
positives). Each model's decision threshold was selected on those shared
validation cases using the existing 5:1 cost rule, then applied to test.
All five seeds were included for each GraphSAGE variant; no seed was selected
using test performance. Before restricting to the shared cases, each
checkpoint reproduced its previously saved full-split AP within 0.000001.

| Test model | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| Full-neighbor GraphSAGE | 0.6291 +/- 0.0170 | 0.4449 +/- 0.0272 | 0.7981 +/- 0.0297 | 0.5705 +/- 0.0184 | 0.4614 +/- 0.0115 | 0.7320 +/- 0.0137 |
| No message passing | 0.6387 +/- 0.0199 | 0.4366 +/- 0.0248 | 0.8504 +/- 0.0367 | 0.5761 +/- 0.0179 | 0.4664 +/- 0.0132 | 0.7536 +/- 0.0172 |
| Pair-only GraphSAGE | 0.6270 +/- 0.0269 | 0.4717 +/- 0.0289 | 0.8238 +/- 0.0245 | 0.5991 +/- 0.0205 | 0.4889 +/- 0.0165 | 0.7666 +/- 0.0165 |
| Existing TFT | 0.8011 | 0.5436 | 0.8588 | 0.6658 | 0.5918 | 0.8294 |

GraphSAGE values are mean +/- sample standard deviation across seeds; TFT
uses one existing checkpoint, not five runs. Better-trained full-neighbor
GraphSAGE is closer to TFT than the original five-epoch checkpoint (AP
0.2332 on these cases), but TFT still has higher AP and F1 in this
comparison. The different GraphSAGE variants are exploratory rather than a
test-selected winner.

The models share evaluation cases and targets, but TFT was trained on its
original six-observation target rather than 60-second onset and uses a
30-observation history. The test session was previously examined; seed
variation is not uncertainty across independent sessions. Positive tracking
gaps also limit certainty about continuous-time onset. These are proximity
labels, not confirmed collisions.

See [per-run results](experiments/eda/graphsage_tft_shared_onset/runs.csv),
[summary](experiments/eda/graphsage_tft_shared_onset/summary.csv), and
[metadata](experiments/eda/graphsage_tft_shared_onset/metadata.json).
Reproduce with `python -m src.evaluation.graphsage_tft_shared_onset`; the
script refuses to overwrite results and requires the saved checkpoints and
Git-ignored input artifacts.

## GraphSAGE with past pair history: initial run

This exploratory model retains the 15 NM spatial message graph and adds a
GRU encoder for each target pair's 30 past/current observations of the six
pair features. Its classifier combines the history encoding, current pair
features, and current aircraft embeddings. It does not connect graphs across
time, and relative pair features are not used in message passing. Input
windows use no future observations and break at gaps over 30 seconds; like
the existing TFT inputs they do not explicitly encode elapsed time.

Seed 42 was trained on 420,729 eligible training cases (7,627 positive)
against the observed 60-second onset label. Training stopped after 23 epochs
with five epochs of no validation AP improvement; epoch 18 was best.
Training plus per-epoch validation took about 959 seconds, excluding data
preparation and final test scoring. The best validation checkpoint and 5:1
validation-selected threshold were then used on the same 52,940 test cases
as the prior comparison.

| Test model | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| Current-snapshot GraphSAGE, seed 42 | 0.6552 | 0.4710 | 0.7741 | 0.5857 | 0.4718 | 0.7412 |
| GraphSAGE + history, seed 42 | 0.7119 | 0.4810 | 0.8765 | 0.6211 | 0.5247 | 0.7941 |
| Existing TFT checkpoint | 0.8011 | 0.5436 | 0.8588 | 0.6658 | 0.5918 | 0.8294 |

This history-aware model is closer to TFT on AP than the seed-matched
snapshot model, but still behind. It is one training run, not a multi-seed
finding. The history model was trained only on cases with 30-observation
histories; the existing snapshot baseline was trained on a broader set of
15 NM cases. The classifier architecture and training sets therefore also
differ, so this is not an isolated causal measurement of adding history.
TFT's training target differs, the test session was previously examined,
and observation gaps limit onset certainty.

The [metrics](experiments/eda/graphsage_temporal_history/seed42_metrics.json)
and [epoch history](experiments/eda/graphsage_temporal_history/seed42_history.csv)
record the run. Checkpoints are in the Git-ignored
`data/processed/graphsage_temporal_history/` folder. Run
`python -m src.gnn.temporal_history_study`; if interrupted after a completed
epoch, resume with `--resume`. The command checks input fingerprints and
refuses to overwrite a completed result.

## Relative features in GraphSAGE messages: initial run

The edge-history variant retains the history model and adds a learned
contribution from each neighbor relationship to the mean aggregation at
both GraphSAGE layers. Those messages use current lateral and vertical
separation, closing speed, track difference, log time to horizontal CPA,
and the CPA-availability flag. They are calculated for each directed
message edge from current float32 node states and scaled using the existing
training-only pair statistics. The original pair classifier still receives
the target pair's features and its 30-observation history.

For seed 42, shared model weights and random-generator state start identically
to the history-only run; the new message projections start at zero. Both
models use the same training cases, optimizer, training limit, early
stopping, validation cases and threshold-selection rule. The edge-history
run stopped after 25 epochs and selected epoch 20 by validation AP.
Training plus per-epoch validation took about 781 seconds, excluding data
preparation and final test scoring; machine load varied, so this is not a
controlled training-time comparison.

| Test model | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| GraphSAGE + history | 0.7119 | 0.4810 | 0.8765 | 0.6211 | 0.5247 | 0.7941 |
| GraphSAGE + history + edge messages | 0.7141 | 0.4776 | 0.8659 | 0.6156 | 0.5376 | 0.8012 |
| Existing TFT checkpoint | 0.8011 | 0.5436 | 0.8588 | 0.6658 | 0.5918 | 0.8294 |

These are single-seed results on the previously examined test session.
The edge-message variant has a small AP and Recall@5/10 increase but lower
F1 in this run. This does not establish a reliable benefit from edge features;
repeat across seeds and independent sessions. TFT's training target remains
different and observation gaps still limit onset certainty.

The [metrics](experiments/eda/graphsage_edge_history/seed42_metrics.json)
and [epoch history](experiments/eda/graphsage_edge_history/seed42_history.csv)
record the run; checkpoints are in the Git-ignored
`data/processed/graphsage_edge_history/` folder. Use
`python -m src.gnn.edge_history_study` and `--resume` after interruption.

## Repeating history models across seeds

The next history-only run, [seed 43](experiments/eda/graphsage_temporal_history/seed43_metrics.json),
used the same 420,729 training cases and shared evaluation cases as seed 42.
It selected epoch 26 using validation AP and reached the 30-epoch limit.
On the shared test cases, AP was 0.7406 and F1 was 0.6704 (seed 42: AP
0.7119, F1 0.6211). TFT AP and F1 were 0.8011 and 0.6658 respectively.
At that point, only two history-only seeds and one edge-history seed had
been completed.

The training scripts now accept `--seed`, with separate checkpoint files per
seed; use `--seed 43 --resume` to resume that seed after a completed epoch.
Only seed selection and output names were changed after the seed-42 runs;
the model and training procedure are unchanged. The previously examined test
session and the other limitations above still apply.

The matching [edge-history seed 43](experiments/eda/graphsage_edge_history/seed43_metrics.json)
selected epoch 25 on validation and reached the 30-epoch limit. Its shared
test AP was 0.7170 and F1 was 0.6686, compared with 0.7406 and 0.6704 for
history-only at the same seed. Two matched seeds were complete; the direction
of the AP difference changes between seeds, so the edge-message benefit is
not yet established.

[History-only seed 44](experiments/eda/graphsage_temporal_history/seed44_metrics.json)
also reached 30 epochs, with its best validation AP at epoch 30. Its shared
test AP was 0.7267 and F1 was 0.6448. Three history-only seeds and two
edge-history seeds were complete at that point.

The matching [edge-history seed 44](experiments/eda/graphsage_edge_history/seed44_metrics.json)
selected epoch 30 and reached the 30-epoch limit. Its shared test AP was
0.7083 and F1 was 0.6539. For the three matched seeds 42–44, mean test AP
was 0.7264 +/- 0.0144 for history-only and 0.7131 +/- 0.0045 for edge-history
(sample standard deviation). These are preliminary results on the previously
examined test session; seeds 45 and 46 remained outstanding at that point.

[History-only seed 45](experiments/eda/graphsage_temporal_history/seed45_metrics.json)
selected epoch 26 and reached the 30-epoch limit. Its shared test AP was
0.7321 and F1 was 0.6361. The four history-only seeds completed so far have
mean test AP 0.7278 +/- 0.0121 (sample standard deviation) at that point.

The remaining runs are [edge-history seed 45](experiments/eda/graphsage_edge_history/seed45_metrics.json),
[history-only seed 46](experiments/eda/graphsage_temporal_history/seed46_metrics.json),
and [edge-history seed 46](experiments/eda/graphsage_edge_history/seed46_metrics.json).
The five matched seeds 42-46 give the following test results, expressed as
mean +/- sample standard deviation:

| Test model | AP | Precision | Recall | F1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| GraphSAGE + history | 0.7316 +/- 0.0134 | 0.5033 +/- 0.0340 | 0.8732 +/- 0.0220 | 0.6376 +/- 0.0217 | 0.5421 +/- 0.0118 | 0.8101 +/- 0.0113 |
| GraphSAGE + history + edge messages | 0.7131 +/- 0.0040 | 0.5276 +/- 0.0326 | 0.8445 +/- 0.0332 | 0.6484 +/- 0.0197 | 0.5296 +/- 0.0101 | 0.8059 +/- 0.0140 |
| Existing TFT checkpoint (single run) | 0.8011 | 0.5436 | 0.8588 | 0.6658 | 0.5918 | 0.8294 |

History-only AP was higher in four of the five matched seeds; edge messages
did not consistently improve AP. F1 and precision were higher on average
with edge messages, while recall was lower. Both GraphSAGE variants remained
below the single TFT checkpoint on mean AP. This is exploratory: the test
session has been examined repeatedly, the TFT was trained on a different
target, and seed variation does not establish performance on independent
sessions. End-to-end and traffic-scale runtime were not measured in that
five-seed comparison.

## History-aware runtime comparison: real session

Five repetitions compare the saved logistic regression, history-only
GraphSAGE seed 42, and TFT on the same 52,940 previously examined test
cases from 134 snapshots. The timing starts with raw session observations
already in memory and includes cleaning, pair-feature construction, history
preparation where required, graph construction for GraphSAGE, and scoring.
It excludes file I/O, model loading, warmup, validation threshold selection,
and selection of the shared cases using retrospective labels.

History-aware models rebuild 30-observation windows from all 163 available
session snapshots up to the last scoring snapshot; logistic regression
builds current observations for the 134 scoring snapshots only. All use the
existing 50 NM pair-observation generator, including exhaustive pair
construction, so this is not an optimized sparse-history pipeline or a
measurement of incremental online latency. The same saved evaluation keys
are used for all models, and model order rotates between repetitions.

| Model | Total seconds, mean +/- sample SD | AP | F1 |
|---|---:|---:|---:|
| Logistic regression | 5.37 +/- 0.52 | 0.4278 | 0.4992 |
| History GraphSAGE, seed 42 | 11.16 +/- 0.39 | 0.7119 | 0.6211 |
| TFT, single checkpoint | 43.95 +/- 3.73 | 0.8011 | 0.6658 |

These are totals for the session, not a per-snapshot real-time guarantee.
Scikit-learn and Torch were limited to one CPU thread. Logistic and TFT
scores were checked against saved predictions; GraphSAGE AP was checked
against its saved report. The TFT scaler was loaded across scikit-learn
versions, an unsupported operation, despite the score check. TFT's training
target differs, observation gaps limit onset certainty, and the test session
has already been examined. The result does not establish a sparse-graph
advantage or generalize runtime to other machines or traffic.

The individual reports are under
[history_runtime](experiments/eda/history_runtime/). Run
`python -m src.evaluation.history_runtime --run 1` with a unique run number
and a scikit-learn version compatible with the logistic checkpoint. Existing
reports are not overwritten.

### Synthetic traffic scaling

The same three saved models were also timed on synthetic traffic with 100,
250, 500, and 1,000 aircraft, using the same outside-proximity 15 NM
candidates for each model at each size. Each synthetic input contains one
current snapshot and 29 preceding one-second snapshots with constant-velocity,
straight-line motion. The synthetic population has no onset labels, so this
experiment measures runtime, not predictive accuracy.

| Aircraft | 15 NM graph edges | Scored pairs | Logistic seconds | History GraphSAGE seconds | TFT seconds |
|---:|---:|---:|---:|---:|---:|
| 100 | 65 | 64 | 0.033 +/- 0.002 | 0.679 +/- 0.035 | 0.787 +/- 0.102 |
| 250 | 376 | 373 | 0.158 +/- 0.102 | 1.712 +/- 1.254 | 2.625 +/- 2.088 |
| 500 | 1,337 | 1,325 | 0.144 +/- 0.087 | 2.371 +/- 0.607 | 3.020 +/- 0.078 |
| 1,000 | 5,418 | 5,349 | 0.271 +/- 0.004 | 6.342 +/- 0.164 | 10.061 +/- 0.097 |

Times are mean +/- sample standard deviation over three repetitions on one
CPU thread; the 250-aircraft measurements were especially variable. Each
timed history-aware pipeline rebuilds 30 frames of 50 NM pair observations
from scratch; logistic regression builds only the current frame. The timing
includes GraphSAGE graph construction but excludes input generation, initial
shared candidate selection, model loading, and warmup. This is not a
streaming-latency measurement. Synthetic traffic is not a substitute for
testing larger real sessions, and because all models use the existing
exhaustive pair generator, these results do not isolate the effect of sparse
graph construction. TFT scaler compatibility and the training-target
caveats above still apply.

The individual measurements and settings are in
[synthetic_scaling.json](experiments/eda/history_runtime/synthetic_scaling.json).
Run `python -m src.evaluation.history_runtime_scaling` with a scikit-learn
version compatible with the logistic checkpoint. It refuses to overwrite an
existing report.

The tracked NTSB accident-data CSV and JSON contain text redactions requested
by the project owner. They are not byte-identical to the original source.
