# A Method for Selecting and Maintaining a Shared Data Representation in Educational Analytics

Reproducibility materials for the article by Denis S. Vedenskiy and Sergey A. Slastnikov, HSE University.

The study compares separate and shared aggregate representations on MoocRadar, ALPACAS, and the Moodle Student Interaction Dataset. It measures storage, construction, query response, and update costs, with additional experiments on representation selection, scaling, and selective maintenance.

## Getting started

The published measurements are included in [measurements/](measurements/). To reproduce the tables, open [experiment.ipynb](experiment.ipynb) from the repository root and select **Run All**. The default configuration needs no database, credentials, or source datasets.

```sh
conda env create -f environment.yml
conda activate educational-analytics
jupyter lab experiment.ipynb
```

The environment file targets the Windows Python 3.11 setup used in the study, including a platform-specific PyArrow build. On other platforms, use compatible builds of the packages in `requirements.txt` and install `requirements-notebooks.txt`.

### What the notebook reproduces

With `RESULTS = Path('measurements')`, the notebook verifies the SHA-256 checksums in [release.json](measurements/release.json) and recomputes paired means, confidence intervals, storage comparisons, and catalog sensitivity from the recorded trials. It reads the input checks and quality intervals from aggregate reports. Recomputing those reports requires the original datasets.

Additional sections replay the MoocRadar experiments on response-time budgets and correction rates. To analyze just these measurements from the repository root:

```python
from experiments.selection_budgets import analyze_budgets
from experiments.correction_rates import summarize as summarize_rates

budgets = analyze_budgets("measurements/budgets")
rates = summarize_rates("measurements/correction_rates")
```

The budget analysis returns counts for fixed limits, validation splits and continuous intervals. The correction analysis returns policy means and paired comparisons of selective processing (S) with batch bounds (BB). The notebook reads counts of decisions certified before retrieval from `measurements/correction_rates/checks.json`.

The files in `measurements/` contain trial timings, settings, and aggregate results. They contain no student event records, individual labels, or individual predictions. The notebook leaves these files unchanged.

### Run from the sources

Use ClickHouse 25.3.2.39, either locally or with the included `compose.yaml`. Set `RESULTS = None` in the same notebook. Use `MODE = 'smoke'` for a short systems check or `MODE = 'measure'` for the complete analysis. A full run also verifies input matrices directly in ClickHouse and computes held-out quality intervals. If calibration selects the published MoocRadar configurations, the notebook measures a separate paired comparison against column projection. Use the same computer and a quiet server for all timed comparisons.

Set `RESULTS` to an existing local run directory to validate that run with its original code and prepared inputs.

Download the MoocRadar source files and the Moodle ZIP from the links below before preparing the data. ALPACAS is downloaded by its preparation function. Git ignores local inputs, prepared data, credentials, and new runs under `outputs/`.

The notebook imports the Python functions directly. To run the main campaign and the additional experiments from Python after preparing the datasets:

```python
from experiments.run import run_experiment
from experiments.selection_budgets import measure_budgets
from experiments.correction_rates import run as measure_rates
from experiments import adaptive, smaller_side, routing, objectives, resident

if __name__ == "__main__":
    results = run_experiment(mode="measure", connection_file=".env")
    measure_budgets(results / "budgets", connection_file=".env")
    measure_rates(results / "correction_rates", connection_file=".env", reference="measurements")
    adaptive.run(results / "adaptive", "local_data/moodle.zip", connection_file=".env")
    adaptive.publish(results / "adaptive_publication", "local_data/moodle.zip", connection_file=".env")
    smaller_side.run(results / "smaller_side", "local_data/moodle.zip", connection_file=".env")
    routing.run(results / "routing", "local_data/moodle.zip", connection_file=".env")
    objectives.run(results / "objectives", "local_data/moodle.zip", connection_file=".env")
    objectives.run(results / "single_pass", "local_data/moodle.zip", connection_file=".env", single_pass=True)
    resident.run(results / "resident", "local_data/moodle.zip", connection_file=".env")
```

`run_experiment` runs each measurement stage in a fresh worker process to isolate it from the notebook kernel. Preparation and analysis execute in the calling Python process. The function returns a `Path` to the completed results and raises an exception on failure.

The notebook runs the sensitivity and adaptive detail experiments at the end of a new full run. Budget measurements recalibrate the catalog. Correction measurements use the fixed models in `measurements/selection/overlay.json` so only the workload changes. Smoke runs skip these additional measurements. Existing runs are replayed only for the measurements present.

To run only these two experiments after preparing MoocRadar, use the same imports and a new output directory for each. The correction experiment uses the published model parameters by default.

```python
measure_budgets("outputs/budgets", connection_file=".env")
measure_rates("outputs/correction_rates", connection_file=".env")
```

Pass those paths to `analyze_budgets` and `summarize_rates` to inspect the new measurements. Each experiment keeps the raw timings, including warm-ups. The summaries exclude warm-ups.

Start ClickHouse before the experiment. To use the bundled service, create `.env` from `.env.example`, set its password, and run `docker compose up -d`.

The main campaign alone is available through a command-line entry point:

```sh
python run_experiments.py measure --connection-file .env --out outputs/campaign
```

Use `smoke` instead of `measure` for a short execution check. Run one experiment at a time, with a fresh output directory. Each run fits its own models, selects representations on calibration data, and evaluates them on held-out data. Raw paired timings, input hashes, environment details, and correctness checks are saved alongside the summaries. The primary statistic is the arithmetic mean, with paired moving-block bootstrap confidence intervals. The declared warm-up rounds are excluded from estimates; all completed measurement pairs are retained.

## Code

`adapters/` reconstructs task inputs, `scripts/` prepares public datasets, and `experiments/` implements selection, measurement, maintenance, and statistical analysis. Source fingerprints, observation windows, and preparation settings are in `configs/`. Measurement settings are in `experiments/protocol.json`.

Run `python -m unittest discover -s tests -v` to check identity constraints, half-open windows, window shifts, aggregate reconstruction, and correction bounds. These tests require no database or downloaded data. Selective maintenance supports binary-value replacements on existing events with fixed keys, timestamps, and event counts. Other changes require full reconstruction.

## Reported results

Percentage reductions for the shared representation relative to separate storage of the same selected task inputs:

| Dataset | Prepared storage | Mean answer time | Mean construction time | Mean update time |
|---|---:|---:|---:|---:|
| MoocRadar | 47.9% | 38.7% | 61.3% | 58.0% |
| ALPACAS | 49.1% | 30.4% | 49.7% | 44.3% |
| Moodle | 36.5% | 31.4% | 48.5% | 42.6% |

Under the original requirements, joint enumeration selected the same configuration as independent selection followed by union and took 42.0% longer. At replication factor 50, the maintenance comparison did not establish a response-time benefit of the adaptive policy over batch processing.

On ALPACAS, merging identical tables yields the same physical layout as the shared representation. On Moodle, two 28-day counts supply one 56-day total. On MoocRadar, keeping separate monitoring totals but sharing columns is an intermediate layout. The shared representation used 23.4% fewer bytes than this layout. Within their paired comparison the mean batch response, construction and update times were 7.8%, 41.1% and 37.9% lower, respectively. Timing intervals are conditional on the measured workloads and host.

### MoocRadar sensitivity

**Response-time budgets.** Across five calibrations, 400 quality settings and 11 time limits, joint selection found a feasible pair in 17,241 of 22,000 settings. Independent selection followed by union met the limit in 17,102, with the same pair in every such case. The extra 139 cases were sensitive to timing variation. In a separate check, four pairs of timing rounds determined the limit and the plan. The held-out pair confirmed 60 of the 1,635 apparent advantages across the five splits. These settings and splits overlap.

**Correction rates.** Each of three journals per rate covers the same 235 requests. Before retrieving previous outcomes, the bounds certified both the class and the top-five ranking for 705 of 705 requests at a 0.1% replacement probability and 663 of 705 at 20%. They certified all 705 rankings at every rate. A replacement can leave the binary outcome unchanged.

At 50-fold replication, selective retrieval (S) under the decision-only contract took 498.8 ms versus 461.5 ms for bounds followed by batch retrieval (BB) at 5% replacement probability. At 20%, S took 668.0 ms versus 738.3 ms for BB, a 9.5% reduction (paired 95% interval: 8.4% to 10.7%). The reduction varied by journal: -6.9%, 15.7% and 19.5%. These intervals condition on the three fixed journals. Including work after the response, S took 1,171.4 ms versus 738.3 ms at 20%. Total time excludes saving the new version.

## Adaptive detail

The final notebook sections replay the snapshot experiments on MoocRadar and Moodle. Each layout returns exact parent counts. A candidate split adds the group key, boundary event ID and first-half success count. The policy ranks splits by expected prior values saved, assuming independent replacement at 5%. The budget is a fraction of encoded parent bytes, not a limit on compressed table size. The alternatives include largest groups, largest mixed groups, daily bins and a direct-address bit vector. The Moodle flag identifies a submitted attempt, not a passing grade.

The 18-layout sweep and the publication series use journal-side lookup (J): unresolved groups retrieve old values for the named events. The smaller-side comparison (Min) adds group membership to the common history table. In a mixed group with `n` events and `m` replacements, Min retrieves the old values of the named events if `2*m <= n`, otherwise the values of the unchanged events. Homogeneous groups, empty journals and complete replacements require no history. Membership is fixed. Replacement values may be the same as the previous values.

At a 10% encoded budget, the eight plans share the same 60 journals. Parent stores unsplit counts. Mixed splits the largest nonuniform groups. Gain ranks splits by expected reads saved for the chosen rule. Fixed uses the J splits but reads the smaller side. The bitmap stores individual bits. The table shows the total number of old values returned over three journals at a 20% replacement probability.

| Dataset | Replacements | Parent J | Gain J | Parent Min | Mixed Min | Fixed Min | Gain Min |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MoocRadar | Independent | 3,933 | 3,164 | 3,784 | 3,319 | 3,011 | 3,015 |
| MoocRadar | Clustered | 3,654 | 2,911 | 2,943 | 2,474 | 2,273 | 2,264 |
| Moodle | Independent | 21,788 | 20,559 | 21,719 | 21,627 | 20,472 | 20,472 |
| Moodle | Clustered | 16,433 | 15,355 | 14,825 | 14,536 | 13,744 | 13,744 |

With clustered replacements on Moodle, Gain J retrieved 3.6% more values than Parent Min. Using Min throughout, Gain returned fewer values than Parent and Mixed in all 20 conditions. Against Parent Min, none of the 20 pointwise 95% timing intervals showed a speedup and eight showed a slowdown. The query for unchanged rows can add a scan. Logical reads, engine rows, queries and response time are reported separately. The bitmap was fastest in this comparison and exceeds the 10% budget. Timings are paired only within each series.

To replay only these results without a database:

```python
from experiments import adaptive, smaller_side

results = adaptive.summarize()
publication = adaptive.publication_summary()
lookup = smaller_side.summarize()
```

For fresh timings, prepare the MoocRadar history and supply the original Moodle ZIP. Each function creates a new directory and uses a temporary database on the local server. Run them sequentially:

```python
adaptive.run("outputs/adaptive", "local_data/moodle.zip", connection_file=".env")
adaptive.publish("outputs/adaptive_publication", "local_data/moodle.zip", connection_file=".env")
smaller_side.run("outputs/smaller_side", "local_data/moodle.zip", connection_file=".env")
```

The main measurements cover snapshot construction, active part bytes, count response and in-memory state completion. Publication includes an atomic table exchange and synchronous retirement of the old table. The decision audit uses the fixed MoocRadar models and is outside the timers. In each output directory, `design.json` describes inputs and schedules, `timings.jsonl` contains raw rounds, and `run_complete.json` records integrity and completion. The decision checks are in `adaptive/decisions.json`.

## Response-only calibration (Tables S28 and S29)

The optional record for a group stores either a split or a 64-bit outcome mask. Both require 12 encoded bytes including the tagged group key. A mask is eligible only when all event IDs in the group have distinct residues modulo 64. Membership is fixed. A changed membership, repeated event ID, non-binary update or stale source version requires separate handling. The layout builder accepts 31-bit group IDs and 32-bit event IDs. The full plans use compact nonnegative group keys as in the two measured windows.

The comparison uses four candidates under a 10% encoded budget: Parent, Split, Mask and Hybrid. Candidate records are ranked for smaller-side retrieval at a planning rate of 5%. The second stage chooses one layout per dataset and one response plan per batch size range from calibration timings. Plans: journal-side lookup (j), smaller-side lookup (min), full-window retrieval and recomputation (array), and a grouped database scan of unchanged rows with client-side addition of the new values (sql). The global bitmap is a reference outside the budget.

Each of three calibration sessions uses 20 measured rounds. Each of four test sessions uses 36. A round pairs variants on each of six workloads: 1, 4, 64 or 512 uniformly sampled rows, independent 20% replacements and clustered 20% replacements. All tests reuse fixed source windows, with distinct calibration and test journal seeds. The test mix weights the six workloads equally. Response includes dispatch and calculation of all parent totals. Completion includes refreshing the in-memory layout. Neither includes publication. The additional warm-up after a checkpoint interruption on MoocRadar is recorded separately in `rewarm.jsonl`. No measured rows were discarded.

Both calibrations chose masks for the layout and selective lookup only for single replacements. For the other five workloads the rule used Array on MoocRadar and SQL on Moodle. Against the best fixed plan, mean response time fell from 3.882 to 3.855 ms on MoocRadar (0.7%, paired 95% interval -0.2% to 1.6%) and from 5.489 to 5.454 ms on Moodle (0.6%, -0.1% to 1.4%). Neither interval excludes zero. Mean time through the in-memory refresh fell from 6.600 to 6.206 ms and from 8.142 to 7.800 ms, respectively. Relative to plan selection using Parent alone, refresh-inclusive time improved on MoocRadar but worsened on Moodle. All 1,728 test journals passed the answer and state checks for all 12 variants.

```python
from experiments import routing, routing_results

report = routing_results.summarize("measurements/routing")
```

For new measurements with the same input files:

```python
routing.run("outputs/routing", "local_data/moodle.zip", connection_file=".env")
report = routing_results.summarize("outputs/routing")
```

The analysis reconstructs all choices from calibration rows and checks every test plan against the saved rule. It reports paired timing intervals conditional on that rule. A new calibration can legitimately choose another plan.

## Calibration for each timing objective

Run the notebook with the included measurements to display Tables 9–13 and Table S33 directly and inspect the underlying comparisons.

| Article and supplementary material | Input directory under `measurements/` | Analysis module in `experiments/` |
| --- | --- | --- |
| Table 9: correction rates | `correction_rates/` | `correction_rates` |
| Table 10: smaller-side retrieval | `smaller_side/` | `smaller_side` |
| Table 11 and Tables S30–S33: fixed and adaptive plans | `objectives/` | `objective_results` |
| Table 12 and Table S34: single-pass Parent control | `single_pass/` | `objective_results` |
| Tables S35–S38: paired timers, workload mix and calibration cost | `objectives/`, `single_pass/` | `tradeoffs`, `objective_results` |
| Table 13 and Tables S39–S42: resident state at each scale | `resident/` | `resident`, `scale_results` |

```python
from experiments import objective_results

study = objective_results.summarize("measurements/objectives")
```

The two objectives are time to corrected counts (`answer`) and time through the in-memory refresh (`total`). Both exclude publication. This series reuses the windows and journal seeds of `routing/` but measures all 16 layout–plan pairs on each calibration journal. The two series are analyzed separately. Only the answer timings for a given full scan are pooled across layouts in calibration. For each dataset and objective, the static policy chooses one plan and the adaptive policy chooses a plan per size bin. Both use a single layout per window, either Parent or the best of Split, Mask and Hybrid for that policy on the calibration journals.

`choices` contains the frozen layouts and plans. `means` reports milliseconds per journal, including the equal mixture of the six workloads. `contrasts` reports reductions relative to the named baseline with paired 95% block bootstrap intervals. The comparisons within Split, Mask and Hybrid hold storage fixed. A positive reduction favors the variant. If `same_execution` is true, the policies perform equivalent retrieval at the measured endpoint apart from dispatch. The test timings never determine the choice of plan.

When both policies used Mask and were calibrated for total time, switching plans reduced mean time by 6.7% on MoocRadar (95% interval 5.7% to 7.8%) and 17.6% on Moodle (15.0% to 20.9%). With adaptive plans, allowing detail instead of Parent reduced total time by 3.0% on MoocRadar and 0.5% on Moodle. The interval for the latter includes zero. The notebook also recomputes the comparison with detail after omitting each test session in turn.

For a new paired run with prepared inputs, use `objectives.run("outputs/objectives", "local_data/moodle.zip", connection_file=".env")` and pass that directory to `objective_results.summarize`. The two datasets each contribute 360 calibration and 864 test journals. The analysis verifies all 39,228 measured trials including 60 builds and excludes warm-ups.

### Latency and sensitivity to slow observations

The supplementary material accompanying the article reports the full protocol, frozen plans, per-workload estimates and sensitivity checks. The notebook uses `study["latency"]` to reproduce Table S33 from the paired test journals. No additional database run is needed.

On Moodle the mean response time reduction was 4.8% with all 864 pairs. Two pairs accounted for 85.2% of the summed difference. Omitting both observations in any pair with a time above 100 ms reduced the estimate to 0.7%. Neither the median nor the 95th percentile improved. Applying the same check separately to time through the refresh removed two different pairs and changed the reduction from 17.6% to 15.3%. The primary results keep all pairs.

## Single-pass control and workload sensitivity

The reference scans read the prepared snapshot after producing the corrected counts. For Parent alone, the history and replacement journal also determine the group sizes. In the control, Array and SQL use this information to serialize the new Parent state without fetching the previous one. The SQL plan adds replacement counts and sums even for groups with no unchanged events. The other layouts retain their original refresh paths. Only detailed layouts pool scan response times in this calibration.

The control reuses the windows, trial order and 1,728 test journals, with a separate calibration. Each series has 39,228 measured trials. Compare policies **within** a series. Do not pool the series or subtract times from policies optimized for different objectives.

| Total time per batch, equal mix | Adaptive Parent | Adaptive Mask | Mask vs. Parent | Adaptive vs. fixed Mask |
|---|---:|---:|---:|---:|
| MoocRadar | 4.005 ms | 5.796 ms | 44.7% longer | 6.6% shorter |
| Moodle | 5.601 ms | 6.947 ms | 24.0% longer | 15.3% shorter |

With one replacement per batch, adaptive Mask took 6.4% less time on MoocRadar and 9.0% less on Moodle than adaptive Parent. Parent finished sooner for each of the other five workloads. With this mix, the extra calibration time for all four layouts was not recovered. Both policies can use the same calibration grid.

```python
from experiments import objective_results, tradeoffs

control = objective_results.summarize("measurements/single_pass")
reference = tradeoffs.summarize("measurements/objectives")
paired = tradeoffs.summarize("measurements/single_pass")
```

`control["contrasts"]` contains per-workload and overall estimates. In `paired["comparisons"]`, the objective selects a policy and the endpoint selects a timer from that same execution. The subsets keep the calibrated plans fixed and average the corresponding workloads within each paired round. `paired["calibration"]` compares the time spent measuring all 16 combinations with the four Parent plans alone. It excludes builds, warm-ups, logging and verification. Each estimate assumes the same workload mix without refitting. The notebook reports a break-even point only when the interval for the saving is positive.

## Scaling with resident state

The counts-only and mask layouts both keep their group counts in memory. At each scale, calibration chooses one layout for the window and one execution plan per batch size range. The test compares the frozen policy with a full scan and a selective lookup using counts alone. A separate comparison holds the lookup strategy fixed and changes only the layout.

```python
from experiments import scale_results

scaling = scale_results.summarize("measurements/resident")
```

`scaling["choices"]` records the layout and plans for each dataset and replication factor. `scaling["means"]` reports response and completion times in milliseconds. Use `scaling["comparisons"]` to inspect the paired reductions and 95% intervals by workload. The mix weights all six workloads equally. Replication increases the number of records without introducing new learners.

Table 13 uses the six-workload mixture and total update time. Both baselines hold the same group boundaries and counts in memory. Scan fetches the ordered outcome column; lookup reads corrected outcomes only in unresolved groups. The selected policy is timed separately. The following times are means in milliseconds.

| Dataset | Events | Scan | Lookup | Selected | Reduction vs. scan |
|---|---:|---:|---:|---:|---:|
| MoocRadar | 10,864 | 2.490 | 3.134 | 2.511 | -0.8% |
| MoocRadar | 108,640 | 3.904 | 4.389 | 3.280 | 16.0% |
| MoocRadar | 1,086,400 | 16.552 | 17.055 | 8.669 | 47.6% |
| MoocRadar | 10,864,000 | 183.986 | 140.310 | 70.339 | 61.8% |
| Moodle | 36,428 | 2.889 | 3.790 | 2.970 | -2.8% |
| Moodle | 109,284 | 3.851 | 4.755 | 3.617 | 6.1% |
| Moodle | 1,092,840 | 15.210 | 17.558 | 8.682 | 42.9% |
| Moodle | 10,928,400 | 184.158 | 173.194 | 69.834 | 62.1% |

On both datasets, switching between lookups and scans reduced mean total update time relative to scanning alone at all three replicated scales, but not in the original windows. The smallest tested windows showing a reduction contained 108,640 events on MoocRadar and 109,284 on Moodle. These measurements do not establish the exact crossover point.

Calibration selected counts alone in all eight windows. On the four largest windows, the same choices follow from a simple rule: use lookup for up to 1,024 corrections and scan otherwise. `scaling["threshold"]` reconstructs this comparison from fixed-plan timings after the experiment. It does not time an additional policy. The last bin boundary is not an estimated crossover.

Each window uses 24 calibration batches and 144 test batches in three sessions. Each test round includes all six workloads. Paired 95% intervals use 10,000 circular block resamples within sessions, with block sizes 1, 2 (primary) and 4. The 6,528 measured executions exclude 912 warm-ups. Array setup, translating source identifiers into sorted local positions, verification and persistent publication are outside the timers. The test restores the source state before each trial. The notebook reproduces Supplement XIII, including memory and calibration costs. For a fresh run, call `resident.run("outputs/resident", "local_data/moodle.zip", connection_file=".env")` from the repository root with the prepared MoocRadar history.

## Datasets

- **MoocRadar:** [source repository](https://github.com/THU-KEG/MOOC-Radar). Download `student-problem-middle.json` and `problem.json`. J. Yu et al., *MoocRadar: A Fine-grained and Multi-aspect Knowledge Repository for Improving Cognitive Student Modeling in MOOCs*, SIGIR 2023. [DOI](https://doi.org/10.1145/3539618.3591898).
- **ALPACAS:** [Zenodo, version 1](https://doi.org/10.5281/zenodo.17087849). E. Tiukhova, D. Van Landuyt, and M. Snoeck, *Open Data, Private Learners: A De-Identified Dataset for Learning Analytics Research*, 2025.
- **Moodle Student Interaction Dataset:** [Mendeley Data, version 1](https://doi.org/10.17632/x8ntc8skgs.1). L. M. Cedeno Pinargote and C. A. Silva Villafuerte, 2025. Download the dataset as a ZIP.

Dataset access and reuse are governed by their publishers' terms. Third-party packages retain their respective licenses.
