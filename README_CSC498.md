# CSC 498 Final Report: Code and Step-by-Step Manual

**Report:** "Beyond Twenty Seconds: Full-Map and Full-Log Autonomous Driving Benchmark Environment for Self-Play Learning"

**Author:** Vijay Manchiraju, The College of New Jersey

**GitHub Repository (Open Source Fork):** https://github.com/TL-QZ/PufferDrive/

**Link to Vijay/baselines branch:** https://github.com/TL-QZ/PufferDrive/tree/Vijay/baselines

Every run in the final report uses the `Vijay/baselines` branch linked above.

Running every step in this manual should reproduce, or at least approximately reproduce, the three trained policies: CARLA, nuPlan Clips, and nuPlan City, and their evaluations on four benchmarks: CARLA, nuPlan single, nuPlan multi, and nuPlan City.

The scripts are meant to be run only on ELSA. However, if we ever want to release these scripts, we will need to remove the ELSA-only dependencies.

## How to Use This Manual

1. Read "Setup" first.
2. To check the numbers of the report in a few minutes, follow "Check the Saved Results".
3. To train and evaluate the three policies again, which takes more than a day, follow "Train and Evaluate the Three Policies".
4. To watch what the cars do, follow "Watch Replays of Any Episode".
5. "Data" and "Running the Code Somewhere Other Than ELSA" are only needed away from ELSA or to rebuild the maps.

Every command is written with full paths, so it can be run from any folder, unless its step says otherwise.

## Which Files Matter

1. `pufferlib/`: contains all of the simulator and training code.
2. `project/baseline_run_sync_2026-08-24/cluster_scripts/pufferdrive_pipeline.sh`: writes the training and evaluation settings and submits both the training and evaluation jobs.
3. `project/baseline_run_sync_2026-08-24/cluster_scripts/pufferdrive_train_worker.sh`: the SLURM training job, which runs on 2 GPUs.
4. `project/baseline_run_sync_2026-08-24/cluster_scripts/pufferdrive_eval_worker.sh`: the SLURM evaluation job, which runs on a single GPU.
5. `project/baseline_run_sync_2026-08-24/cluster_scripts/plot_standalone.py`: creates the standalone evaluation plots and the results table, and computes the training compute.
6. `project/baseline_run_sync_2026-08-24/cluster_scripts/replay_stall_dump.py`: creates the stall classification figure and prints the stall classes used in the table.
7. `project/baseline_run_sync_2026-08-24/cluster_scripts/nuplan_extract.sh`: unpacks the downloaded nuPlan zip files.
8. `project/baseline_run_sync_2026-08-24/yaml_overrides.py`: turns a settings file into arguments for training.
9. `project/baseline_run_sync_2026-08-24/override_config/carla_short.yaml`, `nuplan_selfplay_short.yaml`, and `nuplan_city_short.yaml` (all in the same folder): the settings of the three policies.
10. `project/baseline_run_sync_2026-08-24/override_config/evaluation_benchmarks_city_10m.yaml`: defines six benchmarks. The four in the results table, `carla`, `nuplan_single`, `nuplan_multi`, and `nuplan_city`, were all evaluated with this file. The other two, `carla_fast` and `nuplan_city_fast`, are not used in the report's results table.
11. `project/baseline_run_sync_2026-08-24/override_config/evaluation_benchmarks_10m.yaml` and `evaluation_benchmarks_city_train_10m.yaml` (both in the same folder): the benchmark files for the evaluations that run during training. The first is used by the `carla` and `nuplan` families, and the second by the `city` family.

**Note:** The six scripts in `project/baseline_run_sync_2026-08-24/cluster_scripts/` are identical copies of the scripts in `/projects/csail/p01-crowd/scripts/`. The pipeline uses the two worker scripts that sit in the same folder as itself, so it works from either place. Where the runs and the logs are written does not depend on which copy is used.

## Setup

1. Everything is already installed on ELSA.

   | What | Where |
   |---|---|
   | Code | `/projects/csail/p01-crowd/simulators/PufferDrive` |
   | Python environment | `/projects/csail/p01-crowd/simulators/PufferDrive/.venv` (Python 3.11.16) |
   | Data | `/projects/csail/p01-crowd/data/pufferdrive/` |

2. The two workers prepare their own environment with the three commands below. Launching the training and evaluation pipeline needs no preparation of the shell.

   ```bash
   module add cuda/13.0
   source /projects/csail/p01-crowd/simulators/PufferDrive/.venv/bin/activate
   export PYTHONNOUSERSITE=1
   ```

3. Run the three commands above by hand only if running a standalone Python script such as `plot_standalone.py`, or before the login in step 4.

4. Log in to Weights and Biases once. Training logs to the project `pufferdrive`, and the evaluation job stops if no login is stored.

   ```bash
   wandb login
   ```

5. The person running it needs write access under `/projects/csail/p01-crowd/`.

   | What is written | Where |
   |---|---|
   | Runs and results | `/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/` |
   | SLURM logs | `/projects/csail/p01-crowd/logs/` |

6. The pipeline requests these resources.

   | Job | GPUs | Memory | Time limit |
   |---|---|---|---|
   | CARLA training | 2 x L40S | 160 GB | 14 hours |
   | nuPlan Clips training | 2 x RTX A5000 | 128 GB | 14 hours |
   | nuPlan City training | 2 x L40S | 360 GB | 14 hours |
   | Evaluation with `nuplan_city` (`carla`, `nuplan_single`, `nuplan_multi`, `nuplan_city`) | 1 x L40S | 300 GB | 2 days |

   In the report, every evaluation included `nuplan_city` and ran on a single L40S GPU.

## Data

1. On ELSA, all of the data is already in place, so nothing needs to be downloaded to run this manual there.

   | Data | Where on ELSA | Used for |
   |---|---|---|
   | CARLA towns (8) | `/projects/csail/p01-crowd/simulators/PufferDrive/pufferlib/resources/drive/binaries/carla` | CARLA training and the `carla` benchmark |
   | nuPlan training clips (169,715) | `/projects/csail/p01-crowd/data/pufferdrive/nuplan_train` | nuPlan Clips training |
   | nuPlan validation clips (16,209) | `/projects/csail/p01-crowd/data/pufferdrive/nuplan_val` | the `nuplan_single` and `nuplan_multi` benchmarks (1,000 clips) |
   | nuPlan City maps (4) | `/projects/csail/p01-crowd/data/pufferdrive/nuplan_city` | nuPlan City training and the `nuplan_city` benchmark |

2. The CARLA towns are inside the repository, so they are also in the zip file. The three nuPlan folders are not in the zip file, since nuPlan is a large public dataset.

3. To get the nuPlan data outside of ELSA, first create an account at https://www.nuscenes.org/nuplan#download, agree to the terms of use, and download the nuPlan v1.1 dataset (maps and splits). Then run `project/baseline_run_sync_2026-08-24/cluster_scripts/nuplan_extract.sh` to unpack the zip files. The script reads the zip files from `/projects/csail/p01-crowd/data/nuplan_zips` and writes to `/projects/csail/p01-crowd/data/nuplan/dataset`, so these two folders need to be changed at the top of the script.

4. How the nuPlan City maps were built. On ELSA, the four maps already exist in `/projects/csail/p01-crowd/data/pufferdrive/nuplan_city`, so these steps are only needed to build them again.

   **Step 1.** Unpack the raw nuPlan dataset with `nuplan_extract.sh` (item 3). On ELSA, it is in `/projects/csail/p01-crowd/data/nuplan/dataset`.

   **Step 2.** Convert the nuPlan maps to Apache Arrow files with `py123d`. On ELSA, the result is already in `/projects/csail/p01-crowd/data/py123d/maps`. This is the command that was used. It converts the maps and one recorded log.

   ```bash
   conda activate nuplan
   export NUPLAN_DATA_ROOT=/projects/csail/p01-crowd/data/nuplan/dataset NUPLAN_MAPS_ROOT=/projects/csail/p01-crowd/data/nuplan/dataset/maps NUPLAN_SENSOR_ROOT=/projects/csail/p01-crowd/data/nuplan/dataset/nuplan-v1.1/sensor_blobs PY123D_DATA_ROOT=/projects/csail/p01-crowd/data/py123d
   mkdir -p $PY123D_DATA_ROOT && py123d-conversion dataset=nuplan-mini-debug 'dataset.parser.splits=[nuplan-mini_train]' 'dataset.parser.log_names=[2021.05.12.22.00.38_veh-35_01008_01518]'
   ```

   The `nuplan` environment is a personal conda environment with `nuplan-devkit` and `py123d`, and other accounts cannot use it. A new user needs their own. On ELSA, this step can be skipped, since its result already exists.

   **Step 3.** Convert the Arrow files to the binary map files that PufferDrive uses, with the map-only mode of 123Drive (https://github.com/vcharraut/123Drive, commit `b0af730`). The map-only mode keeps the road network of each whole location and no recorded traffic. On ELSA, 123Drive is in `/projects/csail/p01-crowd/tools/123Drive`. Replace `<NEW FOLDER>` with a new folder, so that the existing maps are not overwritten.

   ```bash
   cd /projects/csail/p01-crowd/tools/123Drive && uv run convert --preset nuplan --map_only --workers 1 --py123d_path /projects/csail/p01-crowd/data/py123d --output <NEW FOLDER>
   ```

   **Step 4.** Check the result. The folder should hold these four map files, and a file named `failures.jsonl` that is empty.

   ```bash
   ls -la <NEW FOLDER>
   ```

   ```text
   nuplan__sg-one-north.bin
   nuplan__us-ma-boston.bin
   nuplan__us-nv-las-vegas-strip.bin
   nuplan__us-pa-pittsburgh-hazelwood.bin
   ```

   The conversion takes about 22 seconds. We rebuilt the maps this way on December 17 and compared them with the original files, and all four were identical.

   To train or evaluate on rebuilt maps, change `env.map_dir` in `nuplan_city_short.yaml` and the `nuplan_city` `map_dir` lines in the benchmark files to `<NEW FOLDER>`.

5. The nuPlan training and validation clips are the converted clips that PufferDrive reads directly. ELSA holds the full sets: 169,715 training clips (about 475 GB) and 16,209 validation clips (about 48 GB). Outside of ELSA, they can be fetched with the repository's own script, `data_utils/fetch_data.py`. The public datasets need no account.

   | Command | What it downloads |
   |---|---|
   | `python data_utils/fetch_data.py` | the default, a sample of about 10 GB each of the training and validation clips |
   | `python data_utils/fetch_data.py nuplan_train --data-root <FOLDER>` | the full training set |
   | `python data_utils/fetch_data.py --list` | prints the names of everything that can be fetched, including the full validation set |

   Run these commands inside the repository. The report uses the full training set. `docs/data_storage.md` in the repository explains the options. The clips can also be converted from the raw nuPlan data by following `docs/nuplan_data.md` in the repository.

## Watch Replays of Any Episode

Every evaluation saves one row per episode in a file named `episode_metrics.csv`. Any of these episodes can be rendered as a replay page and watched in a web browser. The steps are the same for every policy and every benchmark.

1. Pick the policy and the benchmark.

   | Policy | Run folder |
   |---|---|
   | CARLA | `/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/carla_short_dt03/baseline_run_sync_2026-08-24_carla_short_dt03_2026-11-11_21-10-16_seed0` |
   | nuPlan Clips | `/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/nuplan_selfplay_short_dt03/baseline_run_sync_2026-08-24_nuplan_selfplay_short_dt03_2026-11-11_21-10-17_seed0` |
   | nuPlan City | `/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/nuplan_city_short_dt03/baseline_run_sync_2026-08-24_nuplan_city_short_dt03_2026-11-11_21-10-16_seed0` |

   The benchmark is one of `carla`, `nuplan_single`, `nuplan_multi`, or `nuplan_city`.

   In the commands below, replace `<RUN FOLDER>` with the run folder, `<BENCHMARK>` with the benchmark, and `<NAME>` with any new folder name.

2. Make a new folder and copy the episode list of that evaluation into it.

   ```bash
   mkdir -p <RUN FOLDER>/replays/<NAME> && cp <RUN FOLDER>/eval/<BENCHMARK>_final_model_mean_metrics/*/episode_metrics.csv <RUN FOLDER>/replays/<NAME>/
   ```

3. Decide which episodes to render. This is set by two values in the command of step 4.

   `<FILTER>` is the name of one or more columns of `episode_metrics.csv`, separated by commas. An episode is picked if any of these columns is greater than zero in its row.

   | Filter | Episodes that are picked |
   |---|---|
   | `offroad_rate` | episodes where a car left the road |
   | `collision_rate` | episodes with a collision |
   | `at_fault_collision_rate` | episodes with an at-fault collision |
   | `red_light_violation_rate` | episodes where a car ran a red light |
   | `dnf_rate` | episodes where a car did not finish |
   | `offroad_rate,collision_rate` | episodes with either of the two |
   | `episode_length` | every episode in the file |

   `<COUNT>` is how many of the picked episodes are rendered, counted from the top of the file.

   To watch specific episodes, delete the other rows from the copy of `episode_metrics.csv` made in step 2, keep the first line with the column names, and use `episode_length` as the filter. The columns `map_name`, `scenario_id`, and `seed` identify each episode.

4. Submit the render job.

   ```bash
   sbatch --job-name=render-replays --partition=gpu --gres=gpu:1 --constraint=l40s --cpus-per-task=7 --mem=128G --time=04:00:00 --output=/projects/csail/p01-crowd/logs/render-replays-%j.out --wrap='module add cuda/13.0; cd /projects/csail/p01-crowd/simulators/PufferDrive; source /projects/csail/p01-crowd/simulators/PufferDrive/.venv/bin/activate; export PYTHONNOUSERSITE=1; export CUDA_VISIBLE_DEVICES=0; puffer eval puffer_drive <BENCHMARK> load_model_path=<RUN FOLDER>/final_model.pt eval.benchmark_config=/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/override_config/evaluation_benchmarks_city_10m.yaml eval.failure_replay_csv=<RUN FOLDER>/replays/<NAME>/episode_metrics.csv eval.render_filter=<FILTER> eval.max_rendered_failures=<COUNT> eval.num_agents=300 env.action_type=continuous env.dt=0.1 env.resample_replay_to_dt=false eval.action_selection=mean eval.render_scenarios=false eval.capture_observations=true vec.num_envs=20 wandb=False'
   ```

   Five ten-minute `nuplan_city` replays need 128 GB of memory. With 32 GB, the job is stopped while it writes the replays. Twenty-second clips are much lighter: a job that rendered two `nuplan_multi` replays finished in 38 seconds.

5. When the job is done, the replay pages are in `<RUN FOLDER>/replays/<NAME>/failures/rendered_replays`. The log is `/projects/csail/p01-crowd/logs/render-replays-<JOB NUMBER>.out`, and its last line names `index.html`. If no episode matches the filter, the log says "No failures matched" and no replay is written.

6. Copy the folder `rendered_replays` to your own computer and open `index.html` in a web browser. In a replay, a car is drawn in red when it has an infraction, and clicking on a car shows its panel with its speed and its warnings, such as OFFROAD.

**Example with every value filled in.** The policy is nuPlan Clips, the benchmark is `nuplan_multi`, the name is `example_dnf`, the filter is `dnf_rate`, and the count is 2. A job with this policy, benchmark, filter, and count finished in 38 seconds on December 17.

Step 2:

```bash
mkdir -p /projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/nuplan_selfplay_short_dt03/baseline_run_sync_2026-08-24_nuplan_selfplay_short_dt03_2026-11-11_21-10-17_seed0/replays/example_dnf && cp /projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/nuplan_selfplay_short_dt03/baseline_run_sync_2026-08-24_nuplan_selfplay_short_dt03_2026-11-11_21-10-17_seed0/eval/nuplan_multi_final_model_mean_metrics/*/episode_metrics.csv /projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/nuplan_selfplay_short_dt03/baseline_run_sync_2026-08-24_nuplan_selfplay_short_dt03_2026-11-11_21-10-17_seed0/replays/example_dnf/
```

Step 4:

```bash
sbatch --job-name=render-replays --partition=gpu --gres=gpu:1 --constraint=l40s --cpus-per-task=7 --mem=128G --time=04:00:00 --output=/projects/csail/p01-crowd/logs/render-replays-%j.out --wrap='module add cuda/13.0; cd /projects/csail/p01-crowd/simulators/PufferDrive; source /projects/csail/p01-crowd/simulators/PufferDrive/.venv/bin/activate; export PYTHONNOUSERSITE=1; export CUDA_VISIBLE_DEVICES=0; puffer eval puffer_drive nuplan_multi load_model_path=/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/nuplan_selfplay_short_dt03/baseline_run_sync_2026-08-24_nuplan_selfplay_short_dt03_2026-11-11_21-10-17_seed0/final_model.pt eval.benchmark_config=/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/override_config/evaluation_benchmarks_city_10m.yaml eval.failure_replay_csv=/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/nuplan_selfplay_short_dt03/baseline_run_sync_2026-08-24_nuplan_selfplay_short_dt03_2026-11-11_21-10-17_seed0/replays/example_dnf/episode_metrics.csv eval.render_filter=dnf_rate eval.max_rendered_failures=2 eval.num_agents=300 env.action_type=continuous env.dt=0.1 env.resample_replay_to_dt=false eval.action_selection=mean eval.render_scenarios=false eval.capture_observations=true vec.num_envs=20 wandb=False'
```

The replay pages are then in `/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/nuplan_selfplay_short_dt03/baseline_run_sync_2026-08-24_nuplan_selfplay_short_dt03_2026-11-11_21-10-17_seed0/replays/example_dnf/failures/rendered_replays`.

**Example: Figure 6 of the report.** The policy is CARLA, the benchmark is `nuplan_city`, the filter is `offroad_rate`, and the count is 5. Figure 6 is one frame of the scenario `nuplan__sg-one-north__seed_2395910830582153215__episode_000000`. These five replays are already rendered on ELSA in:

```text
/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/carla_short_dt03/baseline_run_sync_2026-08-24_carla_short_dt03_2026-11-11_21-10-16_seed0/eval/nuplan_city_final_model_mean_metrics/20261112-054234/failure_analysis/offroad/20261216-report/failures/rendered_replays
```

## Classify Stalls in Replays (Figure 5 and Table 6)

1. Render the replays to analyze with the steps of the section "Watch Replays of Any Episode".

2. Prepare the shell with the three commands from step 2 of the Setup section, and then run the script on the folder of rendered replays.

   ```bash
   python /projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/cluster_scripts/replay_stall_dump.py <RUN FOLDER>/replays/<NAME>/failures/rendered_replays --figure stall_taxonomy.png
   ```

3. The script finds every interval where a car stays under 0.2 m/s for at least 30 steps, which is 3 seconds, prints the class of each stall, and draws the bar chart in `stall_taxonomy.png`. The bar chart is written to the folder that the command is run from.

4. In the report, Figure 5 and Table 6 come from the replays of an earlier clip-trained policy on `nuplan_multi`, and not from one of the three policies in the results table.

This command was tested on December 17 on two `nuplan_multi` replays of the nuPlan Clips policy, rendered with the filter `dnf_rate`. It printed the class of each stall and wrote the bar chart.

## Train and Evaluate the Three Policies

One command per policy does everything: it writes the settings file, submits the training job, and submits the evaluation job, which starts by itself when the training has finished.

1. Finish the Setup section first. In particular, `wandb login` has to be done once.

2. The command has this form.

   ```text
   EVAL_SPACING=10 EVAL_BENCHMARKS=carla,nuplan_single,nuplan_multi,nuplan_city EVAL_CONFIG=<BENCHMARK FILE> <PIPELINE> <FAMILY> <NEW NAME> <COPY FROM> <SEED>
   ```

   | Part | Meaning |
   |---|---|
   | `EVAL_SPACING=10` | the goals are 10 meters apart in the evaluation |
   | `EVAL_BENCHMARKS=...` | evaluate on all four benchmarks |
   | `EVAL_CONFIG=...` | the benchmark file that the report used |
   | `<PIPELINE>` | the pipeline script |
   | `<FAMILY>` | `carla`, `nuplan`, or `city`. It picks the SLURM resources |
   | `<NEW NAME>` | the name of the new run |
   | `<COPY FROM>` | the settings file that the new run copies |
   | `<SEED>` | the random seed. The report uses 0 |

   | Policy | Family | New name | Copy from |
   |---|---|---|---|
   | CARLA | `carla` | `carla_short_rerun` | `carla_short` |
   | nuPlan Clips | `nuplan` | `nuplan_selfplay_short_rerun` | `nuplan_selfplay_short` |
   | nuPlan City | `city` | `nuplan_city_short_rerun` | `nuplan_city_short` |

   The new names end in `_rerun` on purpose. A run with the same name and seed as an existing run continues that run, so the original names would attach to the original results.

3. Optional: preview a run without submitting anything. Put `DRY_RUN=1` in front of any of the three commands of step 4. It writes the settings file, prints the SLURM resources and the benchmark files, and ends with "DRY_RUN=1: nothing submitted".

4. Submit the three runs.

   CARLA:

   ```bash
   EVAL_SPACING=10 EVAL_BENCHMARKS=carla,nuplan_single,nuplan_multi,nuplan_city EVAL_CONFIG=/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/override_config/evaluation_benchmarks_city_10m.yaml /projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/cluster_scripts/pufferdrive_pipeline.sh carla carla_short_rerun carla_short 0
   ```

   nuPlan Clips:

   ```bash
   EVAL_SPACING=10 EVAL_BENCHMARKS=carla,nuplan_single,nuplan_multi,nuplan_city EVAL_CONFIG=/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/override_config/evaluation_benchmarks_city_10m.yaml /projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/cluster_scripts/pufferdrive_pipeline.sh nuplan nuplan_selfplay_short_rerun nuplan_selfplay_short 0
   ```

   nuPlan City:

   ```bash
   EVAL_SPACING=10 EVAL_BENCHMARKS=carla,nuplan_single,nuplan_multi,nuplan_city EVAL_CONFIG=/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/override_config/evaluation_benchmarks_city_10m.yaml /projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/cluster_scripts/pufferdrive_pipeline.sh city nuplan_city_short_rerun nuplan_city_short 0
   ```

   Each command prints the number of the training job, the number of the evaluation job, and the two log files.

5. Watch the jobs.

   ```bash
   squeue -u $USER
   ```

   | Log | File |
   |---|---|
   | Training | `/projects/csail/p01-crowd/logs/pd-train-<NEW NAME>-seed0-<JOB NUMBER>.out` |
   | Evaluation | `/projects/csail/p01-crowd/logs/pd-eval-<NEW NAME>-seed0-<JOB NUMBER>.out` |

6. How long it takes. In the report, the training took 8.5 hours for CARLA, 29.5 hours for nuPlan Clips, and 8.9 hours for nuPlan City. A training job has a 14 hour limit. Shortly before the limit, it puts itself back in the queue and continues from where it stopped. The pipeline starts the nuPlan Clips training on two RTX A5000 GPUs. In the report, this run was moved to two L40S GPUs by hand partway through to speed it up.

7. Find the results. Each run has its own folder.

   ```text
   /projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/<NEW NAME>_dt03/
   ```

   ```text
   Inside it                                                              What it is
   timing_seed0.txt                                                       when each stage started and ended
   baseline_run_sync_2026-08-24_<NEW NAME>_dt03_<DATE>_seed0/             the run itself
     final_model.pt                                                       the trained policy that the report evaluates
     eval/<BENCHMARK>_final_model_mean_metrics/<DATE>/                    one folder per benchmark
       evaluation_summary.json                                            the averaged metrics, which are the numbers in the results table
       episode_metrics.csv                                                one row per episode
       resolved_benchmark.yaml                                            the exact benchmark settings that were used
   ```

   The evaluation job also evaluates the best checkpoint saved during training, which is in the folder `best_models`. Its results are in the folders named `<BENCHMARK>_best_model_mean_metrics`. The report uses only `final_model.pt`, so only the folders named `<BENCHMARK>_final_model_mean_metrics` matter. The folder `eval/training` holds the evaluations that ran during training and is also not used in the report.

8. Read one result. This prints the averaged metrics of the rerun CARLA policy on the nuPlan City benchmark. The values `score`, `puffer_score`, and `offroad_rate` are the Score, Puffer, and Off-road columns of the results table.

   ```bash
   cat /projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/carla_short_rerun_dt03/*_seed0/eval/nuplan_city_final_model_mean_metrics/*/evaluation_summary.json
   ```

9. What to expect. A rerun uses the same code, settings, seed, and data as the report. We trained each policy only once, so we do not know how much the numbers change from one training run to the next. The numbers of a rerun may therefore differ from the report.

## Check the Saved Results

The original runs and their evaluation outputs are still on ELSA, so the numbers in the report can be checked without training anything.

1. Prepare the shell with the three commands from step 2 of the Setup section.

2. Read one saved result. This prints the averaged metrics of the CARLA policy on the nuPlan City benchmark. After rounding, `score` is 0.304, `puffer_score` is 0.117, and `offroad_rate` is 0.645, which are the values in the row "nuPlan City / CARLA" of the results table.

   ```bash
   cat /projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/carla_short_dt03/*_seed0/eval/nuplan_city_final_model_mean_metrics/*/evaluation_summary.json
   ```

3. Every other cell of the results table is in a file with the same form.

   ```text
   /projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/<RUN NAME>_dt03/*_seed0/eval/<BENCHMARK>_final_model_mean_metrics/*/evaluation_summary.json
   ```

   | Policy | `<RUN NAME>` |
   |---|---|
   | CARLA | `carla_short` |
   | nuPlan Clips | `nuplan_selfplay_short` |
   | nuPlan City | `nuplan_city_short` |

   `<BENCHMARK>` is one of `carla`, `nuplan_single`, `nuplan_multi`, or `nuplan_city`.

4. Remake the whole results table from those files. The command prints the table and writes `results_table.tex` and `results_table_body.tex` to `/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/output/standalone_plots/seed0/`. To also get a PDF of the table, run `module add texlive/default` first.

   ```bash
   python /projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/cluster_scripts/plot_standalone.py --table --seeds 0
   ```

5. Remake the bar charts, which are Figure 4 of the report. The files `poster_composite.pdf` and `poster_composite.png` are written to `/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/output/standalone_plots/seed0/`.

   ```bash
   python /projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/cluster_scripts/plot_standalone.py --poster --seeds 0 --models carla_short nuplan_selfplay_short nuplan_city_short --benchmarks carla nuplan_single nuplan_multi nuplan_city
   ```

6. Recompute the training compute of the training setup table. This reads the training logs from the author's Weights and Biases project `pufferdrive`, so it only works with a login that can see that project. Without such a login, the saved results of this step can be read from the files `flops_carla_short_seed0.json`, `flops_nuplan_selfplay_short_seed0.json`, and `flops_nuplan_city_short_seed0.json` in `/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/output/standalone_plots/seed0/`, where the entry `total_eflops` is the training compute. The table of step 4 prints the same numbers.

   ```bash
   python /projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/cluster_scripts/plot_standalone.py --flops --seeds 0
   ```

## Running the Code Somewhere Other Than ELSA

1. Install PufferDrive with the three commands from the "Install (local)" section of the repository's own `README.md`, run inside the repository. They create the Python environment in `.venv`, install PufferDrive into it, and build the C simulator. The last command has to be run again after any change to a `.h` or `.c` file. The ELSA environment uses Python 3.11.16.

   ```bash
   uv venv && source .venv/bin/activate
   uv pip install -e .
   python setup.py build_ext --inplace --force
   ```

   The "Install (HPC cluster)" section of that `README.md` is written for a different cluster and is not what ELSA uses.

2. The scripts and the settings files contain paths and SLURM settings that only exist on ELSA. These need to be changed before anything is run.

   | File | What to change |
   |---|---|
   | `pufferdrive_pipeline.sh` | the lines that start with `REPO=` and `LOGS=`, and the partition and GPU type in the lines `TRAIN_SBATCH=`, `EVAL_SBATCH=`, and `CITY_EVAL_SBATCH=` |
   | `pufferdrive_train_worker.sh` | the line that starts with `REPO=`, and the line `module add cuda/13.0` |
   | `pufferdrive_eval_worker.sh` | the line that starts with `REPO=`, and the line `module add cuda/13.0` |
   | `plot_standalone.py` | the lines that start with `ROOT =` and `DEFAULT_OUT =` |
   | `nuplan_extract.sh` | the lines that start with `ZIPS=` and `DATA=`, and the `#SBATCH` lines at the top |
   | `nuplan_selfplay_short.yaml` | the line `env.map_dir` |
   | `nuplan_city_short.yaml` | the line `env.map_dir` |
   | `evaluation_benchmarks_city_10m.yaml` | every `map_dir` line that starts with `/projects/csail/p01-crowd/` |
   | `evaluation_benchmarks_10m.yaml` | every `map_dir` line that starts with `/projects/csail/p01-crowd/` |
   | `evaluation_benchmarks_city_train_10m.yaml` | every `map_dir` line that starts with `/projects/csail/p01-crowd/` |

3. The training worker expects exactly two GPUs. It stops if it sees a different number.

4. Get the data as described in the Data section.

## What Is Not Included

1. The nuPlan data: it is a large public dataset, so the Data section only explains how to get it. The CARLA towns are included, since they came with the original PufferDrive repository.
2. The trained model files, the evaluation outputs, and the rendered replays: on ELSA, they are under `/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24/`.
3. The SLURM logs. On ELSA, they are under `/projects/csail/p01-crowd/logs/`.
4. The Python environment. On ELSA, it is under `/projects/csail/p01-crowd/simulators/PufferDrive/.venv`.
5. The 123Drive and py123d tools that build the nuPlan City maps. On ELSA, 123Drive is under `/projects/csail/p01-crowd/tools/123Drive`. It was cloned from https://github.com/vcharraut/123Drive.
6. The folder weights/ in the zip file was already in the repository. Its model files are not the three policies of the report.
