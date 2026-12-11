# GD-QLC numerical experiments

This repository contains the CPU and GPU code and plotting notebooks used for the numerical experiments in [the GD-QLC paper](https://arxiv.org/abs/2602.12387). The code includes experiments for GD-QLC, FALQON, SO-FALQON, FOCQS, and QAOA.

## Repository layout

- [`cpu/`](cpu/): PennyLane and Qiskit implementations, simulator experiments, and finite-shot/noisy simulations.
- [`gpu_statevector/`](gpu_statevector/): GPU statevector methods, experiment runners, and parameter sweeps.
- [`plots/`](plots/): notebooks that load experiment result files and export the paper plots.
- [`graphs/shortcode/`](graphs/shortcode/): bundled compressed 3-regular graph inputs.
- [`graph_utils.py`](graph_utils.py): graph-file lookup and decompression shared by the CPU and GPU code.

The compressed 3-regular graph files are included in [`graphs/shortcode/`](graphs/shortcode/). Their filenames identify the graph size, for example `14_3_3.scd` contains 14-vertex/14-qubit graphs. When a qubit count is selected, the code locates the matching file and decompresses its graph sequence automatically. The bundled files cover 6, 8, 10, 12, 14, 16, and 18 qubits. Run commands and notebook kernels from the repository root so the shared graph utility is importable.

## Paper plots

Run the plotting notebooks from the repository root. They read pickle files from `numerical_results/` and write the PDF listed below in the repository root.

Before running a plot, edit the corresponding `Path(...)` constants near the start of the notebook to point to the timestamped result file or files from your experiment. The weighted MAX-CUT plot uses two run files for each of three timesteps, so update all six paths.

| Notebook | Paper figure | Example result filenames expected by the notebook | PDF output |
| --- | --- | --- | --- |
| [`plots/weighted_maxcut_comparison.ipynb`](plots/weighted_maxcut_comparison.ipynb) | Figure 2: weighted MAX-CUT method comparison | `weighted_maxcut_dt_0_01_run_1.pkl`, `weighted_maxcut_dt_0_01_run_2.pkl`, `weighted_maxcut_dt_0_1_run_1.pkl`, `weighted_maxcut_dt_0_1_run_2.pkl`, `weighted_maxcut_dt_0_3_run_1.pkl`, `weighted_maxcut_dt_0_3_run_2.pkl` | `weighted_maxcut_comparison.pdf` |
| [`plots/timestep_comparison.ipynb`](plots/timestep_comparison.ipynb) | Figure 3: GD-QLC timestep comparison | `timestep_sweep_results.pkl` | `timestep_comparison.pdf` |
| [`plots/max_clique_min_vertex_cover_comparison.ipynb`](plots/max_clique_min_vertex_cover_comparison.ipynb) | Figure 4: MAX-CLIQUE and MIN-COVER | `max_clique_results.pkl`, `min_vertex_cover_results.pkl` | `max_clique_min_vertex_cover_comparison.pdf` |
| [`plots/L_sweep_comparison.ipynb`](plots/L_sweep_comparison.ipynb) | Figure 5: per-layer GD iterations, *L* | `L_sweep_results.pkl`, `falqon_reference_results.pkl` | `L_sweep_comparison.pdf` |
| [`plots/system_size_comparison.ipynb`](plots/system_size_comparison.ipynb) | Figure 6: system size | `system_size_results.pkl` | `system_size_comparison.pdf` |
| [`plots/finite_shot_comparison.ipynb`](plots/finite_shot_comparison.ipynb) | Figure 7: finite-shot comparison | `finite_shot_results.pkl` | `finite_shot_comparison.pdf` |
| [`plots/noisy_qaoa_comparison.ipynb`](plots/noisy_qaoa_comparison.ipynb) | Figure 8: hardware noise and QAOA warm starts | `noisy_maxcut_results.pkl`, `noisy_qaoa_results.pkl` | `noisy_qaoa_comparison.pdf` |

The example filenames in the table are the plot notebooks' defaults; replace them with the actual timestamped filenames produced by the experiments. The result files for MAX-CLIQUE, MIN-COVER, system size, and weighted MAX-CUT are written by `gpu_statevector/run_experiments.py`; timestep and *L* sweep results are written by `gpu_statevector/timestep_sweep.py` and `gpu_statevector/L_sweep.py`, respectively. CPU noisy/QAOA result files are produced by the corresponding Qiskit experiment notebooks and scripts.

## Experiment files

- `gpu_statevector/gdqlc.py`: GPU implementations of GD-QLC, SO-FALQON, and FOCQS, plus layer evolution.
- `gpu_statevector/arnoldi.py`: GPU Arnoldi/Krylov approximation for applying matrix exponentials to statevectors.
- `gpu_statevector/gdqlc_utils_gpu.py`: GPU Pauli and Hamiltonian construction.
- `graph_utils.py`: lookup and decompression for the bundled 3-regular graph files.
- `gpu_statevector/run_experiments.py`: configurable multi-problem and multi-method runner.
- `gpu_statevector/timestep_sweep.py`: timestep sweep for GD-QLC, FALQON, and SO-FALQON.
- `gpu_statevector/L_sweep.py`: sweep over the paper parameter *L*, the number of GD steps per layer.
- `cpu/pennylane/pennylane_ionq_experiments.ipynb`: PennyLane experiments using local simulators and IonQ devices.
- `cpu/qiskit_measurement/qiskit_ionq_utils.py`: Max-Cut energy evaluation, Qiskit operators, measurement grouping, and manual measurement-based algorithm implementations.
- `cpu/qiskit_measurement/noisy_utils.py`: Qiskit Max-Cut operators and finite-shot measurement utilities.
- `cpu/qiskit_measurement/noisy_simulation.py`: configurable finite-shot comparisons using a Qiskit Aer noise model.
- `cpu/qiskit_measurement/shot_count_sweep.py`: Qiskit/Aer shot-count comparison using the FakeHanoiV2 noise model.
- `cpu/qiskit_measurement/qiskit_experiments.ipynb`: Qiskit simulator and IonQ experiments.

## Example commands

Run selected GPU methods on compressed Max-Cut graphs:

```bash
python -m gpu_statevector.run_experiments maxcut \
  --num_qubits 10 12 \
  --methods gdqlc falqon sofalqon \
  --num_runs 20 \
  --delta_t 0.05 --n 400 --L 5
```

Sweep the timestep:

```bash
python -m gpu_statevector.timestep_sweep \
  --num_qubits 18 \
  --delta_t 0.01 0.03 0.05 0.07 0.10 \
  --n 1000 --L 7 --num_trials 40
```

Sweep the GD-QLC parameter *L* (weighted Max-Cut is on by default; use `--no-weighted` for unweighted graphs):

```bash
python -m gpu_statevector.L_sweep \
  --num_qubits 18 --L_values 1 2 4 6 8 \
  --delta_t 0.1 --n 500 --num_trials 40
```

Compare shot counts in the Qiskit experiment:

```bash
python -m cpu.qiskit_measurement.shot_count_sweep \
  --num_qubits 14 --num_layers 30 \
  --shots_start 30 --shots_step 10 --num_shot_settings 13 \
  --energy_shots 1024 --driver_offset 0.01 --L 5 --measurement_mode backend --num_runs 50
```

Run the finite-shot noisy comparison:

```bash
python -m cpu.qiskit_measurement.noisy_simulation \
  --measurement_mode backend --num_runs 50
```

## Command-line arguments

The Python experiment scripts expose these command-line options. Lists such as `--num_qubits`, `--methods`, `--delta_t`, and `--L_values` take one or more space-separated values. Notebook experiments do not have command-line interfaces; edit their parameter cells.

### `gpu_statevector.run_experiments`

Usage: `python -m gpu_statevector.run_experiments PROBLEM [options]`

| Argument | Meaning and default |
| --- | --- |
| `PROBLEM` | Required problem: `maxcut`, `weightedmaxcut`, `maxclique`, or `mincover`. MAX-CUT uses the bundled graphs; clique and cover runs generate graphs. |
| `--delta_t FLOAT` | Evolution timestep; default `0.05`. |
| `--n INT` | Number of layers; default `400`. |
| `--L INT` | GD steps per GD-QLC layer; default `5`. |
| `--num_runs INT` | Number of graphs to run for each qubit count and method; default `10`. MAX-CUT runs are capped by the number of bundled graphs. |
| `--methods METHOD [...]` | Methods to run: `gdqlc`, `falqon`, `sofalqon`, and/or `focqs`; default is all four. |
| `--num_qubits INT [...]` | One or more graph sizes; default `6`. For MAX-CUT, bundled shortcode files are provided for 6, 8, 10, 12, 14, 16, and 18 qubits. |
| `--output_dir PATH` | Directory for the timestamped result file; default `numerical_results/`. |
| `--seed INT` | Optional random seed for graph selection and random weights; default unset. |
| `--edge_probability FLOAT` | Edge probability for generated Erdős–Rényi graphs used by MAX-CLIQUE; default `0.5`. |
| `--attachment_count INT` | Attachment count for generated Barabási–Albert graphs used by MIN-COVER; default `3`. |
| `--weight_max FLOAT` | Upper bound for random weighted MAX-CUT edge weights; weights are sampled from zero up to this value. Default `2.0`. |

### `gpu_statevector.timestep_sweep`

| Argument | Meaning and default |
| --- | --- |
| `--num_qubits INT [...]` | One or more bundled graph sizes; default `18`. |
| `--delta_t FLOAT [...]` | Timestep values to compare; default `0.01 0.03 0.05 0.07 0.10`. |
| `--n INT` | Number of layers; default `1000`. |
| `--L INT` | GD steps per GD-QLC layer; default `7`. |
| `--num_trials INT` | Number of graph trials; default `40`. The available graph count limits the number of trials. |
| `--output_dir PATH` | Directory for the timestamped result file; default `numerical_results/`. |
| `--seed INT` | Optional seed used when the script samples graphs; default unset. |

### `gpu_statevector.L_sweep`

| Argument | Meaning and default |
| --- | --- |
| `--num_qubits INT [...]` | One or more bundled graph sizes; default `18`. |
| `--weighted` / `--no-weighted` | Use random edge weights or unit weights; default `--weighted`. |
| `--weight_max FLOAT` | Upper bound for random edge weights; default `2.0`. |
| `--delta_t FLOAT` | Evolution timestep; default `0.1`. |
| `--n INT` | Number of layers; default `500`. |
| `--L_values INT [...]` | GD-step counts to compare; default `1 2 4 6 8`. The first entry is used for the gain-scaled FALQON baseline in the current implementation. |
| `--num_trials INT` | Maximum number of graph instances per qubit count; default `40`. |
| `--output_dir PATH` | Directory for the timestamped result file; default `numerical_results/`. |
| `--seed INT` | Optional random seed for graph selection and edge weights; default unset. |

### `cpu.qiskit_measurement.noisy_simulation`

| Argument | Meaning and default |
| --- | --- |
| `--num_qubits INT` | Number of vertices/qubits in each generated graph; default `14`. |
| `--num_layers INT` | Algorithm depth; default `30`. |
| `--shots INT` | Measurement shots used for control estimates; default `50`. GD-QLC divides its budget among its `L` inner steps. |
| `--energy_shots_gdqlc INT` | Shots for GD-QLC and FALQON energy estimates; default `4096`. |
| `--energy_shots_sofalqon INT` | Shots for SO-FALQON energy estimates; default `10000`. |
| `--energy_shots_focqs INT` | Shots for FOCQS energy estimates; default `10000`. |
| `--delta_t FLOAT` | Evolution timestep; default `0.3`. |
| `--edge_probability FLOAT` | Edge probability for the generated Erdős–Rényi graphs; default `0.5`. |
| `--num_runs INT` | Number of random graph instances; default `50`. |
| `--L INT` | GD steps per GD-QLC layer; default `5`. |
| `--driver_offset FLOAT` | Constant offset added to the driver evolution parameter; default `0.01`. |
| `--measurement_mode {statevector,backend}` | Use Qiskit's statevector sampler or run measurements through the configured Aer backend; default `statevector`. |
| `--verbose` / `--no-verbose` | Enable or suppress per-layer progress output; default enabled. |
| `--output_dir PATH` | Directory for the timestamped result file; default `numerical_results/`. |
| `--seed INT` | Optional seed for graph generation; default unset. |

### `cpu.qiskit_measurement.shot_count_sweep`

| Argument | Meaning and default |
| --- | --- |
| `--num_qubits INT` | Number of vertices/qubits in each generated graph; default `14`. |
| `--num_layers INT` | Algorithm depth; default `30`. |
| `--shots_start INT` | First control-measurement shot count in the sweep; default `30`. |
| `--shots_step INT` | Increase between shot settings; default `10`. |
| `--num_shot_settings INT` | Number of shot settings; default `13`. Together with start and step, the defaults generate 30, 40, …, 150 shots. |
| `--energy_shots INT` | Shots for energy estimates; default `1024`. |
| `--driver_offset FLOAT` | Constant offset added to the driver evolution parameter; default `0.01`. |
| `--delta_t FLOAT` | Evolution timestep; default `0.3`. |
| `--edge_probability FLOAT` | Edge probability for the generated Erdős–Rényi graphs; default `0.5`. |
| `--num_runs INT` | Number of random graph instances per shot setting; default `50`. |
| `--L INT` | GD steps per GD-QLC layer; default `5`. |
| `--verbose` / `--no-verbose` | Enable or suppress per-layer progress output; default enabled. |
| `--measurement_mode {statevector,backend}` | Use Qiskit's statevector sampler or run measurements through the configured Aer backend; default `statevector`. |
| `--output_dir PATH` | Directory for the timestamped result file; default `numerical_results/`. |
| `--seed INT` | Optional seed for graph generation; default unset. |

All command-line scripts write timestamped result files under `--output_dir`. The default directory is relative to the current working directory.
Each command also accepts `-h` or `--help` to print its generated option summary.

## Dependencies

The GPU scripts require Python, NumPy, CuPy with its matching CUDA runtime, SciPy, NetworkX, and tqdm. The CPU experiments additionally use Qiskit, Qiskit Aer, Qiskit IBM Runtime, PennyLane, the relevant IonQ PennyLane and Qiskit integrations, Matplotlib, and Jupyter/IPython. Install versions compatible with the CUDA, Qiskit, PennyLane, and IonQ environments used for the experiments.
