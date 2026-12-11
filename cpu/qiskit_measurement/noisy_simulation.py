import argparse
import pickle
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeHanoiV2

from .qiskit_ionq_utils import (
    sofalqon_manual,
    focqs_manual,
    gdqlc_manual,
    maxcut_hamiltonian,
    maxcut_energy_diagonal,
)


def main():
    parser = argparse.ArgumentParser(description="Compare finite-shot Qiskit control methods on noisy Max-Cut instances")
    parser.add_argument('--num_qubits', type=int, default=14)
    parser.add_argument('--num_layers', type=int, default=30)
    parser.add_argument('--shots', type=int, default=50,
                        help="Shot budget for control-operator measurements")
    parser.add_argument('--energy_shots_gdqlc', type=int, default=4096)
    parser.add_argument('--energy_shots_sofalqon', type=int, default=10000)
    parser.add_argument('--energy_shots_focqs', type=int, default=10000)
    parser.add_argument('--delta_t', type=float, default=0.3)
    parser.add_argument('--edge_probability', type=float, default=0.5)
    parser.add_argument('--num_runs', type=int, default=50)
    parser.add_argument('--L', type=int, default=5,
                        help="Gradient-descent steps per GD-QLC layer")
    parser.add_argument('--driver_offset', type=float, default=0.01)
    parser.add_argument('--measurement_mode', choices=('statevector', 'backend'), default='statevector',
                        help="Use Qiskit's StatevectorSampler or execute on the configured Aer backend")
    parser.add_argument('--verbose', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--output_dir', type=Path, default=Path('numerical_results'))
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    device_backend = FakeHanoiV2()
    backend = AerSimulator.from_backend(device_backend)
    use_statevector_sampler = args.measurement_mode == 'statevector'
    rng = np.random.default_rng(args.seed)

    # Arrays to store the output.
    approximation_ratio_gdqlc = np.zeros((args.num_runs, args.num_layers))
    betas_gdqlc = np.zeros((args.num_runs, args.num_layers))

    approximation_ratio_falqon = np.zeros((args.num_runs, args.num_layers))
    betas_falqon = np.zeros((args.num_runs, args.num_layers))

    approximation_ratio_sofalqon = np.zeros((args.num_runs, args.num_layers))
    betas_sofalqon = np.zeros((args.num_runs, args.num_layers))

    approximation_ratio_focqs = np.zeros((args.num_runs, args.num_layers))
    betas_focqs = np.zeros((args.num_runs, args.num_layers))

    for run_index in range(args.num_runs):
        print(f'run {run_index + 1}/{args.num_runs}')

        graph_seed = int(rng.integers(0, 2**32))
        graph = nx.erdos_renyi_graph(args.num_qubits, args.edge_probability, seed=graph_seed)
        H_p = maxcut_hamiltonian(graph, args.num_qubits)
        min_energy = np.min(maxcut_energy_diagonal(graph, args.num_qubits))

        # Run FOCQS.
        betas_focqs_run, energy_focqs = focqs_manual(
            graph, args.num_qubits, args.delta_t, args.num_layers + 1, backend,
            shots=args.shots, energy_shots=args.energy_shots_focqs,
            verbose=args.verbose, use_statevector_sampler=use_statevector_sampler,
        )

        # GD-QLC with one inner step gives the FALQON update used here.
        eta = lambda k, l: 1
        betas_falqon_run, energy_falqon = gdqlc_manual(
            graph, args.num_qubits, args.delta_t, args.num_layers, 1, eta, backend,
            shots=args.shots, energy_shots=args.energy_shots_gdqlc,
            driver_offset=args.driver_offset, use_statevector_sampler=use_statevector_sampler,
            verbose=args.verbose,
        )

        # Run GD-QLC.
        eta = lambda k, l: 0.1 / (np.log10(k + 10) * np.sqrt(l + 1))
        betas_gdqlc_run, energy_gdqlc = gdqlc_manual(
            graph, args.num_qubits, args.delta_t, args.num_layers, args.L, eta, backend,
            shots=args.shots, energy_shots=args.energy_shots_gdqlc,
            driver_offset=args.driver_offset, use_statevector_sampler=use_statevector_sampler,
            verbose=args.verbose,
        )

        # Run SO-FALQON.
        betas_sofalqon_run, energy_sofalqon = sofalqon_manual(
            graph, args.num_qubits, args.delta_t, args.num_layers, backend,
            shots=args.shots, energy_shots=args.energy_shots_sofalqon,
            driver_offset=args.driver_offset, use_statevector_sampler=use_statevector_sampler,
            verbose=args.verbose,
        )

        # Store approximation ratios and control parameters.
        approximation_ratio_gdqlc[run_index, :] = energy_gdqlc / min_energy
        betas_gdqlc[run_index, :] = betas_gdqlc_run

        approximation_ratio_falqon[run_index, :] = energy_falqon / min_energy
        betas_falqon[run_index, :] = betas_falqon_run

        approximation_ratio_sofalqon[run_index, :] = energy_sofalqon / min_energy
        betas_sofalqon[run_index, :] = betas_sofalqon_run

        approximation_ratio_focqs[run_index, :] = energy_focqs / min_energy
        betas_focqs[run_index, :] = betas_focqs_run

    # Approximation ratio averages and standard deviations.
    gdqlc_average_approximation_ratio = np.average(approximation_ratio_gdqlc, axis=0)
    gdqlc_std_approximation_ratio = np.std(approximation_ratio_gdqlc, axis=0, ddof=0)

    falqon_average_approximation_ratio = np.average(approximation_ratio_falqon, axis=0)
    falqon_std_approximation_ratio = np.std(approximation_ratio_falqon, axis=0, ddof=0)

    sofalqon_average_approximation_ratio = np.average(approximation_ratio_sofalqon, axis=0)
    sofalqon_std_approximation_ratio = np.std(approximation_ratio_sofalqon, axis=0, ddof=0)

    focqs_average_approximation_ratio = np.average(approximation_ratio_focqs, axis=0)
    focqs_std_approximation_ratio = np.std(approximation_ratio_focqs, axis=0, ddof=0)

    # Control parameter averages and standard deviations.
    gdqlc_average_betas = np.average(betas_gdqlc, axis=0)
    gdqlc_std_betas = np.std(betas_gdqlc, axis=0, ddof=0)

    falqon_average_betas = np.average(betas_falqon, axis=0)
    falqon_std_betas = np.std(betas_falqon, axis=0, ddof=0)

    sofalqon_average_betas = np.average(betas_sofalqon, axis=0)
    sofalqon_std_betas = np.std(betas_sofalqon, axis=0, ddof=0)

    focqs_average_betas = np.average(betas_focqs, axis=0)
    focqs_std_betas = np.std(betas_focqs, axis=0, ddof=0)

    results = (
        gdqlc_average_approximation_ratio, gdqlc_std_approximation_ratio,
        gdqlc_average_betas, gdqlc_std_betas,
        falqon_average_approximation_ratio, falqon_std_approximation_ratio,
        falqon_average_betas, falqon_std_betas,
        sofalqon_average_approximation_ratio, sofalqon_std_approximation_ratio,
        sofalqon_average_betas, sofalqon_std_betas,
        focqs_average_approximation_ratio, focqs_std_approximation_ratio,
        focqs_average_betas, focqs_std_betas,
    )

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"noisy_{timestamp}.pkl"
    with output_path.open('wb') as output_file:
        pickle.dump(results, output_file)


if __name__ == '__main__':
    main()
