import numpy as np
import networkx as nx
from .noisy_utils import maxcut_hamiltonian, focqs_manual, gdqlc_manual, sofalqon_manual
from .qiskit_ionq_utils import maxcut_energy_diagonal

from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeHanoiV2
import argparse
from pathlib import Path
from datetime import datetime
import pickle

def main():
    parser = argparse.ArgumentParser(description="Compare shot counts for noisy Max-Cut experiments")
    parser.add_argument('--num_qubits', type=int, default=14)
    parser.add_argument('--num_layers', type=int, default=30)
    parser.add_argument('--shots_start', type=int, default=30)
    parser.add_argument('--shots_step', type=int, default=10)
    parser.add_argument('--num_shot_settings', type=int, default=13)
    parser.add_argument('--energy_shots', type=int, default=1024,
                        help="Shot count for reporting each layer's energy")
    parser.add_argument('--driver_offset', type=float, default=0.01,
                        help="Constant added to the parameterized driver evolution time")
    parser.add_argument('--delta_t', type=float, default=0.3)
    parser.add_argument('--edge_probability', type=float, default=0.5)
    parser.add_argument('--num_runs', type=int, default=50)
    parser.add_argument('--L', type=int, default=5,
                        help="Gradient-descent steps per GD-QLC layer")
    parser.add_argument('--verbose', action=argparse.BooleanOptionalAction, default=True,
                        help="Print per-layer progress from the Qiskit algorithms")
    parser.add_argument('--measurement_mode', choices=('statevector', 'backend'), default='statevector',
                        help="Use Qiskit's StatevectorSampler or execute on the configured Aer backend")
    parser.add_argument('--output_dir', type=Path, default=Path('numerical_results'))
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    device_backend = FakeHanoiV2()
    backend = AerSimulator.from_backend(device_backend)

    num_qubits = args.num_qubits
    num_layers = args.num_layers
    shots = [args.shots_start + args.shots_step*i for i in range(args.num_shot_settings)]
    num_shot_runs = len(shots)
    delta_t = args.delta_t
    p = args.edge_probability
    num_runs = args.num_runs
    L = args.L
    energy_shots = args.energy_shots
    driver_offset = args.driver_offset
    use_statevector_sampler = args.measurement_mode == 'statevector'
    output_dir = args.output_dir
    rng = np.random.default_rng(args.seed)

    # arrays to store the output
    approximation_ratio_gdqlc = np.zeros((num_runs, num_shot_runs))
    betas_gdqlc = np.zeros((num_runs, num_shot_runs))

    approximation_ratio_falqon = np.zeros((num_runs, num_shot_runs))
    betas_falqon = np.zeros((num_runs, num_shot_runs))

    approximation_ratio_sofalqon = np.zeros((num_runs, num_shot_runs))
    betas_sofalqon = np.zeros((num_runs, num_shot_runs))

    approximation_ratio_focqs = np.zeros((num_runs, num_shot_runs))
    betas_focqs = np.zeros((num_runs, num_shot_runs))


    for i in range(num_runs):

        for j in range(num_shot_runs):

            current_shots = shots[j]
            print(f'run {i+1}/{num_runs} and shots = {current_shots} ({j+1}/{num_shot_runs})')

            graph_seed = int(rng.integers(0, 2**32))
            graph = nx.erdos_renyi_graph(num_qubits, p, seed=graph_seed)

            H_p = maxcut_hamiltonian(graph, num_qubits)

            min_energy = np.min(maxcut_energy_diagonal(graph, num_qubits))

            # Running FOCQS.
            b_focqs, energy_focqs = focqs_manual(graph, num_qubits, delta_t, num_layers+1, backend,
                                                 shots=current_shots, energy_shots=energy_shots, verbose=args.verbose,
                                                 use_statevector_sampler=use_statevector_sampler)

            # Running GD-QLC with one inner step gives the FALQON update used here.
            eta = lambda k, l: 1
            b_falqon, energy_falqon = gdqlc_manual(graph, num_qubits, delta_t, num_layers, 1, eta, backend,
                                                   shots=current_shots, energy_shots=energy_shots, verbose=args.verbose,
                                                   driver_offset=driver_offset, use_statevector_sampler=use_statevector_sampler)
            
            # Running GD-QLC.
            eta = lambda k, l: 0.1/(np.log10(k+10) * np.sqrt(l+1))
            b_gdqlc, energy_gdqlc = gdqlc_manual(graph, num_qubits, delta_t, num_layers, L, eta, backend,
                                                 shots=current_shots, energy_shots=energy_shots, verbose=args.verbose,
                                                 driver_offset=driver_offset, use_statevector_sampler=use_statevector_sampler)

            # Running SO-FALQON.
            b_sofalqon, energy_sofalqon = sofalqon_manual(graph, num_qubits, delta_t, num_layers, backend,
                                              shots=current_shots, energy_shots=energy_shots, verbose=args.verbose,
                                              driver_offset=driver_offset, use_statevector_sampler=use_statevector_sampler)

            # update the arrays
            approximation_ratio_gdqlc[i, j] = energy_gdqlc[-1]/min_energy
            betas_gdqlc[i, j] = b_gdqlc[-1]
            
            approximation_ratio_falqon[i, j] = energy_falqon[-1]/min_energy
            betas_falqon[i, j] = b_falqon[-1]

            approximation_ratio_sofalqon[i, j] = energy_sofalqon[-1]/min_energy
            betas_sofalqon[i, j] = b_sofalqon[-1]

            approximation_ratio_focqs[i, j] = energy_focqs[-1]/min_energy
            betas_focqs[i, j] = b_focqs[-1]

    # Approximation ratio averages and standard deviations.
    gdqlc_average_approximation_ratio = np.average(approximation_ratio_gdqlc, axis=0)
    gdqlc_std_approximation_ratio = np.std(approximation_ratio_gdqlc, axis=0, ddof=0)

    falqon_average_approximation_ratio = np.average(approximation_ratio_falqon, axis=0)
    falqon_std_approximation_ratio = np.std(approximation_ratio_falqon, axis=0, ddof=0)

    sofalqon_average_approximation_ratio = np.average(approximation_ratio_sofalqon, axis=0)
    sofalqon_std_approximation_ratio = np.std(approximation_ratio_sofalqon, axis=0, ddof=0)

    focqs_average_approximation_ratio = np.average(approximation_ratio_focqs, axis=0)
    focqs_std_approximation_ratio = np.std(approximation_ratio_focqs, axis=0, ddof=0)

    # averages and standard deviations for beta
    gdqlc_average_betas = np.average(betas_gdqlc, axis=0)
    gdqlc_std_betas = np.std(betas_gdqlc, axis=0, ddof=0)

    falqon_average_betas = np.average(betas_falqon, axis=0)
    falqon_std_betas = np.std(betas_falqon, axis=0, ddof=0)

    sofalqon_average_betas = np.average(betas_sofalqon, axis=0)
    sofalqon_std_betas = np.std(betas_sofalqon, axis=0, ddof=0)

    focqs_average_betas = np.average(betas_focqs, axis=0)
    focqs_std_betas = np.std(betas_focqs, axis=0, ddof=0)

    res =  (gdqlc_average_approximation_ratio, gdqlc_std_approximation_ratio,
            gdqlc_average_betas, gdqlc_std_betas,
            falqon_average_approximation_ratio, falqon_std_approximation_ratio,
            falqon_average_betas, falqon_std_betas,
            sofalqon_average_approximation_ratio, sofalqon_std_approximation_ratio,
            sofalqon_average_betas, sofalqon_std_betas,
            focqs_average_approximation_ratio, focqs_std_approximation_ratio,
            focqs_average_betas, focqs_std_betas)

    # Generate a timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # Create a filename with the timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = output_dir / f"shots_vs_approximation_ratio_{timestamp}.pkl"
    # Write to the file

    with open(filename, 'wb') as file:
        pickle.dump(res, file)



if __name__ == "__main__":
    main()
