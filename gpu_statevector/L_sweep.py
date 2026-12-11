import cupy as cp
import numpy as np
import cupyx.scipy.sparse as csp
from .gdqlc_utils_gpu import maxcut_hamiltonian, maxcut_default_driver
from .gdqlc import gdqlc
from graph_utils import load_shortcode_graphs
from datetime import datetime
import pickle
import argparse
from pathlib import Path

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Sweep GD-QLC L values on Max-Cut graphs")
    parser.add_argument('--num_qubits', nargs='+', type=int, default=[18])
    parser.add_argument('--weighted', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--weight_max', type=float, default=2.0,
                        help="Upper bound for uniform random edge weights")
    parser.add_argument('--delta_t', type=float, default=0.1)
    parser.add_argument('--n', type=int, default=500, help="Number of layers")
    parser.add_argument('--L_values', nargs='+', type=int, default=[1, 2, 4, 6, 8])
    parser.add_argument('--num_trials', type=int, default=40)
    parser.add_argument('--output_dir', type=Path, default=Path('numerical_results'))
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    qubit_list = args.num_qubits
    all_graph_res = dict()

    for num_qubits in qubit_list:
        rng = np.random.default_rng(args.seed)
        graphs = load_shortcode_graphs(num_qubits)
        
        num_edges = 3 * num_qubits//2

        num_graphs = len(graphs)
        
        num_trials = args.num_trials
        # Limit the sample to the requested number of trials.
        if num_graphs > num_trials:
            num_graphs = num_trials
            graphs = rng.choice(graphs, size=num_trials)
        
        delta_t = args.delta_t
        # delta_t = [0.010, 0.02]
        n = args.n
        L_values = args.L_values
        num_L_settings = len(L_values)
        approximation_ratio = np.zeros((num_graphs, num_L_settings, n))

        betas_gdqlc = np.zeros((num_graphs, num_L_settings, n))

        success_probability = np.zeros((num_graphs, num_L_settings, n))

        for i in range(num_graphs):

            if args.weighted:
                # Uniform random weights between zero and the configured upper bound.
                weights = args.weight_max*rng.random((num_edges, ))
            else:
                weights = np.ones(num_edges)

            H_p = maxcut_hamiltonian(graphs[i], weights=weights)
            H_p_sparse = csp.csr_matrix(H_p)

            scores = H_p_sparse.diagonal()
            min_lambda = np.real(cp.min(scores).get())
            print(min_lambda)
            max_indices = cp.where(scores == min_lambda)[0]
            print(max_indices)
            print(scores[:100])

            H_d = maxcut_default_driver(num_qubits)

            H_d_sparse = csp.csr_matrix(H_d)
            
            eta = lambda k, l: 0.1/(cp.log10(k+10) * cp.sqrt(l+1))
            # made it 0.1 to make gain-scaled FALQON
            eta_falqon = lambda k, l: 0.1

            for j in range(num_L_settings):
                
                if j == 0:
                    res_gdqlc = gdqlc(H_p_sparse, H_d_sparse, n=n, L=1, eta=eta_falqon, delta_t=delta_t, max_indices=max_indices)
                else:
                    res_gdqlc = gdqlc(H_p_sparse, H_d_sparse, n=n, L=L_values[j], eta=eta, delta_t=delta_t, max_indices=max_indices)

                approximation_ratio[i, j, :] = res_gdqlc['energy']/min_lambda

                betas_gdqlc[i, j, :] = res_gdqlc['betas']

                success_probability[i, j, :] = res_gdqlc['success_probability']

                print(f'run {i+1} for {num_qubits} qubits with L = {L_values[j]} done')

        # APPROXIMATION RATIO CALC
        average_approximation_ratio = np.average(approximation_ratio, axis=0)
        std_approximation_ratio = np.std(approximation_ratio, axis=0, ddof=0)

        # BETAS CALC
        average_betas = np.average(betas_gdqlc, axis=0)
        std_betas = np.std(betas_gdqlc, axis=0, ddof=0)

        # SUCCESS PROBABILITY CALC
        average_success_probability = np.average(success_probability, axis=0)
        std_success_probability = np.std(success_probability, axis=0, ddof=0)

        # PACKAGE RES
        all_graph_res[num_qubits] = (average_approximation_ratio, std_approximation_ratio,
                                    average_betas, std_betas,
                                    average_success_probability, std_success_probability)


# Generate a timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # Create a filename with the timestamp
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filename = args.output_dir / f"L_sweep_{timestamp}.pkl"
    # Write to the file

    with open(filename, 'wb') as file:
        pickle.dump(all_graph_res, file)
