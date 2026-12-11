import cupy as cp
import numpy as np
import cupyx.scipy.sparse as csp
from .gdqlc_utils_gpu import maxcut_hamiltonian, maxcut_default_driver
from .gdqlc import gdqlc, sofalqon
from graph_utils import load_shortcode_graphs
from datetime import datetime
import pickle
import argparse
from pathlib import Path


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Sweep the timestep for GD-QLC, FALQON, and SO-FALQON on Max-Cut graphs")
    parser.add_argument('--num_qubits', nargs='+', type=int, default=[18])
    parser.add_argument('--delta_t', nargs='+', type=float, default=[0.01, 0.03, 0.05, 0.07, 0.10])
    parser.add_argument('--n', type=int, default=1000, help="Number of layers")
    parser.add_argument('--L', type=int, default=7, help="GD steps per layer")
    parser.add_argument('--num_trials', type=int, default=40)
    parser.add_argument('--output_dir', type=Path, default=Path('numerical_results'))
    parser.add_argument('--seed', type=int, default=None)
    args = parser.parse_args()

    qubit_list = args.num_qubits
    all_graph_res = dict()
    
    delta_t_values = args.delta_t
    num_t_trials = len(delta_t_values)
    n = args.n
    L = args.L
    num_trials = args.num_trials

    rng = np.random.default_rng(args.seed)

    for num_qubits in qubit_list:

        graphs = load_shortcode_graphs(num_qubits)
        num_edges = 3 * num_qubits//2
        num_graphs = len(graphs)
        
        if num_graphs < num_trials:
            num_trials = num_graphs
            graphs = rng.choice(graphs, size=num_trials)

        approximation_ratio_gdqlc = np.zeros((num_trials, num_t_trials, n))
        approximation_ratio_falqon = np.zeros((num_trials, num_t_trials, n))
        approximation_ratio_sofalqon = np.zeros((num_trials, num_t_trials, n))

        betas_gdqlc = np.zeros((num_trials, num_t_trials, n))
        betas_falqon = np.zeros((num_trials, num_t_trials, n))
        betas_sofalqon = np.zeros((num_trials, num_t_trials, n))
        
        success_probability_gdqlc = np.zeros((num_trials, num_t_trials, n))
        success_probability_falqon = np.zeros((num_trials, num_t_trials, n))
        success_probability_sofalqon = np.zeros((num_trials, num_t_trials, n))

        H_d = maxcut_default_driver(num_qubits)
        H_d_sparse = csp.csr_matrix(H_d)
        
        weights = np.ones(num_edges)
    
        for i in range(num_trials):

            H_p = maxcut_hamiltonian(graphs[i], weights=weights)
            H_p_sparse = csp.csr_matrix(H_p)
            
            scores = H_p_sparse.diagonal()
            min_lambda = np.real(cp.min(scores).get())
            max_indices = cp.where(scores == min_lambda)[0]
            
            eta = lambda k, l: 0.1/(cp.log10(k+10) * cp.sqrt(l+1))
            eta_falqon = lambda k, l: 1.0

            for j in range(num_t_trials):
            
                res_sofalqon = sofalqon(H_p_sparse, H_d_sparse, n=n, delta_t=delta_t_values[j], max_indices=max_indices)
                res_gdqlc = gdqlc(H_p_sparse, H_d_sparse, n=n, L=L, eta=eta, delta_t=delta_t_values[j], max_indices=max_indices)
                res_falqon = gdqlc(H_p_sparse, H_d_sparse, n=n, L=1, eta=eta_falqon, delta_t=delta_t_values[j], max_indices=max_indices)

                approximation_ratio_gdqlc[i, j, :] = res_gdqlc['energy']/min_lambda
                approximation_ratio_falqon[i, j, :] = res_falqon['energy']/min_lambda
                approximation_ratio_sofalqon[i, j, :] = res_sofalqon['energy']/min_lambda

                betas_gdqlc[i, j, :] = res_gdqlc['betas']
                betas_falqon[i, j, :] = res_falqon['betas']
                betas_sofalqon[i, j, :] = res_sofalqon['betas']

                success_probability_gdqlc[i, j, :] = res_gdqlc['success_probability']
                success_probability_falqon[i, j, :] = res_falqon['success_probability']
                success_probability_sofalqon[i, j, :] = res_sofalqon['success_probability']

                print(f'run {i+1} for {num_qubits} qubits with delta t = {delta_t_values[j]} done')

        # APPROXIMATION RATIO CALC
        gdqlc_average_approximation_ratio = np.average(approximation_ratio_gdqlc, axis=0)
        gdqlc_std_approximation_ratio = np.std(approximation_ratio_gdqlc, axis=0, ddof=0)

        falqon_average_approximation_ratio = np.average(approximation_ratio_falqon, axis=0)
        falqon_std_approximation_ratio = np.std(approximation_ratio_falqon, axis=0, ddof=0)

        sofalqon_average_approximation_ratio = np.average(approximation_ratio_sofalqon, axis=0)
        sofalqon_std_approximation_ratio = np.std(approximation_ratio_sofalqon, axis=0, ddof=0)

        # BETAS CALC
        gdqlc_average_betas = np.average(betas_gdqlc, axis=0)
        gdqlc_std_betas = np.std(betas_gdqlc, axis=0, ddof=0)

        falqon_average_betas = np.average(betas_falqon, axis=0)
        falqon_std_betas = np.std(betas_falqon, axis=0, ddof=0)

        sofalqon_average_betas = np.average(betas_sofalqon, axis=0)
        sofalqon_std_betas = np.std(betas_sofalqon, axis=0, ddof=0)

        # SUCCESS PROBABILITY CALC
        gdqlc_average_success_probability = np.average(success_probability_gdqlc, axis=0)
        gdqlc_std_success_probability = np.std(success_probability_gdqlc, axis=0, ddof=0)

        falqon_average_success_probability = np.average(success_probability_falqon, axis=0)
        falqon_std_success_probability = np.std(success_probability_falqon, axis=0, ddof=0)

        sofalqon_average_success_probability = np.average(success_probability_sofalqon, axis=0)
        sofalqon_std_success_probability = np.std(success_probability_sofalqon, axis=0, ddof=0)

        # PACKAGE RES
        all_graph_res[num_qubits] = (gdqlc_average_approximation_ratio, gdqlc_std_approximation_ratio,
                                     falqon_average_approximation_ratio, falqon_std_approximation_ratio,
                                     sofalqon_average_approximation_ratio, sofalqon_std_approximation_ratio,
                                     gdqlc_average_betas, gdqlc_std_betas,
                                     falqon_average_betas, falqon_std_betas,
                                     sofalqon_average_betas, sofalqon_std_betas,
                                     gdqlc_average_success_probability, gdqlc_std_success_probability,
                                     falqon_average_success_probability, falqon_std_success_probability,
                                     sofalqon_average_success_probability, sofalqon_std_success_probability)


    # Generate a timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # Create a filename with the timestamp
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filename = args.output_dir / f"delta_t_{timestamp}.pkl"

    with open(filename, 'wb') as file:
        pickle.dump(all_graph_res, file)

