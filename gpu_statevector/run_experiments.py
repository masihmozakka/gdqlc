import cupy as cp
import numpy as np
import cupyx.scipy.sparse as csp
from .gdqlc_utils_gpu import maxcut_hamiltonian, maxcut_default_driver, max_clique_hamiltonian, min_cover_hamiltonian
from .gdqlc import gdqlc, sofalqon, focqs
from graph_utils import load_shortcode_graphs
from datetime import datetime
import pickle
import argparse
import networkx as nx
from pathlib import Path

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Calculations for https://arxiv.org/pdf/2602.12387")
    parser.add_argument("problem", choices=("maxcut", "weightedmaxcut", "mincover", "maxclique"),
                        help="Problem to solve")
    parser.add_argument("--delta_t", type=float, default=0.05, help="Timestep (default: 0.05)")
    parser.add_argument("--n", type=int, default=400, help="Number of layers (default: 400)")
    parser.add_argument("--L", type=int, default=5, help="Gradient descent steps per layer (default: 5)")
    parser.add_argument("--num_runs", type=int, default=10,
                        help="Number of graphs to average for each qubit count and method (default: 10)")
    parser.add_argument('--methods', nargs='+', default=['gdqlc', 'falqon', 'sofalqon', 'focqs'],
                        choices=('gdqlc', 'falqon', 'sofalqon', 'focqs'),
                        help="Methods to run")
    parser.add_argument('--num_qubits', nargs='+', type=int, default=[6],
                        help="Qubit counts to run (default: 6)")
    parser.add_argument('--output_dir', type=Path, default=Path('numerical_results'),
                        help="Directory for result files")
    parser.add_argument('--seed', type=int, default=None,
                        help="Optional random seed for graph and weight sampling")
    parser.add_argument('--edge_probability', type=float, default=0.5,
                        help="Edge probability for generated Erdős–Rényi graphs")
    parser.add_argument('--attachment_count', type=int, default=3,
                        help="Attachment count for generated Barabási–Albert graphs")
    parser.add_argument('--weight_max', type=float, default=2.0,
                        help="Upper bound for uniform random Max-Cut edge weights")

    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    
    qubit_list = args.num_qubits

    all_graph_res = dict()
    
    method_list = args.methods
    delta_t = args.delta_t
    n = args.n
    L = args.L
    num_runs = args.num_runs

    # first we divide work by the number of qubits
    for num_qubits in qubit_list:

        # here we decide which set of graphs we need depending on the problem. The output of this match
        # statement is a list of graphs of the desired number of qubits which can then be solved later
        match args.problem:
            case 'maxcut' | 'weightedmaxcut':

                graphs = load_shortcode_graphs(num_qubits)
                num_edges = 3 * num_qubits//2
                num_graphs = len(graphs)
                
                # if we want more runs than there are graphs, force number of runs down to the number
                # of graphs, in this case we don't need to randomly pick
                if num_graphs < num_runs:
                    num_runs = num_graphs

                else:
                    graphs = rng.choice(graphs, size=num_runs)

            case 'maxclique':
                graphs = [nx.erdos_renyi_graph(num_qubits, args.edge_probability,
                                               seed=int(rng.integers(0, 2**32)))
                          for _ in range(num_runs)]

            case 'mincover':
                graphs = [nx.barabasi_albert_graph(num_qubits, args.attachment_count,
                                                   seed=int(rng.integers(0, 2**32)))
                          for _ in range(num_runs)]
                
        # this is constant throughout the calculations and only changes with qubit count
        H_d = maxcut_default_driver(num_qubits)
        
        # for each method we will solve each graph using that method and aggregate the results
        # in the three all zeros matrices defined below
        for method in method_list:
            
            approximation_ratio = np.zeros((num_runs, n))
            betas = np.zeros((num_runs, n))      
            success_probability = np.zeros((num_runs, n))

            # here we take each graph and solve it for that method and get the result
            for i in range(num_runs):
                
                graph = graphs[i]

                # the output of this match statement is the problem hamiltonian corresponding to
                # graphs[i] which will then be fed to the appropriate method
                match args.problem:
                    case 'maxcut' | 'weightedmaxcut':
                        
                        weights = np.ones(num_edges)
                        if args.problem == 'weightedmaxcut':
                            weights = args.weight_max*rng.random((num_edges, ))
                        
                        H_p = maxcut_hamiltonian(graph, weights=weights)

                    case 'maxclique':

                        A = nx.adjacency_matrix(graph)
                        H_p = max_clique_hamiltonian(A)

                    case 'mincover':
                        
                        A = nx.adjacency_matrix(graph)
                        H_p = min_cover_hamiltonian(A)
                        
                # this is to keep track of the approximation ratio and success probability
                scores = H_p.diagonal()
                min_lambda = np.real(cp.min(scores).get())
                max_indices = cp.where(scores == min_lambda)[0]

                # in this match statement we selectively solve the provided problem hamiltonian based on which
                # method we have.
                match method:
                    case 'gdqlc':
                        eta = lambda k, l: 0.1/(cp.log10(k+10) * cp.sqrt(l+1))
                        res = gdqlc(H_p, H_d, n=n, L=L, eta=eta, delta_t=delta_t, max_indices=max_indices)
                    
                    case 'falqon':
                        eta_falqon = lambda k, l: 1.0
                        res = gdqlc(H_p, H_d, n=n, L=1, eta=eta_falqon, delta_t=delta_t, max_indices=max_indices)
                    
                    case 'sofalqon':
                        res = sofalqon(H_p, H_d, n=n, delta_t=delta_t, max_indices=max_indices)
                    
                    case 'focqs':            
                        # negative sign because this implementation maximizes instead of minimize so we negate H_p
                        res = focqs(-1*H_p, H_d, T=n, delta_t=delta_t, beta_zero=10, max_indices=max_indices)
            
                # after we have solved the problem hamiltonian, here we update the corresponding rows in the overall
                # output matrices
                approximation_ratio[i, :] = res['energy']/min_lambda
                betas[i, :] = res['betas']
                success_probability[i, :] = res['success_probability']

                print(f'run {i+1} for {num_qubits} qubits and method={method} done')

            # now that we have run our method num_run times for each graph, we update the dictionary with the resulting
            # averages and standard deviations. Then we move on to the next method and qubits combo.
            
            # APPROXIMATION RATIO CALC
            average_approximation_ratio = np.average(approximation_ratio, axis=0)
            std_approximation_ratio = np.std(approximation_ratio, axis=0, ddof=0)

            # BETAS CALC
            average_betas = np.average(betas, axis=0)
            std_betas = np.std(betas, axis=0, ddof=0)

            # SUCCESS PROBABILITY CALC
            average_success_probability = np.average(success_probability, axis=0)
            std_success_probability = np.std(success_probability, axis=0, ddof=0)

            # PACKAGE RES
            all_graph_res[(num_qubits, method)] = (average_approximation_ratio, std_approximation_ratio,
                                                   average_betas, std_betas,
                                                   average_success_probability, std_success_probability)


    # Generate a timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # Create a filename with the timestamp
    args.output_dir.mkdir(parents=True, exist_ok=True)
    filename = args.output_dir / f"{args.problem}_{timestamp}.pkl"
    # Write to the file

    with open(filename, 'wb') as file:
        pickle.dump(all_graph_res, file)
