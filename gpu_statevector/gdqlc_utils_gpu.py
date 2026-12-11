import cupy as cp
import cupyx.scipy.sparse as csp

si_0 = csp.csr_matrix(cp.array([[1, 0], [0, 1]], dtype=cp.complex128))
si_1 = csp.csr_matrix(cp.array([[0, 1], [1, 0]], dtype=cp.complex128))
si_2 = csp.csr_matrix(cp.array([[0, -1j], [1j, 0]], dtype=cp.complex128))
si_3 = csp.csr_matrix(cp.array([[1, 0], [0, -1]], dtype=cp.complex128))

SIGMA = (si_0, si_1, si_2, si_3)

def sigma_s_matrix(s):
    """
    returns the sparse matrix representation of a pauli string s. Works with both string representations
    and list representations of Paulis.
    """
    temp = [SIGMA[int(j)] for j in s]
    if len(s) == 1:
        return temp[0]
    
    res = csp.kron(temp[0], temp[1])
    for i in temp[2:]:
        res = csp.kron(res, i, format='csr')

    return res

def num_qubits_for_edges(edges):
    """
    this function calculates how many qubits are needed to represent a graph
    it basically just calculates the largest entry in a list of tuples
    """
    # my god this is a cursed comprehension but whatever, it works
    all_entries = [i for edge in edges for i in edge]
    # +1 since we count from 0
    return max(all_entries) + 1

def maxcut_hamiltonian(edges, weights=None):
    """
    the Hamiltonian for the maxcut problem is 0.5(sum(z_i z_j - I)) where sum is over all edges
    """
    num_qubits = num_qubits_for_edges(edges)
    num_edges = len(edges)

    # if no weights provided assume they all have equal weight
    if weights is None:
        weights = [1 for i in range(num_edges)]
    
    H_p = 0
    
    for i in range(num_edges):
        edge = edges[i]
        weight = weights[i]
        # initialize with all zeros
        s = [0 for i in range(num_qubits)]
        # set index i and j to Z
        s[edge[0]] = 3
        s[edge[1]] = 3
        # convert to a string and add it to H_p
        H_p += 0.5*(weight * sigma_s_matrix(s) - csp.eye(2**num_qubits))

    return H_p

def maxcut_default_driver(num_qubits):
    """
    this function returns the default driver for the maxcut hamiltonian sum(X_i)
    """
    H_d = 0
    for qubit in range(num_qubits):
        s = [0 for i in range(num_qubits)]
        s[qubit] = 1
        H_d += sigma_s_matrix(s)
    return H_d

def max_clique_hamiltonian(A):
    """
    This function returns the max clique hamiltonian for the adjacency matrix A
    """
    num_qubits = A.shape[0]

    H = 0

    # we want edges in the complement graph, so we care when A[i, j] = 0
    for i in range(num_qubits):
        for j in range(i+1, num_qubits):
            if A[i, j] == 0:
                
                # the Z_i Z_j term
                pauli = [0 for i in range(num_qubits)]
                pauli[i] = 3
                pauli[j] = 3
                H += 3 * sigma_s_matrix(pauli)
            
                # the Z_i term
                pauli[i] = 3
                pauli[j] = 0
                H += -3 * sigma_s_matrix(pauli)

                # the Z_j term
                pauli[i] = 0
                pauli[j] = 3
                H += -3 * sigma_s_matrix(pauli)
    
    for i in range(num_qubits):
        pauli = [0 for i in range(num_qubits)]
        pauli[i] = 3
        H += sigma_s_matrix(pauli)

    return H

def min_cover_hamiltonian(A):
    """
    This function returns the minimum vertex cover hamiltonian for the adjacency matrix A
    """
    num_qubits = A.shape[0]

    H = 0

    for i in range(num_qubits):
        for j in range(i+1, num_qubits):
            if A[i, j] == 1:
                
                # the Z_i Z_j term
                pauli = [0 for i in range(num_qubits)]
                pauli[i] = 3
                pauli[j] = 3
                H += 3 * sigma_s_matrix(pauli)
            
                # the Z_i term
                pauli[i] = 3
                pauli[j] = 0
                H += 3 * sigma_s_matrix(pauli)

                # the Z_j term
                pauli[i] = 0
                pauli[j] = 3
                H += 3 * sigma_s_matrix(pauli)
    
    for i in range(num_qubits):
        pauli = [0 for i in range(num_qubits)]
        pauli[i] = 3
        H += -1*sigma_s_matrix(pauli)

    return H
