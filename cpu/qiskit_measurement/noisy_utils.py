from qiskit.circuit import QuantumCircuit, Parameter
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.primitives import StatevectorSampler
from qiskit import transpile
import networkx as nx
import numpy as np
from itertools import combinations
from functools import lru_cache

def maxcut_default_driver(num_qubits):
    """
    this function returns the default driver for the maxcut hamiltonian sum(X_i)
    """
    pauli_ops = []
    for qubit in range(num_qubits):
        s = 'I'*qubit + 'X' + 'I'*(num_qubits-qubit-1)
        # qiskit has qubit 0 as the rightmost qubit so reverse
        s = s[::-1]
        pauli_ops.append((s, 1))
    return SparsePauliOp.from_list(pauli_ops)

def maxcut_hamiltonian(graph: nx.classes.graph.Graph, num_qubits):
    """
    the Hamiltonian for the maxcut problem is 0.5(sum(z_i z_j - I)) where sum is over all edges
    """
    edges = list(graph.edges())
    num_edges = len(edges)

    pauli_ops = []
    
    for i in range(num_edges):
        edge = edges[i]
        # set index i and j to Z, the rest to identity
        s = 'I'*edge[0] + 'Z' + 'I'*(edge[1]-edge[0]-1) + 'Z' + 'I'*(num_qubits - edge[1]-1)
        # qiskit has qubit 0 as the rightmost qubit so reverse
        s = s[::-1]
        pauli_ops.append((s, 0.5))

    # the identity term
    pauli_ops.append(('I'*num_qubits, -num_edges/2))
    return SparsePauliOp.from_list(pauli_ops)

def first_order_commutator(graph: nx.classes.graph.Graph, num_qubits):
    """
    This function returns the first order commutator [H_d, H_p] for the maxcut problem (when the mixer is taken to be the usual X mixer)
    """
    edges = list(graph.edges())
    num_edges = len(edges)

    pauli_ops = []
    
    for i in range(num_edges):
        edge = edges[i]
        # Z_i Y_j
        s_1 = 'I'*edge[0] + 'Z' + 'I'*(edge[1]-edge[0]-1) + 'Y' + 'I'*(num_qubits - edge[1]-1)
        # qiskit has qubit 0 as the rightmost qubit so reverse
        s_1 = s_1[::-1]
        # Y_i Z_j
        s_2 = 'I'*edge[0] + 'Y' + 'I'*(edge[1]-edge[0]-1) + 'Z' + 'I'*(num_qubits - edge[1]-1)
        s_2 = s_2[::-1]

        pauli_ops += [(s_1, -1j), (s_2, -1j)]


    return SparsePauliOp.from_list(pauli_ops)

def second_order_commutator(graph: nx.classes.graph.Graph, num_qubits, term='H_d'):
    """
    This function returns the second order commutator [H_d, [H_d, H_p]] for the maxcut problem (when the mixer is taken to be the usual X mixer)
    """
    edges = list(graph.edges())
    num_edges = len(edges)

    pauli_ops = []
    
    # return [H_d, [H_d, H_p]]
    if term == 'H_d':
        for i in range(num_edges):
            edge = edges[i]
            # Z_i Y_j
            s_1 = 'I'*edge[0] + 'Z' + 'I'*(edge[1]-edge[0]-1) + 'Z' + 'I'*(num_qubits - edge[1]-1)
            # qiskit has qubit 0 as the rightmost qubit so reverse
            s_1 = s_1[::-1]
            # Y_i Z_j
            s_2 = 'I'*edge[0] + 'Y' + 'I'*(edge[1]-edge[0]-1) + 'Y' + 'I'*(num_qubits - edge[1]-1)
            s_2 = s_2[::-1]

            pauli_ops += [(s_1, 4), (s_2, -4)]

    # return [H_p, [H_d, H_p]]
    elif term == 'H_p':
        for v in range(num_qubits):

            # get neighbors
            neighbors = set(graph.neighbors(v))

            # add first term
            s = 'I'*v + 'X' + 'I'*(num_qubits-v-1)
            # qiskit has qubit 0 as the rightmost qubit so reverse
            s = s[::-1]
            pauli_ops.append((s, -1*len(neighbors)))

            # now for every pair in neighbors add the second term
            neighbor_pairs = list(combinations(neighbors, 2))

            for pair in neighbor_pairs:
                s = ['I' for _ in range(num_qubits)]
                s[v] = 'X'
                s[pair[0]] = 'Z'
                s[pair[1]] = 'Z'
                s = "".join(s)
                s = s[::-1]
                
                pauli_ops.append((s, -2))

    return SparsePauliOp.from_list(pauli_ops)

def apply_basis_rotation(circuit, pauli_string):
    """Adds gates to rotate qubits into the correct measurement basis."""
    for i, char in enumerate(reversed(pauli_string)):
        if char == "X":
            circuit.h(i)
        elif char == "Y":
            circuit.sdg(i)
            circuit.h(i)
        # 'Z' and 'I' need no rotation
    return circuit

def calculate_expectation(counts, pauli_term):
    """
    Calculates <P> for a single Pauli string from a Counts dictionary.
    pauli_term: e.g., "IZ" (Z on Q0, I on Q1)
    counts: e.g., {"01": 500, "11": 524}
    """
    total_shots = sum(counts.values())
    weighted_sum = 0
    
    for bitstring, count in counts.items():

        # Find the parity of the bits where the Pauli isn't 'I'
        ones_count = 0
        for i, char in enumerate(pauli_term):
            if char != "I" and bitstring[i] == "1":
                ones_count += 1
        
        # parity
        eigenvalue = 1 if (ones_count % 2 == 0) else -1
        
        # add to the running average
        weighted_sum += eigenvalue * (count / total_shots)

    return weighted_sum

def get_group_rotation_head(group_list):
    """
    Input: ["IX", "XI", "XX"]
    Output: "XX"
    """
    # Start with all identities
    n_qubits = len(group_list[0])
    head = ["I"] * n_qubits
    
    for pauli in group_list:
        for i, char in enumerate(pauli):
            if char != "I":
                head[i] = char # Replace I with X, Y, or Z
    
    return "".join(head)


@lru_cache(maxsize=256)
def _group_commuting_paulis(pauli_labels):
    """Cache qubit-wise commuting groups for repeated operator measurements."""
    return SparsePauliOp(list(pauli_labels)).group_commuting(qubit_wise=True)


@lru_cache(maxsize=256)
def _hamiltonian_measurement_data(terms):
    """Cache identity offsets and non-identity labels for a Hamiltonian."""
    constant = 0.0
    labels = []
    for label, real, _imag in terms:
        if all(char == 'I' for char in label):
            constant += real
        else:
            labels.append(label)
    return constant, tuple(labels)

def measure_hamiltonians(base_circuit, hamiltonians, backend, use_statevector_sampler=True, shots=1024, divide_shots=True):
    """
    Executes measurements for a list of Hamiltonians using the minimum number of circuits.
    hamiltonians: List of SparsePauliOp objects
    """
    # if we only get a single hamiltonian then just convert it to a list
    if isinstance(hamiltonians, SparsePauliOp):
        hamiltonians = [hamiltonians]
    
    # this part separates all identity terms if there are any
    unique_paulis = set()
    h_constants = []
    
    for h in hamiltonians:
        terms = tuple(
            (label, float(coeff.real), float(coeff.imag))
            for label, coeff in h.label_iter()
        )
        const, labels = _hamiltonian_measurement_data(terms)
        unique_paulis.update(labels)
        h_constants.append(const)

    # here we separate all paulis into commuting groups
    groups = _group_commuting_paulis(tuple(sorted(unique_paulis)))
    
    all_meas_circs = []
    group_labels = []

    for group in groups:
        # now we prepare the circuit
        basis = group.paulis.to_labels()[0] # Use first term as basis
        group_labels.append(basis)

        # reduce all strings in group to a single string that has all non-identity components combined
        pauli_list = [pauli.to_label() for pauli in group.paulis]
        basis = get_group_rotation_head(pauli_list)
        
        # apply the basis rotation for relevant qubits
        meas_qc = base_circuit.copy()
        apply_basis_rotation(meas_qc, basis)
        meas_qc.measure_all()
        
        # transpile the circuits

        if use_statevector_sampler:
            # For the simulator, we just transpile to ensure 
            # standard gates are used, but no specific hardware target
            t_qc = transpile(meas_qc, optimization_level=3)
        else:
            # For the real hardware
            # i set optimization_level to 1 because ionq wants it that way
            t_qc = transpile(
                meas_qc, 
                backend=backend, 
                optimization_level=1
            )
        all_meas_circs.append(t_qc)


    pauli_expectations = {}
    
    num_circuits = len(all_meas_circs)

    # based on the flag we divide the budget between the circuits
    if divide_shots == True:
        shots = shots//num_circuits

    # perform the measurements
    if use_statevector_sampler:
        sampler = StatevectorSampler()
        
        pubs = [(qc, None, shots) for qc in all_meas_circs]
        job = sampler.run(pubs)
        result = job.result()
        
        for i, label in enumerate(group_labels):
            counts = result[i].data.meas.get_counts()
            # Calculate <P> for every Pauli string in this specific group
            for p_string in groups[i].paulis.to_labels():
                pauli_expectations[p_string] = calculate_expectation(counts, p_string)
    else:
        job = backend.run(all_meas_circs, shots=shots)
        result = job.result()
        
        for i, label in enumerate(group_labels):
            counts = result.get_counts(i)
            for p_string in groups[i].paulis.to_labels():
                pauli_expectations[p_string] = calculate_expectation(counts, p_string)

    # reconstruct exp vals
    final_energies = []
    for idx, h in enumerate(hamiltonians):
        energy = h_constants[idx] # Start with the pre-calculated constant
        for label, coeff in h.label_iter():
            if not all(c == 'I' for c in label):
                energy += coeff.real * pauli_expectations[label]
        final_energies.append(energy)

    return final_energies

def gdqlc_manual(graph: nx.classes.graph.Graph, num_qubits:int, delta_t: float, num_layers: int, L: int, eta, backend, shots=1024, divide_shots=True, verbose=False, energy_shots=1024, driver_offset=0.01, use_statevector_sampler=True):
    """
    this function is a low level implementation of https://arxiv.org/pdf/2602.12387 that aims to get as close to the bare metal of qiskit as possible
    it manually selects which measurements to perform and where in an efficient way using pauli groupings. inside measure_hamiltonians its possible
    to alter transpilation settings to achieve more fine tuned control over the circuits.
    energy_shots controls the separate measurements used to record each layer's energy.
    driver_offset is the constant added to each parameterized driver evolution time.
    """
    if divide_shots:
        shots = shots//L

    circuit = QuantumCircuit(num_qubits)
    # initial state, the |+> state on every qubit
    circuit.h(circuit.qubits)

    # we negate the hamiltonians for implementation reasons
    H_d = -1*maxcut_default_driver(num_qubits)
    H_p = maxcut_hamiltonian(graph, num_qubits)
    first_order = 1j*(H_d @ H_p - H_p @ H_d)
    first_order = first_order.simplify()
    # -1j cancels the 1j above
    second_order = -1j*(H_d @ first_order - first_order @ H_d)
    second_order = second_order.simplify()
    

    betas_symbols = []
    betas_array = [] # Records each value of beta_k
    energies = [] # Records the value of the cost function at each step

    for k in range(num_layers):

        # first start with zero
        beta = 0
        betas_array.append(beta)
        betas_symbols.append(Parameter(f'β_{k}'))
        scaled_symbol = delta_t*betas_symbols[k] + driver_offset

        # add new gates to the circuit
        circuit.append(PauliEvolutionGate(H_d, time=scaled_symbol), range(num_qubits))
        circuit.append(PauliEvolutionGate(H_p, time=delta_t), range(num_qubits))
    
        for l in range(L):

            # 2. Map the names to the values
            # base_circuit.parameters gives you the list of Parameter objects in the circuit
            parameters_dict = dict(zip(betas_symbols, betas_array))
            bound_circuit = circuit.assign_parameters(parameters_dict)

            A = 0
            B = 0
            # if L == 1 then measuring B (the second order commutator) won't matter
            if L == 1:
                A, = measure_hamiltonians(bound_circuit, first_order, backend, shots=shots,
                                          use_statevector_sampler=use_statevector_sampler)
            else:
                # scaled the number of shots so the total shot budget is the same
                A, B = measure_hamiltonians(bound_circuit, [first_order, second_order], backend, shots=shots,
                                            use_statevector_sampler=use_statevector_sampler)

            # first iteration beta = 0 and we get the regular falqon update rule (scaled by eta(k, l))
            beta = beta * (1 + eta(k, l) * delta_t * B) - eta(k, l) * A

            # update the arra
            betas_array[-1] = beta
            
            # collect stats
            energy, = measure_hamiltonians(bound_circuit, H_p, backend, shots=energy_shots,
                                           use_statevector_sampler=use_statevector_sampler)

            if verbose == True:
                print(f'GD-QLC/FALQON | layer {k+1}/{num_layers} inner step {l+1}/{L} done | beta = {np.real(beta):.4f}, energy = {energy:.4f}')

        # then final update
        betas_array[-1] = np.real(beta)

        # this call measures the expectation of the cost hamiltonian
        energies.append(energy)

    return betas_array, energies

def sofalqon_manual(graph: nx.classes.graph.Graph, num_qubits:int, delta_t: float, num_layers: int, backend, shots=1024, verbose=False, energy_shots=1024, driver_offset=0.01, use_statevector_sampler=True):
    """
    this function is a low level implementation of https://journals.aps.org/prresearch/pdf/10.1103/PhysRevResearch.7.013035
    energy_shots controls the separate measurements used to record each layer's energy.
    driver_offset is the constant added to each parameterized driver evolution time.
    """

    circuit = QuantumCircuit(num_qubits)
    # initial state, the |+> state on every qubit
    circuit.h(circuit.qubits)

    # we negate the hamiltonians for implementation reasons
    H_d = -1*maxcut_default_driver(num_qubits)
    H_p = maxcut_hamiltonian(graph, num_qubits)
    # we first need the commutator itself
    first_order = H_d @ H_p - H_p @ H_d
    first_order = first_order.simplify()
    second_order_H_d = 0.5*(first_order @ H_d - H_d @ first_order)
    second_order_H_d = second_order_H_d.simplify()
    second_order_H_p = first_order @ H_p - H_p @ first_order
    second_order_H_p = second_order_H_p.simplify()
    # now we add the complex scalar to the first order commutator to get i[H_d, H_p]
    first_order = 1j*first_order

    betas_symbols = []
    betas_array = [] # Records each value of beta_k
    energies = [] # Records the value of the cost function at each step

    for k in range(num_layers):

        # first start with zero
        beta = 0
        betas_array.append(beta)
        betas_symbols.append(Parameter(f'β_{k}'))
        scaled_symbol = delta_t*betas_symbols[k] + driver_offset

        # add new gates to the circuit
        circuit.append(PauliEvolutionGate(H_d, time=scaled_symbol), range(num_qubits))
        circuit.append(PauliEvolutionGate(H_p, time=delta_t), range(num_qubits))

        # 2. Map the names to the values
        # base_circuit.parameters gives you the list of Parameter objects in the circuit
        parameters_dict = dict(zip(betas_symbols, betas_array))
        bound_circuit = circuit.assign_parameters(parameters_dict)

        A, B, C = measure_hamiltonians(bound_circuit, [first_order, second_order_H_d, second_order_H_p], backend,
                                       shots=shots, use_statevector_sampler=use_statevector_sampler)

        beta = 0

        if np.allclose(B, 0, atol=10**-2) == True:
            beta = -1 * (A + C * delta_t)
        elif B > 0:
            beta = -1 * (A + delta_t*C)/(2 * delta_t * B)
        elif B < 0:
            beta = (A + delta_t*C)/(2 * delta_t * B)
        
        # update the array
        betas_array[-1] = np.real(beta)
        
        # collect stats
        energy, = measure_hamiltonians(bound_circuit, H_p, backend, shots=energy_shots,
                                       use_statevector_sampler=use_statevector_sampler)

        if verbose == True:
            print(f'SO-FALQON | layer {k+1}/{num_layers} complete | beta = {np.real(beta):.4f}, energy = {energy:.4f}')

        # this call measures the expectation of the cost hamiltonian
        energies.append(energy)

    return betas_array, energies

def focqs_manual(graph: nx.classes.graph.Graph, num_qubits:int, delta_t: float, num_layers: int, backend, beta_zero=10, shots=1024, divide_shots=True, verbose=False, energy_shots=1024, use_statevector_sampler=True):
    """
    this function is a low level implementation of https://arxiv.org/pdf/2409.15426
    energy_shots controls the separate measurements used to record each layer's energy.
    """

    # focqs has two calls to measure and we split the shot budget between them
    if divide_shots:
        shots = shots//2

    # we negate the hamiltonians for implementation reasons
    B_hat = -1*maxcut_default_driver(num_qubits)
    C_hat = maxcut_hamiltonian(graph, num_qubits)
    
    first_order = 1j*(B_hat @ C_hat - C_hat @ B_hat)
    first_order = first_order.simplify()
    
    # big phi and small phi
    PHI = np.zeros(num_layers, dtype=np.float64)
    phi = np.zeros(num_layers, dtype=np.float64)
    phi_tilde = np.zeros(num_layers, dtype=np.float64)
    
    # control parameter
    u = np.zeros(num_layers, dtype=np.float64)
    
    energies = [] # Records the value of the cost function at each step

    for i in range(0, num_layers-1):

        # initialize the circuit from scratch
        circuit = QuantumCircuit(num_qubits)
        # initial state, the |+> state on every qubit
        circuit.h(circuit.qubits)

        # this loop implements the logic to calculate psi_i
        # we start from psi_0, then we apply each unitary (parameterized by u_k from H_hat_k) successively
        for j in range(0, i+1):
            
            H_hat_j = u[j] * B_hat + C_hat
            H_hat_j = H_hat_j.simplify()
            # add new gates to the circuit
            circuit.append(PauliEvolutionGate(H_hat_j, time=delta_t), range(num_qubits))
            
        # exp value of commutator
        A, = measure_hamiltonians(circuit, first_order, backend, shots=shots,
                                  use_statevector_sampler=use_statevector_sampler)
        phi[i] = delta_t * A

        u[i+1] = max(0, -phi[i])

        # now apply an extra gate for phi_tilde
        circuit.append(PauliEvolutionGate(u[i+1] * B_hat, time=delta_t), range(num_qubits))
        
        A, = measure_hamiltonians(circuit, first_order, backend, shots=shots,
                                  use_statevector_sampler=use_statevector_sampler)
        # exp value of commutator again
        phi_tilde[i] = -1 * delta_t * A

        
        # this one is to i-1 in the paper, but it does not make sense because i itself is from 0 to T and i-1 for i=0 is -1
        # so i'm keeping it at i
        for j in range(0, i):
            PHI[j] = phi[j] + (i - j) * (phi_tilde[j] - phi[j])
            u[j] = u[j] + PHI[j]/(beta_zero * (i - j)**2)

        # collect stats
        energy, = measure_hamiltonians(circuit, C_hat, backend, shots=energy_shots,
                                       use_statevector_sampler=use_statevector_sampler)

        if verbose == True:
            print(f'FOCQS | layer {i+1}/{num_layers} complete | u[{i}] = {np.real(u[i]):.4f}, energy = {energy:.4f}')

        # this call measures the expectation of the cost hamiltonian
        energies.append(energy)

    return u[:-1], energies
