import cupy as cp
import numpy as np
import cupyx.scipy.sparse as csp
from .arnoldi import expm_multiply_arnoldi
from tqdm import tqdm

def apply_layer(H_p_diag, H_d, phi, beta, delta_t):
    # first apply U_c
    # Compute the exponential of the vector
    res_1 = cp.exp(H_p_diag * -1j * delta_t) * phi

    # then U_d
    res_2 = expm_multiply_arnoldi(-1j * H_d * beta * delta_t, res_1)
    return res_2

def gdqlc(H_p: csp.csr_matrix, H_d: csp.csr_matrix, n=400, L=5, delta_t=0.05, eta=None, gd_cutoff=None, max_indices=None, verbose=False):
    """
    GPU implementation of the GD-QLC update described in https://arxiv.org/pdf/2108.05945.
    It evolves the state under the problem Hamiltonian and a single driver Hamiltonian.
    """
    if gd_cutoff is None:
        gd_cutoff = n
    
    if eta is None:
        eta = lambda k, l: 1/(cp.log10(k+10) * cp.sqrt(l+1))

    # if a target state is provided, we will also provide an success probability to the target state
    # which is just the inner product between the two states
    success_probability = None
    if max_indices is not None:
        success_probability = cp.zeros(n)
        max_indices = cp.asarray(max_indices)
 
    num_qubits = int(np.log2(H_p.shape[0]))

    H_p_diag = H_p.diagonal().ravel()

    phi_0 = cp.ones(2**num_qubits, dtype=cp.complex128)/cp.sqrt(2**num_qubits)

    # measurement operators for A_i(t)
    M = 1j * (H_d @ H_p - H_p @ H_d)

    betas = cp.zeros(n)
    energy = cp.zeros(n)

    phi_in = phi_0.copy()

    for k in tqdm(range(0, n)):
        
        if k < gd_cutoff:

            b = 0.0

            for l in range(0, L):
                phi_k = apply_layer(H_p_diag, H_d, phi_in, b, delta_t)
                
                E=cp.real(cp.vdot(phi_k, H_p @ phi_k))
                    
                w = M @ phi_k
                A_k = cp.vdot(phi_k, w)

                b = b - eta(k, l) * A_k
                
                if verbose == True:
                    print(f'sub_iter = {l}, E_p={E}, A = {A_k}, beta = {b}, lr = {eta(k, l)}')

            betas[k] = b
            phi_k = apply_layer(H_p_diag, H_d, phi_in, b, delta_t)
            # this is the actual energy of the problem we care about
            # < phi_k | H_p | phi_k >
            w = H_p @ phi_k
            energy[k] = cp.real(cp.vdot(phi_k, w))

            # here we calculate the success probability which is the probability of measuring a
            # correct bitstring (possibly more than 1)
            if max_indices is not None:
                success_probability[k] = cp.sum(cp.abs(phi_k[max_indices])**2)

            phi_in = phi_k

    return_package = {
        'energy': energy.get(),
        'betas': betas.get(),
        'last_state': phi_k.get(),
        'success_probability': success_probability.get() if success_probability is not None else None,
    }
        
    return return_package

def sofalqon(H_p: csp.csr_matrix, H_d: csp.csr_matrix, n=400, delta_t=0.05, max_indices=None):
    """
    GPU implementation of SO-FALQON (second-order FALQON), based on https://arxiv.org/pdf/2407.17810.
    """

    # if a target state is provided, we will also provide an success probability to the target state
    # which is just the inner product between the two states
    success_probability = None
    if max_indices is not None:
        success_probability = cp.zeros(n)
        max_indices = cp.asarray(max_indices)
 
    num_qubits = int(np.log2(H_p.shape[0]))

    H_p_diag = H_p.diagonal().ravel()

    phi_0 = cp.ones(2**num_qubits, dtype=cp.complex128)/cp.sqrt(2**num_qubits)

    # measurement operators, M is first order commutator [H_d, H_p]
    M = H_d @ H_p - H_p @ H_d
    M_A = 1j * M
    M_B = 0.5 * (M @ H_d - H_d @ M)
    M_C = M @ H_p - H_p @ M

    betas = cp.zeros(n)
    energy = cp.zeros(n)

    phi_k_min_1 = phi_0.copy()

    for k in tqdm(range(0, n)):

        phi_k = apply_layer(H_p_diag, H_d, phi_k_min_1, betas[k-1], delta_t)
            
        # calculate A_k, B_k, and C_k, and update beta
        w = M_A @ phi_k
        A_k = cp.real(cp.vdot(phi_k, w))

        w = M_B @ phi_k
        B_k = cp.real(cp.vdot(phi_k, w))

        w = M_C @ phi_k
        C_k = cp.real(cp.vdot(phi_k, w))

        beta_k_plus_1 = 0

        beta_k_plus_1_sofalqon = 0

        if cp.allclose(B_k, 0, atol=10**-2) == True:
            beta_k_plus_1_sofalqon = -1 * (A_k + C_k * delta_t)
        elif B_k > 0:
            beta_k_plus_1_sofalqon = -1 * (A_k + delta_t*C_k)/(2 * delta_t * B_k)
        elif B_k < 0:
            beta_k_plus_1_sofalqon = (A_k + delta_t*C_k)/(2 * delta_t * B_k)

        beta_k_plus_1 = beta_k_plus_1_sofalqon
        
        betas[k] = beta_k_plus_1

        # this is the actual energy of the problem we care about
        # < phi_k | H_p | phi_k >
        w = H_p @ phi_k
        energy[k] = cp.real(cp.vdot(phi_k, w))

        # here we calculate the success probability which is the probability of measuring a
        # correct bitstring (possibly more than 1)
        if max_indices is not None:
            success_probability[k] = cp.sum(cp.abs(phi_k[max_indices])**2)

        phi_k_min_1 = phi_k
    
    return_package = {
        'energy': energy.get(),
        'betas': betas.get(),
        'last_state': phi_k.get(),
        'success_probability': success_probability.get() if success_probability is not None else None,
    }
        
    return return_package

def focqs(C_hat: csp.csr_matrix, B_hat: csp.csr_matrix, T=400, delta_t=0.05, beta_zero=1, max_indices=None, verbose=False):
    """
    This function is an implementation of Algorithm 2 in https://arxiv.org/abs/2409.15426
    """

    # increase T by one so number of layers matches other methods
    T += 1

    num_qubits = int(np.log2(C_hat.shape[0]))
    
    # length of the statevector for this many qubits
    vec_len = 2**num_qubits

    # first order commutator [B_hat, C_hat]
    M = B_hat @ C_hat - C_hat @ B_hat

    # initial state, the paper uses varphi_0 for the initial state and here we will replace it with psi_0 to reuse
    # phi for the measurement values as phi and varphi in code are confusing without the symbols
    psi_0 = cp.ones(vec_len, dtype=cp.complex128)/cp.sqrt(vec_len)

    # array to store per layer exp vals
    energy = cp.zeros(T, dtype=cp.float64)

    # if a target state is provided, we will also provide an success probability to the target state
    # which is just the inner product between the two states
    success_probability = None
    if max_indices is not None:
        success_probability = cp.zeros(T, dtype=cp.float64)
        max_indices = cp.asarray(max_indices)

    # control parameter
    u = cp.zeros(T, dtype=cp.float64)

    # big phi and small phi
    PHI = cp.zeros(T, dtype=cp.float64)
    phi = cp.zeros(T, dtype=cp.float64)
    phi_tilde = cp.zeros(T, dtype=cp.float64)

    # I changed this to T-1 (so in python it runs from 0 to T-2) because of indexings (down below we are setting u[i+1])
    for i in tqdm(range(0, T-1)):

        # this loop implements the logic to calculate psi_i
        # we start from psi_0, then we apply each unitary (parameterized by u_k from H_hat_k) successively
        # after the loop finishes, the value in psi_next will be the result of applying H_hat_k for k in range i
        psi_prev = psi_0
        for j in range(0, i+1):
            psi_next = expm_multiply_arnoldi(-1j * delta_t * (u[j] * B_hat + C_hat), psi_prev)
            psi_prev = psi_next
    
        # just renaming to keep consistency, to my knowledge this just adds a new array view without copying the
        # array so its not degrading performance
        psi_i = psi_next

        # exp value of commutator
        w = M @ psi_i
        A_i = cp.vdot(psi_i, w)
        
        # the negative sign is because M is [B_hat, C_hat] and in this line of the algorithm we want [C_hat, B_hat]
        phi[i] = -1j * delta_t * A_i

        u[i+1] = max(0, -phi[i])
        
        psi_tilde_i = expm_multiply_arnoldi(-1j * delta_t * u[i+1] * B_hat, psi_i)

        # exp value of commutator again (for psi_tilde_i)
        w = M @ psi_tilde_i
        A_i = cp.vdot(psi_tilde_i, w)

        # no minus sign this time because the commutator in the expression is [B_hat, C_hat]
        phi_tilde[i] = 1j * delta_t * A_i

        # this one is to i-1 in the paper, but it does not make sense because i itself is from 0 to T and i-1 for i=0 is -1
        # so i'm keeping it at i
        for j in range(0, i):
            PHI[j] = phi[j] + (i - j) * (phi_tilde[j] - phi[j])
            u[j] = u[j] + PHI[j]/(beta_zero * (i - j)**2)

        
        # this is the actual energy of the problem we care about
        # < phi_k | H_p | phi_k >
        # negative sign because for some reason the implementation maximizes instead of minimizing so we flip this sign because earlier
        # we flipped the sign of the problem hamiltonian
        w = C_hat @ psi_i
        energy[i] = -1*cp.real(cp.vdot(psi_i, w))

        # here we calculate the success probability which is the probability of measuring a
        # correct bitstring (possibly more than 1)
        if max_indices is not None:
            success_probability[i] = cp.sum(cp.abs(psi_i[max_indices])**2)

        if verbose == True:
            probability = None if success_probability is None else success_probability[i]
            print(f'iteration {i} done, energy={energy[i]}, u_i={u[i]}, success_probability={probability}')
    
    # u is the same as betas in the other algorithm, we are keeping the 'betas' label here for consistancy
    return_package = {
        'energy': energy.get()[:-1],
        'betas': u.get()[:-1],
        'last_state': psi_i.get(),
        'success_probability': success_probability.get()[:-1] if success_probability is not None else None,
    }
        
    return return_package
