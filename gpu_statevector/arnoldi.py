import cupy as cp
from scipy.linalg import expm

def arnoldi_iteration(A, v, k):
    """
    A: CuPy sparse matrix (CSR format recommended)
    v: Initial CuPy vector (N,)
    k: Number of iterations (subspace size)
    """
    n = A.shape[0]
    # Use complex128 for Hamiltonians to avoid precision drift
    dtype = cp.complex128 if cp.iscomplexobj(A) else cp.float64
    
    # V stores the orthonormal basis (N x k)
    V = cp.zeros((n, k), dtype=dtype)
    # H stores the Hessenberg matrix (k x k)
    H = cp.zeros((k, k), dtype=dtype)
    
    # Initialize first vector
    v_norm = cp.linalg.norm(v)
    if v_norm == 0:
        raise ValueError("Initial vector v cannot be the zero vector.")
    
    V[:, 0] = (v / v_norm).ravel()
    
    for j in range(k - 1):
        # 1. SpMV: Compute next candidate vector
        # .ravel() ensures w is (N,) and prevents broadcasting bugs
        w = (A @ V[:, j]).ravel()
        
        # 2. Modified Gram-Schmidt Orthogonalization
        # Orthogonalize w against all previous columns of V
        for i in range(j + 1):
            H[i, j] = cp.vdot(V[:, i], w)
            w -= H[i, j] * V[:, i]
        
        # 3. Normalization (Sub-diagonal element)
        beta = cp.linalg.norm(w)
        
        # Check for "Lucky Breakdown" (subspace is invariant)
        if beta < 1e-12:
            return V[:, :j+1], H[:j+1, :j+1]
        
        H[j+1, j] = beta
        V[:, j+1] = w / beta
        
    return V, H

def expm_multiply_arnoldi(A, v, k=30):
    """
    Computes exp(A) @ v using Krylov subspace projection.
    """
    v_norm = cp.linalg.norm(v)
    
    # 1. Run Arnoldi to get basis V and Hessenberg H
    V, H = arnoldi_iteration(A, v, k)
    
    # 2. Compute exp(H * t) 
    # Since H is very small (e.g., 30x30), we do this on the CPU
    H_cpu = cp.asnumpy(H)
    exp_H_cpu = expm(H_cpu)
    
    # 3. Map back to GPU
    exp_H = cp.array(exp_H_cpu)
    
    # 4. Final reconstruction: V * exp(H) * (v_norm * e1)
    # This is equivalent to taking the first column of exp(H) and multiplying by V
    first_col_exp_H = exp_H[:, 0]
    result = V @ (v_norm * first_col_exp_H)
    
    return result
