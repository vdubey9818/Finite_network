import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from concurrent.futures import ProcessPoolExecutor
import os
import time

start_time = time.time()

# ==============================================================================
# 1. Model Parameters & Payoff Matrix Definition (3x3 game)
# ==============================================================================
N = 50
k = 6
omega = 0.005
dt = 1e-3
max_steps = 1000000

# Payoff matrix A[i,j] = a_{i+1,j+1}
A = np.array([[2.0, 1.0, 3.0],
              [3.0, 2.0, 1.0],
              [1.0, 3.0, 2.0]])

a11,a12,a13 = A[0,0],A[0,1],A[0,2]
a21,a22,a23 = A[1,0],A[1,1],A[1,2]
a31,a32,a33 = A[2,0],A[2,1],A[2,2]

#------------------------------------------------------
#matrix quantities
#------------------------------------------------------
# b_ij = (a_ij + a_ii - a_jj - a_ji)/(k-2), b_ii = 0
Bmat = np.zeros((3,3))
for i in range(3):
    for j in range(3):
        Bmat[i,j] = (A[i,j]+A[i,i]-A[j,j]-A[j,i])/(k-2)

b12,b13 = Bmat[0,1], Bmat[0,2]
b21,b23 = Bmat[1,0], Bmat[1,2]
b31,b32 = Bmat[2,0], Bmat[2,1]

C = np.zeros((3,3))
for i in range(3):
    for j in range(3):
        C[i,j] = (-(k-2)*A[i,j]+(k-2)*A[i,i]-k*A[j,j]+k*A[j,i])/(k*(k-2))

D = np.zeros((3,3))
for i in range(3):
    for j in range(3):
        D[i,j] = (-(k-2)*A[i,j]+(5*k-6)*A[i,i]-(3*k-2)*A[j,j]-(k-2)*A[j,i])/((k-2)*(3*k-2))

diagA = np.diag(A)
sigma_A = A[0,0] + A[1,1] + A[0,1] + A[1,0]

# ==============================================================================
# 2. Theoretical drift and diffusion (from user-supplied formulas)
# ==============================================================================
def a_hat_theory(x1, x2):
    x3 = 1 - x1 - x2
    xvec = np.array([x1, x2, x3])
    f = A @ xvec
    g = Bmat @ xvec
    phi = xvec @ f
    pref = omega*((k-2)**2/(k-1))
    return pref*xvec*(f + g - phi)

def B_hat_theory(x1, x2):
    x3 = 1.0 - x1 - x2
    xvec = np.array([x1, x2, x3])
    f = A @ xvec
    phi = xvec @ f
    h = xvec @ A

    psi = C @ xvec

    xi = D @ xvec

    def G(z):
        return ((-x1*z[0]-x2*z[1]+x3*z[2])+(k-2)*(-x1**2*z[0]-x2**2*z[1]+x3**2*z[2]))

    OMEGA_k = (k-1)*(2*x1+2*x2-1)-2*k*x1*x2
    pref0 = 2*(k-2)/(k-1)
    pref1 = ((k-2)**2)/(k-1)**2

    B11 = pref0*x1*(1-x1)+omega*pref1*(k*x1*(f[0]+psi[0]-phi)
            +(3*k-2)*x1**2*(phi-f[0]-xi[0]))
    B22 = pref0*x2*(1-x2)+omega*pref1*(k*x2*(f[1]+psi[1]-phi)
            +(3*k-2)*x2**2*(phi-f[1]-xi[1]))

    psi_a = x1*A[0,0]+x2*A[1,1]+x3*A[2,2]
    term1 = ((k-2)*phi+psi_a)*OMEGA_k
    term2 = (k-1)*G(f)
    term3 = G(diagA)
    term4 = -G(h)
    term5 = 2*(k-1)*x1*x2*((k-2)*(f[0] + f[1]) + sigma_A)
    B12 = -pref0*x1*x2 -(k-2)/(2*(k-1)**2)*omega*(term1+term2+term3+term4+term5)
    return B11/N, B22/N, B12/N

# ==============================================================================
# 3. Analytic fixation probabilities Phi1, Phi2, Phi3 from the alpha/beta formulas
# ==============================================================================
alpha1 = 2*a13+3*b13-2*a33+a11-a31
alpha2 = -3*a13-3*b13+3*a33
alpha3 = -a11+a13+a31-a33
alpha4 = 2*a12-2*a13+3*b12-3*b13-a23-a32+3*a33+a31-a21-a22
alpha5 = -a12+a13-a21+a23+a31+a32-2*a33
alpha6 = -a22+a23+a32-a33

beta1 = 2*a23+3*b23-2*a33+a22-a32
beta2 = -3*a23-3*b23+3*a33
beta3 = -a22+a23+a32-a33
beta4 = 2*a21-2*a23+3*b21-3*b23-a13-a31+3*a33-a11-a12+a32
beta5 = -a12+a13-a21+a23+a32-2*a33+a31
beta6 = -a11+a13+a31-a33

def Phi1_theory(x1, x2):
    poly = (alpha1*x1 + alpha2*x1**2 +alpha3*x1**3 + alpha4*x1*x2 + alpha5*x1**2*x2 + alpha6*x1*x2**2)
    return x1 + omega*N*(k-2)/6.0*poly

def Phi2_theory(x1, x2):
    poly = (beta1*x2 + beta2*x2**2 + beta3*x2**3 + beta4*x1*x2 + beta5*x1*x2**2 + beta6*x1**2*x2)
    return x2 + omega*N*(k-2)/6.0*poly

def Phi3_theory(x1, x2):
    return 1.0 - Phi1_theory(x1, x2) - Phi2_theory(x1, x2)

# ==============================================================================
# 4. Monte Carlo trajectory simulation (2D, correlated noise, simplex-projected)
# ==============================================================================
def project_to_simplex(x1, x2):
    """Clip to x1>=0, x2>=0, x1+x2<=1 (i.e. x3>=0)."""
    x1 = max(x1, 0.0)
    x2 = max(x2, 0.0)
    s = x1 + x2
    if s > 1.0:
        x1 /= s
        x2 /= s
    return x1, x2

def single_trial(x0):
    """
    x0 = (x1_0, x2_0). Returns 1, 2, or 3 depending on which strategy fixes,
    or None if it doesn't fix within max_steps.
    """
    x1, x2 = x0
    sqrt_dt = np.sqrt(dt)
    eps = 1e-9

    for _ in range(max_steps):
        A_drift = a_hat_theory(x1, x2)[:2]
        B11, B22, B12 = B_hat_theory(x1, x2)

        Bcov = np.array([[B11, B12], [B12, B22]])
        # guard against loss of positive-definiteness near boundaries
        eigvals, eigvecs = np.linalg.eigh(Bcov)
        eigvals = np.maximum(eigvals, 0.0)
        L = eigvecs @ np.diag(np.sqrt(eigvals))

        xi = np.random.normal(size=2)
        step = A_drift*dt + L @ (sqrt_dt*xi)

        x1_next = x1 + step[0]
        x2_next = x2 + step[1]
        x1_next, x2_next = project_to_simplex(x1_next, x2_next)
        x3_next = 1.0 - x1_next - x2_next

        if x1_next >= 1.0 - eps:
            return 1
        if x2_next >= 1.0 - eps:
            return 2
        if x3_next >= 1.0 - eps:
            return 3

        x1, x2 = x1_next, x2_next

    return -1

num_workers = max(1, os.cpu_count() - 2)

def simulate_fixation_probabilities(x0, num_trials):
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(single_trial, [x0]*num_trials))
    
    return np.array(results,dtype=np.int8)


# ==============================================================================
# 6. Main: grid of initial points, run simulation, compare to theory
# ==============================================================================
if __name__ == "__main__":
    print("Running SDE Monte Carlo simulations...\n")
    eps = 0.01
    grid_pts = []
    for x1v in np.linspace(eps, 1-eps, 21):
        for x2v in np.linspace(eps, 1-eps, 21):
            if x1v + x2v < 1 - eps:
                grid_pts.append((x1v, x2v))
    
    grid_pts = np.array(grid_pts,dtype=float)

    num_trials = 2000
    n_points = len(grid_pts)

    print(f"Number of initial points = {n_points}")
    print(f"Trials per point = {num_trials}")
    print(f"Total trajectories = {n_points * num_trials}\n")

    # --------------------------------------------------------------------------
    # Array for storing every individual fixation event
    #
    # 1  -> strategy 1 fixation
    # 2  -> strategy 2 fixation
    # 3  -> strategy 3 fixation
    # -1 -> did not fix
    # --------------------------------------------------------------------------

    fixation_results = np.empty((n_points, num_trials),dtype=np.int8)
    # --------------------------------
    # Run simulations
    for i, x0 in enumerate(grid_pts):

        results = simulate_fixation_probabilities(tuple(x0),num_trials)

        fixation_results[i, :] = results

        # Only reporting; this is NOT used for saving
        n1 = np.sum(results == 1)
        n2 = np.sum(results == 2)
        n3 = np.sum(results == 3)
        n_unfixed = np.sum(results == -1)


        print(f"{i+1:3d}/{n_points} | "
            f"x1={x0[0]:.3f}, "
            f"x2={x0[1]:.3f} | "
            f"1={n1:4d}, "
            f"2={n2:4d}, "
            f"3={n3:4d}, "
            f"unfixed={n_unfixed:4d}")

    # ==============================================================================
    # 9. Save Raw Simulation Data
    # ==============================================================================
    filename = (f"fixation_3by3_N{N}_k{k}_omega{omega}.npz")

    np.savez(filename,
        # Initial conditions
        grid_pts=grid_pts,
        # Individual simulation outcomes
        fixation_results=fixation_results,
        # Model parameters
        A=A,N=N,k=k,omega=omega,dt=dt,max_steps=max_steps,num_trials=num_trials)


    print("\n===================================================")
    print("Simulation finished.")
    print("===================================================")

    print(f"\nSaved fixation array shape: "f"{fixation_results.shape}")


    # --------------------------------------------------------------------------
    # Overall statistics
    # --------------------------------------------------------------------------

    print("\nOverall number of outcomes:")

    print("Strategy 1:",np.sum(fixation_results == 1))

    print("Strategy 2:",np.sum(fixation_results == 2))

    print("Strategy 3:",np.sum(fixation_results == 3))

    print("Unfixed:",np.sum(fixation_results == -1))


    end_time = time.time()

    print(f"\nRuntime: "f"{end_time - start_time:.2f} seconds")

