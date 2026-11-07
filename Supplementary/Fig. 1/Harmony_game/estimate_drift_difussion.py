import networkx as nx
import matplotlib.pyplot as plt
import random
import math
import numpy as np
import time
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'


start_time = time.time()



#====================================================
#control parameters
#====================================================
m = 2  # number of (pheno-)types
A = np.array([[5, 2],[3,  0]]) #payoff matrix

omega=0.01 #selection strength
N, k = 50, 6 #number of agents, degree of the network k>2



# =================================
# LOAD FROM DISK
# =================================
filename = "BD_process_runs_data.npz"

data = np.load(filename)

# Load the common time array
t = data["time"]

# Load all trajectories
X_all = data["trajectories"]

# Load simulation parameters
initial_x1_values = data["initial_x1"]
N = int(data["N"])
k = int(data["k"])
T = int(data["T"])
num_seeds = int(data["num_seeds"])


# Reconstruct the original 'runs' structure
runs = [(t, X) for X in X_all]

print(f"Loaded {len(runs)} simulation realizations successfully.")


# SANITY CHECK AFTER LOADING
print("=== VERIFICATION AFTER LOADING ===")
print(f"Total trajectories loaded: {len(runs)}")
print(f"Shape of first run - Time array: {runs[0][0].shape}, State Matrix: {runs[0][1].shape}")
print(f"Shape of last run - Time array: {runs[-1][0].shape}, State Matrix: {runs[-1][1].shape}")
print(f"Print arbitrary value: {runs[5][0][16]}, State Matrix: {runs[5][1][16]}")
print("==================================\n")



#=============================================================
# estimate the drift and difussion terms for simulated data
#=============================================================
def estimate_drift_diffusion_pooled(runs, nbins, min_count, tol=1e-7):
    """
    runs: list of (t, X) pairs across seeds. X is (T+1,2).
    Returns centers, a_hat, counts pooled over all runs.
    """
    edges = np.linspace(0.0, 1.0, nbins+1) 
    A1_num = np.zeros(nbins, dtype=float) #numerator to compute drift term
    A_den  = np.zeros(nbins, dtype=float) #denominator to compute drift term
    counts = np.zeros(nbins, dtype=int)   #counts to compare with min_counts

    for (t, X) in runs:
        if X.ndim != 2:
            raise ValueError(f"Expected trajectory X to be a 2D matrix, but got ndim = {X.ndim} ")
        
        x_t= X[:-1]
        dx = X[1:] - X[:-1]
        dt = t[1:] - t[:-1]
        s = x_t.sum(axis=1)
        #sanity check
        ok = (x_t[:,0] >= -tol) & (x_t[:,1] >= -tol) & (np.abs(s - 1.0) <= tol)
        x_t, dx, dt = x_t[ok], dx[ok], dt[ok]

        x1 = x_t[:,0]
        bi = np.digitize(x1, edges) - 1  # digitize tells which bin the x1 belongs to; -1 is for the 0-based indexing 
        bi = np.clip(bi, 0, nbins-1)     # clip pushes the boundary indeces within the first and last bins 
        valid = (bi >= 0) & (bi < nbins) # sanity check 
        bi, dx, dt = bi[valid], dx[valid], dt[valid]

        np.add.at(A1_num, bi, dx[:,0]) # bin wise addition
        np.add.at(A_den,  bi, dt)  # time steps may be different in general; when it is same, one can use dt*counts
        np.add.at(counts, bi, 1)   #count the number of data in a bin to make sure counts>min_count

    with np.errstate(invalid='ignore', divide='ignore'):
        a1_hat = A1_num / A_den # difussion term or 1-st order Kramers–Moyal coefficient 

    # ---------- Pass 2: pooled diffusion via residuals ----------
    eps1_sq_sum = np.zeros(nbins, dtype=float) #numerator for difussion term
    B_den       = np.zeros(nbins, dtype=float) #denominator for difussion term

    # boolean mask for bins where drift is defined
    drift_ok = np.isfinite(a1_hat)

    for (t, X) in runs:
        x1_series = X[:, 0] #take the first column; 1d array data
        #sanity checks
        ok = (x1_series >= -tol) & (x1_series <= 1.0 + tol) & np.isfinite(x1_series) 
        t_use = t[ok]
        x1    = np.clip(x1_series[ok], 0.0, 1.0)

        dx1 = x1[1:] - x1[:-1]
        dt  = t_use[1:] - t_use[:-1]
        good_step = np.isfinite(dt) & (dt > 0) & np.isfinite(dx1)  #check if all the steps are valid (not inf non nan)
        if not np.any(good_step): #True only if the entire array consists of False values
            continue              #break the loop and start from the next x1_series = X[:, 0]
        dx1, dt, x1_prev = dx1[good_step], dt[good_step], x1[:-1][good_step]
        
        bi = np.digitize(x1_prev, edges) - 1 # digitize tells which bin the x1_prev belongs to; -1 is for the 0-based indexing
        bi = np.clip(bi, 0, nbins-1)         # clip pushes the boundary indeces within the first and last bins

        # use only samples whose bins have a defined drift;look up which bin is false
        # in drift_ok and map to corresponding index in bi as false, to give boolean array use
        use = drift_ok[bi]
        if not np.any(use): #if all false skip and start from the next
            continue
        bi, dx1, dt = bi[use], dx1[use], dt[use]

        eps1 = dx1 - dt * a1_hat[bi]  # residuals after removing drift
        np.add.at(eps1_sq_sum, bi, eps1**2) #binwise addition
        np.add.at(B_den, bi, dt)

    with np.errstate(invalid='ignore', divide='ignore'):
        B11_hat = eps1_sq_sum / B_den  # drift term or 2-nd order Kramers–Moyal coefficient

    sparse = counts < min_count #make sure each bin has sufficient data
    a1_hat[sparse] = np.nan  #marking nan will visually show that the data is insufficient 
    B11_hat[sparse] = np.nan

    centers = 0.5*(edges[:-1] + edges[1:]) # find the centers to plot

    return centers, a1_hat, B11_hat, counts




x, A_hat, B_hat, counts = estimate_drift_diffusion_pooled(runs, nbins=30, min_count=150)

#============================================
# drift and difussion terms from theory
#============================================

#drift
def a_hat_theory(x):
    b11=0
    b12=(A[0,1]+A[0,0]-A[1,1]-A[1,0])/(k-2)
    b21=(A[1,0]+A[1,1]-A[0,0]-A[0,1])/(k-2)
    b22=0
    f=x*A[0,0]+(1-x)*A[0,1]
    f2=x*A[1,0]+(1-x)*A[1,1]
    g=x*b11+(1-x)*b12
    phi=x*f+(1-x)*f2
    Ahat=omega*((k-2)**2/(k-1))*x*(f+g-phi)
    return Ahat


# diffussion
def B_hat_theory(x):
    # payoff terms
    f = x*A[0,0] + (1-x)*A[0,1]
    f2 = x*A[1,0] + (1-x)*A[1,1]
    phi = x*f + (1-x)*f2

    # c matrix
    c11 = (-(k-2)*A[0,0] + (k-2)*A[0,0] - k*A[0,0] + k*A[0,0])/(k*(k-2))
    c12 = (-(k-2)*A[0,1] + (k-2)*A[0,0] - k*A[1,1] + k*A[1,0])/(k*(k-2))
    c21 = (-(k-2)*A[1,0] + (k-2)*A[1,1] - k*A[0,0] + k*A[0,1])/(k*(k-2))
    c22 = (-(k-2)*A[1,1] + (k-2)*A[1,1] - k*A[1,1] + k*A[1,1])/(k*(k-2))

    # d matrix
    d11 = (-(k-2)*A[0,0] + (5*k-6)*A[0,0] - (3*k-2)*A[0,0] - (k-2)*A[0,0]) / ((k-2)*(3*k-2))
    d12 = (-(k-2)*A[0,1] + (5*k-6)*A[0,0] - (3*k-2)*A[1,1] - (k-2)*A[1,0]) / ((k-2)*(3*k-2))
    d21 = (-(k-2)*A[1,0] + (5*k-6)*A[1,1] - (3*k-2)*A[0,0] - (k-2)*A[0,1]) / ((k-2)*(3*k-2))
    d22 = (-(k-2)*A[1,1] + (5*k-6)*A[1,1] - (3*k-2)*A[1,1] - (k-2)*A[1,1]) / ((k-2)*(3*k-2))

    # psi1 = sum_l x_l c_1l
    psi1 = x*c11 + (1-x)*c12

    # xi1 = sum_l x_l d_1l
    xi = x*d11 + (1-x)*d12

    B = (2*(k-2)/(k-1))*x*(1-x) \
        + omega*(k*(k-2)**2/(k-1)**2)*x*(f + psi1 - phi) \
        + omega*((k-2)**2*(3*k-2)/(k-1)**2)*x**2*(phi - f - xi)
    Bhat=B/N
    return Bhat



#===========================================================
# plotting and visualization
#===========================================================


#===========================================================
# plotting and visualization
#===========================================================

plt.figure(figsize=(10,8))

# Drift
plt.subplot(2,1,1)
plt.plot(x, A_hat, 'b--', lw=2, label='Simulated $A(x)$', marker='v')
plt.plot(x, a_hat_theory(x), 'r-', lw=2, label='Theoretical $A(x)$')
plt.axhline(0, color='k', lw=1, ls=':')

plt.ylabel(r'$A(x)$', fontsize=30)

plt.tick_params(axis='both', which='major', labelsize=25)
plt.legend(fontsize=25)

plt.grid(alpha=0.6)


# Diffusion
plt.subplot(2,1,2)
plt.plot(x, B_hat, 'b--', lw=2, label='Simulated $B(x)$', marker='v')
plt.plot(x, B_hat_theory(x), 'r-', lw=2, label='Theoretical $B(x)$')
plt.xlabel(r'$x$', fontsize=30)
plt.ylabel(r'$B(x)$', fontsize=30)

plt.tick_params(axis='both', which='major', labelsize=25)
plt.legend(fontsize=25)

plt.grid(alpha=0.6)

plt.tight_layout()
plt.savefig("drift_difussion_comparision.png")
end_time = time.time()
runtime = end_time - start_time
print(f"Runtime: {runtime:.6f} seconds")
plt.show()


