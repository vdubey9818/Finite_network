import networkx as nx
import matplotlib.pyplot as plt
import random
import math
import numpy as np
import time
import glob
import os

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
m = 3  # number of (pheno-)types
A = np.array([[2, 1, 3],[3, 2, 1],[1, 3, 2]]) #Rock-Paper-Scissor game's payoff matrix

omega=0.01 #selection strength
N, k = 50, 6 #number of agents, degree of the network k>2


# =================================
# LOAD FROM DISK
# =================================

output_dir = "BD_process_runs_data"

files = sorted(glob.glob(os.path.join(output_dir, "runs_*.npz")))

if not files:
    raise FileNotFoundError(f"No NPZ files found in '{output_dir}'")

print(f"Found {len(files)} NPZ files.")

runs = []

for filename in files:

    data = np.load(filename)

    t = data["time"]
    X_all = data["trajectories"]

    # Reconstruct the original (t, X) structure
    for X in X_all:
        runs.append((t, X))

    data.close()


print(f"Loaded {len(runs)} simulation "
    f"realizations successfully.")


# =================================
# SANITY CHECK AFTER LOADING
# =================================

print("=== VERIFICATION AFTER LOADING ===")

print(f"Total trajectories loaded: "
    f"{len(runs)}")

print(f"Shape of first run - Time array: "
    f"{runs[0][0].shape}, "
    f"State Matrix: {runs[0][1].shape}")

print(f"Shape of last run - Time array: "
    f"{runs[-1][0].shape}, "
    f"State Matrix: {runs[-1][1].shape}")

print(
    f"Print arbitrary value: "
    f"{runs[5][0][16]}, "
    f"State Matrix: {runs[5][1][16]}")

print("==================================\n")



#================================================================
# estimate the drift and difussion terms from the simulated data
#================================================================
def estimate_drift_diffusion_pooled(runs, nbins, min_count, tol=1e-7):
    """
    runs: list of (t, X) pairs across seeds. X is (T+1, 3).
          We only explicitly track x1 (index 0) and x2 (index 1).
    Returns:
        centers_x1: 1D array of bin centers along x1
        centers_x2: 1D array of bin centers along x2
        a1_hat: 2D array (nbins, nbins) containing drift for x1 
                as a function of (x1,x2) row is x1 and column is x2
        a2_hat: 2D array (nbins, nbins) containing drift for x2
                as a function of (x1,x2) row is x1 and column is x2
        B11_hat: 2D array (nbins, nbins) containing diffusion variance for x1
        B22_hat: 2D array (nbins, nbins) containing diffusion variance for x2
        B12_hat: 2D array (nbins, nbins) containing cross-diffusion covariance
        counts: 2D array (nbins, nbins) of data points per grid cell
    """

    # Define edges for both dimensions
    edges = np.linspace(0.0, 1.0, nbins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    # 2D Accumulators: shape (nbins, nbins)
    # Dimension 0 corresponds to x1-bins, Dimension 1 corresponds to x2-bins
    A1_num = np.zeros((nbins, nbins), dtype=float)  # Numerator for dx1
    A2_num = np.zeros((nbins, nbins), dtype=float)  # Numerator for dx2
    A_den  = np.zeros((nbins, nbins), dtype=float)  # Denominator
    counts = np.zeros((nbins, nbins), dtype=int)    # Data frequency tracking #counts to compare with min_counts

    #---------------------Part 1: Drift---------------------------------------------
    for (t, X) in runs:
        if X.ndim != 2:
            raise ValueError(f"Expected trajectory X to be a 2D matrix, but got ndim = {X.ndim} ")
        
        x_t= X[:-1]
        dx = X[1:] - X[:-1]
        dt = t[1:] - t[:-1]

        s = x_t[:, 0] + x_t[:, 1] + x_t[:, 2]
        # Simplex sanity check filtering
        ok = (x_t[:,0] >= -tol) & (x_t[:,1] >= -tol) & (x_t[:,2] >= -tol) & (np.abs(s - 1.0) <= tol)
        x_t, dx, dt = x_t[ok], dx[ok], dt[ok]


        # Digitize x1 coordinate
        bi_x1 = np.digitize(x_t[:,0], edges) - 1  # digitize tells which bin the x1 belongs to; -1 is for the 0-based indexing 
        bi_x1 = np.clip(bi_x1, 0, nbins-1) # clip pushes the boundary indeces within the first and last bins
        
        # Digitize x2 coordinate
        bi_x2 = np.digitize(x_t[:,1], edges) - 1
        bi_x2 = np.clip(bi_x2, 0, nbins-1)

        # Combine the indices (in bin array) into a tuple for multidimensional advanced indexing
        # This maps each data point to its specific grid cell coordinate (bi_x1, bi_x2)
        grid_idx = (bi_x1, bi_x2)

        # Bin-wise accumulation across the 2D grid
        np.add.at(A1_num, grid_idx, dx[:, 0])  # accumulate dx1
        np.add.at(A2_num, grid_idx, dx[:, 1])  # accumulate dx2
        np.add.at(A_den,  grid_idx, dt)       # accumulate dt
        np.add.at(counts, grid_idx, 1)        # update counts

    # Element-wise division to estimate the 1st Kramers-Moyal coefficients
    with np.errstate(invalid='ignore', divide='ignore'):
        a1_hat = A1_num / A_den
        a2_hat = A2_num / A_den        

    # Mask out bins that contain insufficient statistical observations
    low_stats = counts < min_count
    a1_hat[low_stats] = np.nan
    a2_hat[low_stats] = np.nan
    

    # ----------------Part 2: Pooled diffusion-------------------------

    # 2D Accumulators for the three unique components of the symmetric 2x2 diffusion matrix
    eps1_sq_sum = np.zeros((nbins, nbins), dtype=float)  # numerator for B11
    eps2_sq_sum = np.zeros((nbins, nbins), dtype=float)  # numerator for B22
    eps12_prod_sum = np.zeros((nbins, nbins), dtype=float)  # numerator for B12 (cross term)
    B_den       = np.zeros((nbins, nbins), dtype=float)  # denominator for diffusion terms
    
    # Boolean mask for bins where BOTH drift vector components are defined
    drift_ok = np.isfinite(a1_hat) & np.isfinite(a2_hat)

    for (t, X) in runs:
        # Increments and previous values
        x_t = X[:-1]
        dx1 = X[1:, 0] - X[:-1, 0]
        dx2 = X[1:, 1] - X[:-1, 1]
        dt  = t[1:] - t[:-1]

        # Simplex sanity check filtering
        s = x_t[:, 0] + x_t[:, 1] + x_t[:, 2]
        ok = (x_t[:, 0] >= -tol) & (x_t[:, 1] >= -tol) & (x_t[:, 2] >= -tol) & (np.abs(s - 1.0) <= tol)

        x_t = x_t[ok]
        dx1 = dx1[ok]
        dx2 = dx2[ok]
        dt  = dt[ok]

        x1_prev = x_t[:, 0]
        x2_prev = x_t[:, 1]

        #check if all the steps are numerically finite
        good_step = np.isfinite(dt) & (dt > 0) & np.isfinite(dx1) & np.isfinite(dx2)

        if not np.any(good_step): #True only if the entire array consists of False values
            continue              #break the loop and start from the next

        dx1 = dx1[good_step]
        dx2 = dx2[good_step]
        dt  = dt[good_step]
        x1_prev = x1_prev[good_step]
        x2_prev = x2_prev[good_step]
        
        # Digitize both components to target the matching 2D coordinate grid cell

        bi_x1 = np.digitize(x1_prev, edges) - 1 # digitize tells which bin the x1_prev belongs to; -1 is for the 0-based indexing
        bi_x1 = np.clip(bi_x1, 0, nbins - 1)         # clip pushes the boundary indeces within the first and last bins

        bi_x2 = np.digitize(x2_prev, edges) - 1
        bi_x2 = np.clip(bi_x2, 0, nbins - 1)
        

        # use only samples whose bins have a defined drift;look up which bin is false
        # in "drift_ok" and map to corresponding index in "bi_x's" as false, to give boolean array
        # (Advanced indexing lookup mapping against the 2D drift_ok stencil mask)
        use = drift_ok[bi_x1, bi_x2]

        if not np.any(use): #if all false skip and start from the next
            continue
        bi_x1 = bi_x1[use]
        bi_x2 = bi_x2[use]
        dx1   = dx1[use]
        dx2   = dx2[use]
        dt    = dt[use]

        # Combine the indices (in bin array) into a tuple for multidimensional advanced indexing
        # This maps each data point to its specific grid cell coordinate (bi_x1, bi_x2)
        # Tuple coordinate representation for 2D advanced array indexing block
        grid_idx = (bi_x1, bi_x2)

        # Calculate residuals after accounting for local drift vector fields
        # (Advanced indexing extracts a 1D sequence matching the trajectory path)
        eps1 = dx1 - dt * a1_hat[grid_idx]
        eps2 = dx2 - dt * a2_hat[grid_idx]

        # 2D Bin-wise accumulation for variance and cross covariance matrix terms
        np.add.at(eps1_sq_sum,    grid_idx, eps1**2)        # Pure variance x1
        np.add.at(eps2_sq_sum,    grid_idx, eps2**2)        # Pure variance x2
        np.add.at(eps12_prod_sum, grid_idx, eps1 * eps2)    # Covariance cross-term
        np.add.at(B_den,          grid_idx, dt)

    # Multi-dimensional element-wise matrix division
    with np.errstate(invalid='ignore', divide='ignore'):
        B11_hat = eps1_sq_sum / B_den
        B22_hat = eps2_sq_sum / B_den
        B12_hat = eps12_prod_sum / B_den

    
    #make sure each bin has sufficient data
    #marking nan will visually show that the data is insufficient
    B11_hat[low_stats] = np.nan
    B22_hat[low_stats] = np.nan
    B12_hat[low_stats] = np.nan

    return centers, centers, a1_hat, a2_hat, B11_hat, B22_hat, B12_hat, counts



# Unpack the returned variables
centers_x1, centers_x2, a1_hat, a2_hat, B11_hat, B22_hat, B12_hat, counts = estimate_drift_diffusion_pooled(runs, nbins=20, min_count=100)



#==============================================================
# drift and difussion terms from theory
#==============================================================


def a_hat_theory(x1,x2):
    x3 = 1 - x1 - x2

    xvec = np.array([x1, x2, x3])

    B = np.zeros((3,3))
    for i in range(3):
        for j in range(3):
            B[i,j] = (A[i,j] + A[i,i] - A[j,j] - A[j,i])/(k-2)

    f = A @ xvec
    g = B @ xvec
    phi = xvec @ f

    pref = omega*((k-2)**2/(k-1))

    return pref*xvec*(f + g - phi)


def B_hat_theory(x1,x2):
    """
    Theoretical diffusion matrix for the 3-strategy birth-death process.
    Returns
    -------
    B_11, B_22, B_12 elements of Diffusion matrix.
    """
    x3 = 1.0 - x1 - x2
    xvec = np.array([x1, x2, x3])
    # -----------------------------------------
    # payoff quantities
    f = A @ xvec                    # (f1,f2,f3)
    phi = xvec @ f
    h = xvec @ A           # h_i = sum_l x_la_li
    diagA = np.diag(A)
    sigma_A = A[0,0] + A[1,1] + A[0,1] + A[1,0]

    # c matrix
    C = np.zeros((3,3))
    for i in range(3):
        for j in range(3):
            C[i,j] = (-(k-2)*A[i,j]+(k-2)*A[i,i]-k*A[j,j]+k*A[j,i])/(k*(k-2))
    psi = C @ xvec

    # d matrix
    D = np.zeros((3,3))
    for i in range(3):
        for j in range(3):
            D[i,j]=(-(k-2)*A[i,j]+(5*k-6)*A[i,i]-(3*k-2)*A[j,j]-(k-2)*A[j,i])/((k-2)*(3*k-2))
    xi = D @ xvec

    # G_{k,x}[z]
    def G(z):
        return ((-x1*z[0]-x2*z[1]+x3*z[2])+(k-2)*(-x1**2*z[0]-x2**2*z[1]+x3**2*z[2]))
    

    OMEGA_k=(k-1)*(2*x1+2*x2-1)-2*k*x1*x2

    pref0 = 2*(k-2)/(k-1)

    pref1 = ((k-2)**2)/(k-1)**2

    # ----------------------------------------------------

    B11 = pref0*x1*(1-x1)+omega*pref1*(k*x1*(f[0]+psi[0]-phi)
            +(3*k-2)*x1**2*(phi-f[0]-xi[0]))


    B22 = pref0*x2*(1-x2)+omega*pref1*(k*x2*(f[1]+psi[1]-phi)
            +(3*k-2)*x2**2*(phi-f[1]-xi[1]))

    # ----------------------------------------------------
    # B12
    psi_a=x1*A[0,0]+x2*A[1,1]+x3*A[2,2]

    term1 = ((k-2)*phi+psi_a)*OMEGA_k

    term2 = (k-1)*G(f)

    term3 = G(diagA)

    term4 = -G(h)

    term5 = 2*(k-1)*x1*x2*((k-2)*(f[0] + f[1]) + sigma_A)

    B12 = -pref0*x1*x2 -(k-2)/(2*(k-1)**2)*omega*(term1+term2+term3+term4+term5)

    return B11/N, B22/N, B12/N



#===========================================================
# plotting and visualization
#===========================================================

#empty arrays for plotting
a1_theory_grid = np.zeros_like(a1_hat)
a2_theory_grid = np.zeros_like(a2_hat)
B11_theory_grid = np.zeros_like(B11_hat)
B22_theory_grid = np.zeros_like(B22_hat)
B12_theory_grid = np.zeros_like(B12_hat)


# Constraint applied to theortical part so that inputs remain in physical boundary of the simplex
for i, x1 in enumerate(centers_x1):
    for j, x2 in enumerate(centers_x2):
        if x1 + x2 <= 1.0 + 1e-7:  
            drift_vec = a_hat_theory(x1, x2)
            a1_theory_grid[i, j] = drift_vec[0]
            a2_theory_grid[i, j] = drift_vec[1]
            
            b11, b22, b12 = B_hat_theory(x1, x2)
            B11_theory_grid[i, j] = b11
            B22_theory_grid[i, j] = b22
            B12_theory_grid[i, j] = b12
        else:
            # non physical inputs are corresponded to NaN values
            a1_theory_grid[i, j] = np.nan
            a2_theory_grid[i, j] = np.nan
            B11_theory_grid[i, j] = np.nan
            B22_theory_grid[i, j] = np.nan
            B12_theory_grid[i, j] = np.nan

# Create 2D mesh grids for mapping coordinates
X1, X2 = np.meshgrid(centers_x1, centers_x2, indexing='ij')

 

def plot_simplex_comparison(X1, X2, sim_data, theory_data, title_name, filename=None):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Establish honest colorbar matching bounds
    vmin = min(np.nanmin(sim_data), np.nanmin(theory_data))
    vmax = max(np.nanmax(sim_data), np.nanmax(theory_data))
    
    # -----------------------------------------------
    # Left Panel: Simulated

    c1 = axes[0].contourf(X1, X2, sim_data, levels=20, vmin=vmin, vmax=vmax, cmap='viridis')
    axes[0].set_title(f'Simulated {title_name}',fontsize=20)
    axes[0].set_xlabel('$x_1$',fontsize=30)
    axes[0].set_ylabel('$x_2$',fontsize=30)
    axes[0].set_aspect('equal')
    axes[0].tick_params(axis='both',which='major',labelsize=18,length=6,width=1.5)
    axes[0].set_aspect('equal')
    # Force exact coordinate framing [0, 1]
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.0)
    
    # Mask out the unphysical square region above the hypotenuse
    axes[0].fill_between([0, 1], [1, 0], [1, 1], color='white', zorder=10)
    
    # ----------------------------------------------------
    # Right Panel: Theory

    c2 = axes[1].contourf(X1, X2, theory_data, levels=20, vmin=vmin, vmax=vmax, cmap='viridis')
    axes[1].set_title(f'Theoretical {title_name}',fontsize=20)
    axes[1].set_xlabel('$x_1$',fontsize=30)
    axes[1].set_ylabel('$x_2$',fontsize=30)
    axes[1].tick_params(axis='both',which='major',labelsize=18,length=6,width=1.5)
    axes[1].set_aspect('equal')
    
    # FORCE THE EXACT SAME Framing [0, 1] HERE TO MATCH AXES SIZES
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.0)
    
    # Mask the unphysical square region above the hypotenuse for theory too
    axes[1].fill_between([0, 1], [1, 0], [1, 1], color='white', zorder=10)
    
    # -----------------------------------------------------------
    # Unified Layout Controls

    cbar=fig.colorbar(c2, ax=axes.ravel().tolist(), label=f'{title_name}')
    # plt.suptitle(f'Theory and Simulation Comparision: {title_name}', fontsize=14, y=1.02)
    cbar.set_label(f'{title_name}', fontsize=20)
    # Colorbar tick numbers
    cbar.ax.tick_params(axis='y',which='major',labelsize=18,length=6,width=1.5)
    if filename:
        plt.savefig(filename, bbox_inches='tight', dpi=300)
        print(f"Saved: {filename}")
        
    # plt.show()
    plt.close(fig)
# ==============================================================================
# EXECUTION CALLS: PLOT AND SAVE ALL 5 COMPARSIONS
# ==============================================================================

# --- 1. Drift Vector Component 1 ---
plot_simplex_comparison(X1, X2, a1_hat, a1_theory_grid, 
                        title_name='$A_1(x_1, x_2)$', 
                        filename='comparison_drift_a1.png')

# --- 2. Drift Vector Component 2 ---
plot_simplex_comparison(X1, X2, a2_hat, a2_theory_grid, 
                        title_name='$A_2(x_1, x_2)$', 
                        filename='comparison_drift_a2.png')

# --- 3. Diffusion Tensor Element B11 ---
plot_simplex_comparison(X1, X2, B11_hat, B11_theory_grid, 
                        title_name='$B_{11}(x_1, x_2)$', 
                        filename='comparison_diffusion_B11.png')

# --- 4. Diffusion Tensor Element B22 ---
plot_simplex_comparison(X1, X2, B22_hat, B22_theory_grid, 
                        title_name='$B_{22}(x_1, x_2)$', 
                        filename='comparison_diffusion_B22.png')

# --- 5. Diffusion Tensor Element B12 (Cross Term) ---
plot_simplex_comparison(X1, X2, B12_hat, B12_theory_grid, 
                        title_name='$B_{12}(x_1, x_2)$', 
                        filename='comparison_diffusion_B12.png')

end_time = time.time()
runtime = end_time - start_time
print(f"Runtime: {runtime:.6f} seconds")



