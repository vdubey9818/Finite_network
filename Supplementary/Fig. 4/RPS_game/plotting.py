import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'



# ==============================================================================
# 1. Load Simulation Data
# ==============================================================================

filename = "fixation_3by3_N50_k6_omega0.005.npz"

data = np.load(filename)

grid_pts = data["grid_pts"]
fixation_results = data["fixation_results"]

A = data["A"]

N = int(data["N"])
k = int(data["k"])
omega = float(data["omega"])
num_trials = int(data["num_trials"])


print("Data loaded successfully.")

print(f"N = {N}")
print(f"k = {k}")
print(f"omega = {omega}")
print(f"Number of initial points = {len(grid_pts)}")
print(f"Trials per point = {num_trials}")
print(f"Fixation array shape = {fixation_results.shape}")


# ==============================================================================
# 2. Extract Payoff Elements
# ==============================================================================

a11, a12, a13 = A[0, 0], A[0, 1], A[0, 2]
a21, a22, a23 = A[1, 0], A[1, 1], A[1, 2]
a31, a32, a33 = A[2, 0], A[2, 1], A[2, 2]


# ==============================================================================
# 3. Calculate b_ij
# ==============================================================================

Bmat = np.zeros((3, 3))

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
# 6. Calculate Empirical Fixation Probabilities
# ==============================================================================

p1_sim = np.full(len(grid_pts), np.nan)
p2_sim = np.full(len(grid_pts), np.nan)
p3_sim = np.full(len(grid_pts), np.nan)

unfixed_fraction = np.zeros(len(grid_pts))


for i in range(len(grid_pts)):

    results = fixation_results[i, :]


    # --------------------------------------------------
    # Remove trajectories that did not fix
    # --------------------------------------------------

    fixed_results = results[results != -1]


    # Fraction that did not fix
    unfixed_fraction[i] = np.mean(results == -1)


    # --------------------------------------------------
    # Calculate fixation probabilities
    # --------------------------------------------------

    if len(fixed_results) > 0:

        p1_sim[i] = np.mean(fixed_results == 1)

        p2_sim[i] = np.mean(fixed_results == 2)

        p3_sim[i] = np.mean(fixed_results == 3)


# ==============================================================================
# 7. Calculate Theoretical Values on Same Grid
# ==============================================================================

xs = grid_pts[:, 0]
ys = grid_pts[:, 1]


p1_th = np.array([Phi1_theory(x1, x2) for x1, x2 in grid_pts])


p2_th = np.array([Phi2_theory(x1, x2) for x1, x2 in grid_pts])


p3_th = np.array([Phi3_theory(x1, x2) for x1, x2 in grid_pts])


# ==============================================================================
# 8. Print Basic Statistics
# ==============================================================================

print("\n===================================================")
print("Simulation statistics")
print("===================================================")

print(f"Mean fraction of unfixed trajectories = "
    f"{np.mean(unfixed_fraction):.6f}")

print(f"Maximum fraction of unfixed trajectories = "
    f"{np.max(unfixed_fraction):.6f}")


# ==============================================================================
# 9. Plotting Function
# ==============================================================================

def plot_theory_vs_sim(xs,ys,sim_vals,th_vals,quantity_label,filename):

    xs = np.asarray(xs)
    ys = np.asarray(ys)

    sim_vals = np.asarray(sim_vals,dtype=float)

    th_vals = np.asarray(th_vals,dtype=float)

    # Remove points with NaN simulation values
    valid = np.isfinite(sim_vals)


    # -----------------------------------
    # Common color scale

    vmin = min(np.nanmin(sim_vals[valid]),np.nanmin(th_vals))

    vmax = max(np.nanmax(sim_vals[valid]),np.nanmax(th_vals))


    levels = np.linspace(vmin,vmax,21)


    fig, axes = plt.subplots(1,2,figsize=(14, 6),sharex=True,sharey=True)


    # --------------------------------------------------
    # Simulated
    # --------------------------------------------------

    triang_sim = mtri.Triangulation(xs[valid],ys[valid])

    c0 = axes[0].tricontourf(triang_sim,sim_vals[valid],levels=levels,cmap="viridis")

    axes[0].set_title(rf"Estimated {quantity_label}",fontsize=20)


    # --------------------------------------------------
    # Theory

    triang_th = mtri.Triangulation(xs,ys)
    c1 = axes[1].tricontourf(triang_th,th_vals,levels=levels,cmap="viridis")

    axes[1].set_title(rf"Theoretical {quantity_label}",fontsize=20)


    # --------------------------------------------------
    # Axis formatting
    # --------------------------------------------------

    for ax in axes:

        ax.set_xlabel(r"$x_1$",fontsize=30)

        ax.set_ylabel(r"$x_2$",fontsize=30)

        ax.set_aspect("equal")

        ax.tick_params(labelsize=25)


 # --------------------------------------------------
    # Create a dedicated colorbar axis
    # --------------------------------------------------

    # [left, bottom, width, height]
    cbar_ax = fig.add_axes([0.91, 0.15, 0.025, 0.70])

    cbar = fig.colorbar(c1,cax=cbar_ax)

    cbar.set_label(quantity_label,fontsize=25)

    cbar.ax.tick_params(labelsize=20)

    # --------------------------------------------------
    # Overall title
    # --------------------------------------------------

    # fig.suptitle(f"Theory vs Simulation: {quantity_label}",fontsize=17)

    # --------------------------------------------------
    # Manually control spacing
    # --------------------------------------------------

    fig.subplots_adjust(left=0.08,right=0.88,bottom=0.12,top=0.88,wspace=0.12)

    # --------------------------------------------------
    # Save
    # --------------------------------------------------

    fig.savefig(filename,dpi=300,bbox_inches="tight")

    # plt.show()

# Plot Phi_1
plot_theory_vs_sim(xs,ys,p1_sim,p1_th,
    r"$\Phi_1(x_1,x_2)$",
    "fixation_phi1_comparison.png")

# Plot Phi_2
plot_theory_vs_sim(xs,ys,p2_sim,p2_th,
    r"$\Phi_2(x_1,x_2)$",
    "fixation_phi2_comparison.png")

#  Plot Phi_3
plot_theory_vs_sim(xs,ys,p3_sim,p3_th,
    r"$\Phi_3(x_1,x_2)$",
    "fixation_phi3_comparison.png")