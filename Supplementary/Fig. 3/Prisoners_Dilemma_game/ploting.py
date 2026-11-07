import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'



# ==============================================================================
# 1. Load Simulation Data
# ==============================================================================

filename = "fixation_data_N50_k6_omega0.005.npz"

data = np.load(filename)

x_initial_points = data["x_initial_points"]
fixation_results = data["fixation_results"]

N = int(data["N"])
k = int(data["k"])
omega = float(data["omega"])

print("Data loaded successfully.")
print(f"N = {N}")
print(f"k = {k}")
print(f"omega = {omega}")
print(f"Number of x points = {len(x_initial_points)}")
print(f"Number of trials per x = {fixation_results.shape[1]}")


# ==============================================================================
# 2. Calculate Empirical Fixation Probability
# ==============================================================================

empirical_phi1 = []

for i, x0 in enumerate(x_initial_points):

    # Get all simulation outcomes for this x0
    results = fixation_results[i, :]

    # Remove trajectories that did not fix
    fixed_results = results[results != -1]

    # Calculate fixation probability
    if len(fixed_results) > 0:
        p_fix = np.mean(fixed_results)
    else:
        p_fix = np.nan

    empirical_phi1.append(p_fix)


# Convert to NumPy array
empirical_phi1 = np.array(empirical_phi1)


# ==============================================================================
# 3. Define Payoff Matrix
# ==============================================================================

A = np.array([
    [3.0, 0.0],
    [5.0, 1.0]
])

a11, a12 = A[0, 0], A[0, 1]
a21, a22 = A[1, 0], A[1, 1]


# ==============================================================================
# 4. Theoretical Fixation Probability
# ==============================================================================

# fixation probability theory
def phi1_theory(x):
    """ Analytical Fixation Probability Phi_1(x) under weak selection """
    term1 = (k - 2) * (a11 - a12 - a21 + a22) * x
    term2 = (k + 1) * (a11 - a21)
    term3 = (2*k - 1) * (a12 - a22)
    
    added_term = term1 + term2 + term3
    return x + (omega * N * x * (1 - x) / 6.0) * added_term


# ==============================================================================
# 5. Generate Theoretical Curves
# ==============================================================================

x_dense = np.linspace(0, 1, 500)

# Weak-selection theoretical fixation probability
phi1_theoretical_curve = phi1_theory(x_dense)

# Neutral fixation probability
phi1_neutral = x_dense


# ==============================================================================
# 6. Plot
# ==============================================================================

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = [
    'Times New Roman',
    'Times',
    'DejaVu Serif'
]
plt.rcParams['mathtext.fontset'] = 'stix'


plt.figure(figsize=(8, 6))

# Theoretical result
plt.plot(x_dense,phi1_theoretical_curve,'r-',lw=2.5,label=r'Theoretical $\Phi_1(x)$')

# Neutral benchmark
plt.plot(x_dense,phi1_neutral,'k:',lw=1.5)


# ------------------------------------------------------------------------------
# Monte Carlo simulation
# ------------------------------------------------------------------------------

plt.plot(x_initial_points,empirical_phi1,'b^--',markersize=7,
    label=rf'Estimated $\Phi_1(x)$')


# ==============================================================================
# 7. Figure Formatting
# ==============================================================================

plt.xlabel(r'$x$',fontsize=30)

plt.ylabel(r' $\Phi_1(x)$',fontsize=30)

# plt.title(f'Fixation Probability Validation ($N={N}, k={k}, \\omega={omega}$)',fontsize=16)

plt.xlim(0, 1)
plt.ylim(0, 1)

plt.xticks(fontsize=25)
plt.yticks(fontsize=25)

plt.grid(True,alpha=0.5)

plt.legend(fontsize=20)

plt.tight_layout()


# ==============================================================================
# 8. Save Figure
# ==============================================================================

output_filename = (f"fixation_probability_comparison_N{N}_k{k}_omega{omega}.png")

plt.savefig(output_filename,dpi=300,bbox_inches='tight')

plt.show()


print(f"\nFigure saved as:")
print(output_filename)