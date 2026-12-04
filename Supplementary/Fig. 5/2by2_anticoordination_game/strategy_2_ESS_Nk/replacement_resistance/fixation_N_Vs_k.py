import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.integrate import quad

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'

# ==============================================================================
# 1. Payoff Matrix & Weak-Selection Parameter
# ==============================================================================
A = np.array([[1.0, 4.0],
              [2.0, 3.8]])

a11, a12 = A[0, 0], A[0, 1]
a21, a22 = A[1, 0], A[1, 1]

omega = 0.001      # weak selection strength
# x0 = 0.01           # fixed initial frequency (change if you want a different slice)

# ==============================================================================
# 2. Analytical Fixation Probability Phi_1(x; N, k)
#    (same formula as in your MC script, but now N and k are free variables)
# ==============================================================================
def phi1_theory(x, N, k):
    term1 = (k - 2) * (a11 - a12 - a21 + a22) * x
    term2 = (k + 1) * (a11 - a21)
    term3 = (2 * k - 1) * (a12 - a22)
    added_term = term1 + term2 + term3
    # return added_term
    return x + (omega * N * x * (1 - x) / 6.0) * added_term


def theoretical_kc(a11, a13, a31, a33,N):
    D = a11 - a13 - a31 + a33

    numerator = N*((a31 - a11) + (a13 - a33)) + 2*D
    denominator = N*((a11 - a31) + 2*(a13 - a33)) + D

    return numerator / denominator


# ==============================================================================
# 3. Build the (N, k) Grid
#    Physical constraint for a regular network on N nodes: k must satisfy
#    2 <= k <= N-1 (and k*N even, but we ignore that parity constraint here
#    since we're only evaluating the *continuous* theoretical expression).
#    This constraint is what produces the triangular region.
# ==============================================================================
N_min, N_max = 3, 200          # population size range
k_min = 3                      # minimum degree

N_vals = np.arange(N_min, N_max + 1)
k_vals = np.arange(k_min, N_max)          # k up to N_max - 1

Ngrid, Kgrid = np.meshgrid(N_vals, k_vals)
Phi = np.full(Ngrid.shape, np.nan)

for i in range(Kgrid.shape[0]):
    for j in range(Ngrid.shape[1]):
        N = Ngrid[i, j]
        k = Kgrid[i, j]
        x_single = 1.0 / N
        if k_min <= k <= N - 1:          # triangular mask: k < N
            Phi[i, j] = phi1_theory(x_single, N, k)

kc_vals = np.array([theoretical_kc(a11, a12, a21, a22, N) for N in N_vals])


# ==========================================================
# Binary comparison with neutral fixation
# ==========================================================
# Theoretical critical-degree line
kc_plot = np.where((kc_vals >= k_min) & (kc_vals <= N_vals - 1),kc_vals,np.nan)


neutral = 1.0 / Ngrid

# Difference from neutral
Delta = Phi - neutral

# Binary matrix:
# 0 -> below neutral
# 1 -> above or equal to neutral
Binary = np.full_like(Phi, np.nan)

mask = ~np.isnan(Phi)
Binary[mask] = (Delta[mask] >= 0).astype(int)

# Two-color map
cmap = ListedColormap(["#F0B09A", "#AFC1D8"]) 

plt.figure(figsize=(9,7))

plt.pcolormesh(Ngrid,Kgrid,Binary,shading='nearest',cmap=cmap,vmin=0,vmax=1)

# boundary of allowed region
plt.plot(N_vals, N_vals-1, 'k--', lw=1.2)
plt.plot(N_vals,kc_plot,color='black',lw=2.0,label=rf'$k_{{rep}}(N)$')

plt.legend(fontsize=35)

# colorbar
cbar = plt.colorbar(ticks=[0.25, 0.75])
cbar.ax.set_yticklabels([r'$\Phi <  \frac{1}{N}$',r'$\Phi > \frac{1}{N}$'], fontsize=30)

plt.xlabel(r'$N$', fontsize=40)
plt.ylabel(r'$k$', fontsize=40)
# plt.title(rf'$\Phi(x=1/N)$, $\omega={omega}$',fontsize=20)

# Increase axis tick font size
plt.tick_params(axis='both', which='major', labelsize=30)

plt.xlim(N_min, N_max)
plt.ylim(k_min, N_max-1)

plt.grid()
plt.tight_layout()
plt.savefig("phi1_vs_neutral.png", dpi=300)
plt.show()
