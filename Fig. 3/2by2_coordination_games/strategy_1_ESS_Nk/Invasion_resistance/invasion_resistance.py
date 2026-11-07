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
A = np.array([[4.0, 1.0],
              [3.0, 2.9]])

a11, a12 = A[0, 0], A[0, 1]
a21, a22 = A[1, 0], A[1, 1]

omega = 0.001      # weak selection strength
# x0 = 0.01           # fixed initial frequency (change if you want a different slice)

# ==============================================================================
# 2. Analytical Fixation Probability Phi_1(x; N, k)
#    (same formula as in your MC script, but now N and k are free variables)
# ==============================================================================
def invasion_cond(x, N, k):
    term1 = (k - 1)*a22 - a11 -(k-2)*a12
    term2 = (k - 2) * (a12 + a21 - a11 - a22)
    added_term = N*term1 + term2
    return added_term


def theoretical_kc(a11, a12, a21, a22, N):
    temp = a12 + a21 - a11 - a22

    num = N*(a11 + a22 - 2*a12) + 2*temp
    den = N*(a22 - a12) + temp

    return num / den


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
inv_cond = np.full(Ngrid.shape, np.nan)

for i in range(Kgrid.shape[0]):
    for j in range(Ngrid.shape[1]):
        N = Ngrid[i, j]
        k = Kgrid[i, j]
        x_single = 1.0 / N
        if k_min <= k <= N - 1:          # triangular mask: k < N
            inv_cond[i, j] = invasion_cond(x_single, N, k)

kc_vals = np.array([theoretical_kc(a11, a12, a21, a22, N) for N in N_vals])


# ==========================================================
# Binary comparison with neutral fixation
# ==========================================================
# Theoretical critical-degree line
kc_plot = np.where((kc_vals >= k_min) & (kc_vals <= N_vals - 1),kc_vals,np.nan)




# Difference from neutral
Delta = inv_cond

# Binary matrix:
# 0 -> below neutral
# 1 -> above or equal to neutral
Binary = np.full_like(inv_cond, np.nan)

mask = ~np.isnan(inv_cond)
Binary[mask] = (Delta[mask] >= 0).astype(int)

# Two-color map
cmap = ListedColormap(["#AFC1D8", "#F0B09A"])

plt.figure(figsize=(9,7))

plt.pcolormesh(Ngrid,Kgrid,Binary,shading='nearest',cmap=cmap,vmin=0,vmax=1)

# boundary of allowed region
plt.plot(N_vals, N_vals-1, 'k--', lw=1.2)
plt.plot(N_vals,kc_plot,color='black',lw=2.0,label=rf'$k_{{rep}}(N)$')

plt.legend(fontsize=35)

# colorbar
cbar = plt.colorbar(ticks=[0.25, 0.75])
cbar.ax.set_yticklabels([r'$inv < 0$',r'$inv > 0$'], fontsize=30)

plt.xlabel(r'$N$', fontsize=40)
plt.ylabel(r'$k$', fontsize=40)
# plt.title(rf'$\omega={omega}$',fontsize=20)

# Increase axis tick font size
plt.tick_params(axis='both', which='major', labelsize=30)

plt.xlim(N_min, N_max)
plt.ylim(k_min, N_max-1)

plt.grid()
plt.tight_layout()
plt.savefig("inv_cond1_vs_neutral.png", dpi=300)
plt.show()
