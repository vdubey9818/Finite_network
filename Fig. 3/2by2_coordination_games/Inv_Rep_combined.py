import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy.integrate import quad

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'

# ==============================================================================
# 1. Payoff Matrix & Weak-Selection Parameter
# ==============================================================================
A = np.array([[4.0, 1.0],
              [3.0, 2.9]])

# A = np.array([[2.9, 3.0],
#               [1.0, 4.0]])



a11, a12 = A[0, 0], A[0, 1]
a21, a22 = A[1, 0], A[1, 1]

omega = 0.001      # weak selection strength
# x0 = 0.01           # fixed initial frequency (change if you want a different slice)

# ==============================================================================
# 2. Analytical Fixation Probability Phi_1(x; N, k)
#    (same formula as in your MC script, but now N and k are free variables)
# ==============================================================================
def replacement_criteria(N, k):
    term1 = (k + 1) * (a11 - a21) + (2*k-1)*(a12 - a22)
    term2 = (k - 2) * (a11 - a12 - a21 + a22)

    added_term = N*term1 + term2

    return added_term


def invasion_criteria(N, k):
    term1 = (k - 1)*a22 - a11 -(k-2)*a12
    term2 = (k - 2) * (a12 + a21 - a11 - a22)
    added_term = N*term1 + term2
    return added_term



def theoretical_k_rep(a11, a12, a21, a22,N):
    D = a11 - a12 - a21 + a22

    numerator = (N-2)*(a21 - a11 + a12 - a22)
    denominator = N*(a11 - a21 + 2*(a12 - a22)) + D
    if np.isclose(denominator, 0):
        kc = np.nan
    else:
        kc = numerator / denominator

    return kc


def theoretical_k_inv(a11, a12, a21, a22, N):
    temp = a12 + a21 - a11 - a22

    num = N*(a11 + a22 - 2*a12) + 2*temp
    den = N*(a22 - a12) + temp
    if np.isclose(den, 0):
        kc = np.nan
    else:
        kc = num / den
    return kc

# ==============================================================================
# 3. Build the (N, k) Grid
# ==============================================================================
N_min, N_max = 3, 200          # population size range
k_min = 3                      # minimum degree

N_vals = np.arange(N_min, N_max + 1)
k_vals = np.arange(k_min, N_max)          # k up to N_max - 1

Ngrid, Kgrid = np.meshgrid(N_vals, k_vals)
replacement = np.full(Ngrid.shape, np.nan)
invasion = np.full(Ngrid.shape, np.nan)

for i in range(Kgrid.shape[0]):
    for j in range(Ngrid.shape[1]):
        N = Ngrid[i, j]
        k = Kgrid[i, j]
        if k_min <= k <= N - 1:    
            replacement[i, j] = replacement_criteria(N, k)
            invasion[i, j] = invasion_criteria(N,k)

kc_vals_rep = np.array([theoretical_k_rep(a11, a12, a21, a22, N) for N in N_vals])
kc_vals_inv = np.array([theoretical_k_inv(a11, a12, a21, a22, N) for N in N_vals])


# ==========================================================
# Binary comparison with neutral fixation
# ==========================================================
#strategy 1 is ESS if two conditions are satisfied

ESS_Nk_strategy1 = np.ones(Ngrid.shape,dtype=bool)
valid = (Kgrid >= k_min) & (Kgrid <= Ngrid - 1)

ESS_Nk_strategy1 = (
    valid
    & (replacement < 0)
    & (invasion > 0)
)

# Plot only the ESS region; mask everything else
ESS_plot = np.ma.masked_where(~ESS_Nk_strategy1, ESS_Nk_strategy1)

# ================================================================
# 9. Plot
# ================================================================

fig, ax = plt.subplots(figsize=(10, 9))

ess_colors = ["#FCE3E1"]

cmap_ess = ListedColormap(ess_colors)

norm = BoundaryNorm(
    [0.5, 1.5],
    cmap_ess.N
)

# for strategy1 
cmap_ess = ListedColormap(["#FCE3E1"])

# cmap_ess = ListedColormap(["#DFEEF9"])


pcm = ax.pcolormesh(
    Ngrid,
    Kgrid,
    np.ma.masked_where(~ESS_Nk_strategy1, ESS_Nk_strategy1),
    shading='nearest',
    cmap=cmap_ess,
    vmin=0,
    vmax=1
)

from matplotlib.patches import Patch

# legend_elements = [
#     Patch(
#         facecolor=ess_colors[0],
#         label='Strategy 1 is ESS_Nk'
#     ),
#     Patch(
#         facecolor=ess_colors[1],
#         label='Strategy 1 is not ESS_Nk'
#     )
# ]

# ax.legend(
#     handles=legend_elements,
#     fontsize=13,
#     loc='upper left',
#     bbox_to_anchor=(1.01, 1.0)
# )

ax.plot(N_vals,N_vals - 1,color='black',linestyle='-',linewidth=1.5)
ax.contour(Ngrid, Kgrid, replacement,levels=[0],colors='black',
        linewidths=4,linestyles='-')
ax.contour(Ngrid, Kgrid, invasion,levels=[0],colors='black',
        linewidths=4,linestyles='-')

# ================================================================
# 11. Labels, ticks, and axes
# ================================================================

# -----------------------------
# Keep only bottom and right boundaries

ax.spines['top'].set_visible(False)
ax.spines['left'].set_visible(False)

ax.spines['bottom'].set_visible(True)
ax.spines['right'].set_visible(True)

ax.spines['bottom'].set_linewidth(1.5)
ax.spines['right'].set_linewidth(1.5)

# ax.plot(N_vals, kc_vals_rep, 'k--')
# ax.plot(N_vals, kc_vals_inv, 'g--')

ax.set_xlabel(r'$N$',fontsize=40)
ax.set_ylabel(r'$k$',fontsize=40)

ax.set_xlim(N_min,N_max)
ax.set_ylim(k_min,N_max - 1)

# Tick-label size
ax.tick_params(axis='x',which='both',bottom=True,top=False,
    labelbottom=True,labeltop=False,labelsize=30)

ax.tick_params(axis='y',which='both',left=False,right=True,
    labelleft=False,labelright=True,labelsize=30)

# Put k label on the right
ax.yaxis.set_label_position('right')

# Grid
ax.grid(True,linestyle=':',alpha=0.6)
plt.tight_layout()

filename = ("conditions_for_ESS_Nk.png")

plt.savefig(filename,dpi=300,bbox_inches='tight')
plt.show()
plt.close(fig)