import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'


# ================================================================
# Parameters
# ================================================================

V = 1.0
C=1.1

omega = 0.001
mu = 10
gamma = 0.1


# ================================================================
# 2. Three payoff-matrix scenarios
# ================================================================

A1 = np.array([
        [V/2,   V/4,       0],
        [3*V/4,       V/2,         (V - C)/4],
        [V, (3*V - C)/4,       (V-C)/2]
    ], dtype=float)


A2 = np.array([
        [(V - C)/2, (3*V - C)/4,     V      ],
        [(V - C)/4,       V/2,         3*V/4],
        [0, V/4,       V/2]
    ], dtype=float)

A3 = np.array([
        [(V - C)/2, V,           (3*V - C)/4],
        [0.0,       V/2,         V/4],
        [(V - C)/4, 3*V/4,       V/2]
    ], dtype=float)



payoff_matrices = [A1, A2, A3]

scenario_names = [
    r'$\mathrm{Scenario\ 1}: \ \mathrm{diag}(s_2,s_3,s_1)$',
    r'$\mathrm{Scenario\ 2}: \ \mathrm{diag}(s_1,s_3,s_2)$',
    r'$\mathrm{Scenario\ 3}: \ \mathrm{diag}(s_1,s_2,s_3)$']


# ================================================================
# Replacement criteria
# ================================================================

def replacement_criteria(A, N, k, mu, gamma):

    a11, a12, a13 = A[0, 0], A[0, 1], A[0, 2]
    a21, a22, a23 = A[1, 0], A[1, 1], A[1, 2]
    a31, a32, a33 = A[2, 0], A[2, 1], A[2, 2]
    Bmat = np.zeros((3,3))
    for i in range(3):
            for j in range(3):
                Bmat[i,j] = (A[i,j]+A[i,i]-A[j,j]-A[j,i])/(k-2)
    b12,b13 = Bmat[0,1], Bmat[0,2]
    b21,b23 = Bmat[1,0], Bmat[1,2]
    b31,b32 = Bmat[2,0], Bmat[2,1]

    # ---------------------------
    # Criterion 1
    #alpha coefficients
    alpha1 = 2*a13+3*b13-2*a33+a11-a31
    alpha2 = -3*a13-3*b13+3*a33
    alpha3 = -a11+a13+a31-a33
    alpha4 = 2*a12-2*a13+3*b12-3*b13-a23-a32+3*a33+a31-a21-a22
    alpha5 = -a12+a13-a21+a23+a31+a32-2*a33
    alpha6 = -a22+a23+a32-a33
    x1=mu*gamma/N
    x2=mu*(1-gamma)/N
    Rep1 = (alpha1*x1 + alpha2*x1**2 +alpha3*x1**3 + alpha4*x1*x2
                 + alpha5*x1**2*x2 + alpha6*x1*x2**2)

    # --------------------------
    # Criterion 2
    #beta coefficients
    beta1 = 2*a23+3*b23-2*a33+a22-a32
    beta2 = -3*a23-3*b23+3*a33
    beta3 = -a22+a23+a32-a33
    beta4 = 2*a21-2*a23+3*b21-3*b23-a13-a31+3*a33-a11-a12+a32
    beta5 = -a12+a13-a21+a23+a32-2*a33+a31
    beta6 = -a11+a13+a31-a33

    Rep2 = (beta1*x2 + beta2*x2**2 + beta3*x2**3 + beta4*x1*x2
                + beta5*x1*x2**2 + beta6*x1**2*x2)

    return Rep1, Rep2



# ================================================================
# Invasion criteria
# ================================================================

def invasion_criteria(A, N, k, mu, gamma):

    a11, a12, a13 = A[0, 0], A[0, 1], A[0, 2]
    a21, a22, a23 = A[1, 0], A[1, 1], A[1, 2]
    a31, a32, a33 = A[2, 0], A[2, 1], A[2, 2]

    # ------------------------------------
    # Criterion 1
    R1 = (gamma*(a31 - a11 - a32 + a12) + (a32 - a12 - a33 + a13))
    Inv1 = (N*((a33 - a11)+(k - 2)*(a33 - a13))+(k - 2)*mu*R1)

    # ------------------------------------
    # Criterion 2
    R2 = (gamma*(a31 - a21 - a32 + a22) + (a32 - a22 - a33 + a23))
    Inv2 = (N*((a33 - a22)+(k - 2)*(a33 - a23))+(k - 2)*mu*R2)

    return Inv1, Inv2




# ================================================================
# Critical-k_rep calculation (replacement)
# ================================================================

def theoretical_k_rep(A, N, mu, gamma):

    a11, a12, a13 = A[0, 0], A[0, 1], A[0, 2]
    a21, a22, a23 = A[1, 0], A[1, 1], A[1, 2]
    a31, a32, a33 = A[2, 0], A[2, 1], A[2, 2]


    # =======================================
    # Critical k for Rep1 = 0

    EuA_11 = ((a13 - a33)+(a31 - a11))
    EuA_12 = gamma*(-3*a13+3*a33+3*a11-3*a31)+(1-gamma)*(a21+a22-a13-a31
                                    +3*a33+a12-2*a23-2*a32)
    alpha3 = -a11+a13+a31-a33
    alpha5 = -a12+a13-a21+a23+a31+a32-2*a33
    alpha6 = -a22+a23+a32-a33

    EuA_13 = gamma**2*alpha3+gamma*(1-gamma)*alpha5+(1-gamma)**2*alpha6
    EuA_14 = (2*(a13 - a33)+(a11 - a31))
    EuA_15 = gamma*(-3*a13+3*a33)+(1-gamma)*(2*a12-2*a13-a23
                                    -a32+3*a33+a31-a21-a22)

    numerator_1 = (N**2*EuA_11+N*mu*EuA_12+2*mu**2*EuA_13)
    denominator_1 = (N**2*EuA_14+N*mu*EuA_15+mu**2*EuA_13)

    if np.isclose(denominator_1, 0):
        kc1 = np.nan
    else:
        kc1 = numerator_1 / denominator_1


    # ==========================================
    # Critical k for Rep2 = 0

    EuA_21 = ((a23 - a33)+(a32 - a22))
    EuA_22 = (1-gamma)*(-3*a23+3*a33+3*a22-3*a32)+gamma*(a21+a12+a11-a23-a32
                                    +3*a33-2*a13-2*a31)
    beta3 = -a22+a23+a32-a33
    beta5 = -a12+a13-a21+a23+a32-2*a33+a31
    beta6 = -a11+a13+a31-a33

    EuA_23 = (1-gamma)**2*beta3+gamma*(1-gamma)*beta5+gamma**2*beta6
    EuA_24 = (2*(a23 - a33)+(a22 - a32))
    EuA_25 = (1-gamma)*(-3*a23+3*a33)+gamma*(2*a21-2*a23-a13
                                    -a31+3*a33-a11-a12+a32)

    numerator_2=(N**2*EuA_21+N*mu*EuA_22+2*mu**2*EuA_23)
    denominator_2=(N**2*EuA_24+N*mu*EuA_25+mu**2*EuA_23)

    if np.isclose(denominator_2, 0):
        kc2 = np.nan
    else:
        kc2 = numerator_2 / denominator_2

    return kc1, kc2



# ================================================================
# Critical-k_inv calculation (invasion)
# ================================================================

def theoretical_k_inv(A, N, mu, gamma):

    a11, a12, a13 = A[0, 0], A[0, 1], A[0, 2]
    a21, a22, a23 = A[1, 0], A[1, 1], A[1, 2]
    a31, a32, a33 = A[2, 0], A[2, 1], A[2, 2]

    # -------------------------------------------
    # Critical k for Inv1 = 0

    Eu_11 = a33 - 2*a13 + a11
    Eu_12 = a33 - a13

    R1 = (gamma *(a31 - a11 - a32 + a12)+(a32 - a12 - a33 + a13))

    numerator_1 = N * Eu_11 + 2 * mu * R1
    denominator_1 = N * Eu_12 + mu * R1

    if np.isclose(denominator_1, 0):
        kc1 = np.nan
    else:
        kc1 = numerator_1 / denominator_1

    # ---------------------------------------------
    # Critical k for Inv2 = 0

    Eu_21 = a33 - 2*a23 + a22
    Eu_22 = a33 - a23

    R2 = (gamma*(a31 - a21 - a32 + a22)+(a32 - a22 - a33 + a23))

    numerator_2 = N * Eu_21 + 2 * mu * R2
    denominator_2 = N * Eu_22 + mu * R2

    if np.isclose(denominator_2, 0):
        kc2 = np.nan
    else:
        kc2 = numerator_2 / denominator_2

    return kc1, kc2



# ================================================================
# 5. N-k grid
# ================================================================

N_min = 11
N_max = 200

k_min = 3

N_vals = np.arange(N_min, N_max + 1)
k_vals = np.arange(k_min, N_max)

Ngrid, Kgrid = np.meshgrid(N_vals, k_vals)

# ================================================================
# 6. Calculate all six replacement and six invasion criteria
# ================================================================
# Three scenarios × two rep conditions
Rep1_all = []
Rep2_all = []

# Three scenarios × two inv conditions
Inv1_all = []
Inv2_all = []

kc1_rep_all = []
kc2_rep_all = []

kc1_inv_all = []
kc2_inv_all = []

for A in payoff_matrices:
    # ------------------------------------------------------------
    # Arrays for this scenario
    # ------------------------------------------------------------
    Rep1 = np.full(Ngrid.shape, np.nan)
    Rep2 = np.full(Ngrid.shape, np.nan)
    Inv1 = np.full(Ngrid.shape, np.nan)
    Inv2 = np.full(Ngrid.shape, np.nan)

    # ------------------------------------------------------------
    # Calculate replacement and invasion criteria
    for i in range(Kgrid.shape[0]):
        for j in range(Ngrid.shape[1]):
            N = Ngrid[i, j]
            k = Kgrid[i, j]
            # Only physically allowed region:
            # k <= N-1
            if k <= N - 1:
                Rep1[i, j], Rep2[i, j] = replacement_criteria(A,N,k,mu,gamma)
                Inv1[i, j], Inv2[i, j] = invasion_criteria(A,N,k,mu,gamma)

    Rep1_all.append(Rep1)
    Rep2_all.append(Rep2)
    Inv1_all.append(Inv1)
    Inv2_all.append(Inv2)

    # -----------------------------------------
    # Critical curves
    kc1_rep = []
    kc2_rep = []
    kc1_inv = []
    kc2_inv = []
    for N in N_vals:
        k1, k2 = theoretical_k_rep(A,N,mu,gamma)
        kc1_rep.append(k1)
        kc2_rep.append(k2)
        k1, k2 = theoretical_k_inv(A,N,mu,gamma)
        kc1_inv.append(k1)
        kc2_inv.append(k2)

    kc1_rep_all.append(np.array(kc1_rep))
    kc2_rep_all.append(np.array(kc2_rep))
    kc1_inv_all.append(np.array(kc1_inv))
    kc2_inv_all.append(np.array(kc2_inv))


# ================================================================
# 7. Determine where ALL conditions are satisfied
# ================================================================

#strategy 1 is ESS if all four conditions are satisfied
ESS_Nk_strategy1 = np.ones(Ngrid.shape,dtype=bool)
ESS_Nk_strategy1 &= (Rep1_all[0] < 0)
ESS_Nk_strategy1 &= (Rep2_all[0] < 0)
ESS_Nk_strategy1 &= (Inv1_all[0] > 0)
ESS_Nk_strategy1 &= (Inv2_all[0] > 0)

#strategy 2 is ESS if all four conditions are satisfied
ESS_Nk_strategy2 = np.ones(Ngrid.shape,dtype=bool)
ESS_Nk_strategy2 &= (Rep1_all[1] < 0)
ESS_Nk_strategy2 &= (Rep2_all[1] < 0)
ESS_Nk_strategy2 &= (Inv1_all[1] > 0)
ESS_Nk_strategy2 &= (Inv2_all[1] > 0)

#strategy 3 is ESS if all four conditions are satisfied
ESS_Nk_strategy3 = np.ones(Ngrid.shape,dtype=bool)
ESS_Nk_strategy3 &= (Rep1_all[2] < 0)
ESS_Nk_strategy3 &= (Rep2_all[2] < 0)
ESS_Nk_strategy3 &= (Inv1_all[2] > 0)
ESS_Nk_strategy3 &= (Inv2_all[2] > 0)

# -----------------------------------------------
# Seven mutually exclusive ESS_Nk regions

S1 = ESS_Nk_strategy1
S2 = ESS_Nk_strategy2
S3 = ESS_Nk_strategy3

# All three are ESS_Nk
ESS_123 = S1 & S2 & S3

# Exactly two are ESS_Nk
ESS_12 = S1 & S2 & (~S3)
ESS_13 = S1 & S3 & (~S2)
ESS_23 = S2 & S3 & (~S1)

# Exactly one is ESS_Nk
ESS_1 = S1 & (~S2) & (~S3)
ESS_2 = S2 & (~S1) & (~S3)
ESS_3 = S3 & (~S1) & (~S2)


# ================================================================
# 8. Create binary background
# ================================================================
ESS_region = np.full(Ngrid.shape, np.nan)

# 1 = strategy 1 only
ESS_region[ESS_1] = 1

# 2 = strategy 2 only
ESS_region[ESS_2] = 2

# 3 = strategy 3 only
ESS_region[ESS_3] = 3

# 4 = strategies 1 and 2
ESS_region[ESS_12] = 4

# 5 = strategies 1 and 3
ESS_region[ESS_13] = 5

# 6 = strategies 2 and 3
ESS_region[ESS_23] = 6

# 7 = all three
ESS_region[ESS_123] = 7


# ================================================================
# 9. Plot
# ================================================================

fig, ax = plt.subplots(figsize=(10, 9))
# ---------------------------------------------------------------
# Two-color background
# ---------------------------------------------------------------

ess_colors = [
    "#FCE3E1",   # 1 only        → Very Light Red / Soft Blush
    "#DFEEF9",   # 2 only        → Very Light Blue / Powder Blue
    "#DCF6E6",   # 3 only        → Very Light Green / Pale Mint
    "#FCF5D2",   # 1 & 2         → Very Light Yellow / Pale Cream
    "#F6F6F6",   # 1 & 3         → Very Light Gray / Off-White
    "#FAE6D1",   # 2 & 3         → Very Light Teal / Pale Seafoam
    "#DAF6F1"    # 1 & 2 & 3     → Very Light Orange / Soft Apricot
]

cmap_ess = ListedColormap(ess_colors)

norm = BoundaryNorm(
    np.arange(0.5, 8.5, 1),
    cmap_ess.N
)

pcm = ax.pcolormesh(Ngrid,Kgrid,np.ma.masked_invalid(ESS_region),
    shading='nearest',cmap=cmap_ess,norm=norm)

from matplotlib.patches import Patch

# legend_elements = [
#     Patch(
#         facecolor=ess_colors[0],
#         label='Strategy 1 only'
#     ),
#     Patch(
#         facecolor=ess_colors[1],
#         label='Strategy 2 only'
#     ),
#     Patch(
#         facecolor=ess_colors[2],
#         label='Strategy 3 only'
#     ),
#     Patch(
#         facecolor=ess_colors[3],
#         label='Strategies 1 and 2'
#     ),
#     Patch(
#         facecolor=ess_colors[4],
#         label='Strategies 1 and 3'
#     ),
#     Patch(
#         facecolor=ess_colors[5],
#         label='Strategies 2 and 3'
#     ),
#     Patch(
#         facecolor=ess_colors[6],
#         label='All three strategies'
#     )
# ]

# ax.legend(
#     handles=legend_elements,
#     fontsize=13,
#     loc='upper left',
#     bbox_to_anchor=(1.01, 1.0)
# )
#  Plot k = N-1 boundary
ax.plot(N_vals,N_vals - 1,color='black',linestyle='-',linewidth=1.8)


scenario_colors = ['red', 'blue', 'green']

for i in range(3):

    color = scenario_colors[i]

    # Scenario i, Rep1 = 0
    ax.contour(Ngrid, Kgrid, Rep1_all[i],levels=[0],colors=[color],
        linewidths=5,linestyles='-')

    # Scenario i, Inv1 = 0
    ax.contour(Ngrid, Kgrid, Inv1_all[i],levels=[0],colors=[color],
        linewidths=5,linestyles='--')


    # Scenario i, Rep2 = 0
    ax.contour(Ngrid, Kgrid, Rep2_all[i],levels=[0],colors=[color],
        linewidths=5,linestyles=':')

    # Scenario i, Inv2 = 0
    ax.contour(Ngrid, Kgrid, Inv2_all[i],levels=[0],colors=[color],
        linewidths=5,linestyles='-.')



# ================================================================
# 11. Labels and parameters
# ================================================================
ax.set_xlabel(r'$N$',fontsize=40)
ax.set_ylabel(r'$k$',fontsize=40)

ax.set_xlim(N_min,N_max)
ax.set_ylim(k_min,N_max - 1)

ax.tick_params(axis='y',which='both',left=False,right=True,
    labelleft=False,labelright=True,labelsize=30)

ax.tick_params(axis='x',which='both',bottom=True,top=False,
    labelbottom=True,labeltop=False,labelsize=30)
ax.yaxis.set_label_position('right')
# Grid
ax.grid(True,linestyle=':',alpha=0.6)

ax.spines['top'].set_visible(False)
ax.spines['left'].set_visible(False)

ax.spines['bottom'].set_visible(True)
ax.spines['right'].set_visible(True)

ax.spines['bottom'].set_linewidth(1.5)
ax.spines['right'].set_linewidth(1.5)

# ================================================================
# 13. Parameter annotation
# ================================================================

# ax.text(0.03,0.96,rf'$\gamma={gamma}$',transform=ax.transAxes,
#     fontsize=40,va='top')

# ================================================================
# 15. Save
# ================================================================
plt.tight_layout()

filename = (
    f"all_four_conditions_for_ESS_Nk_"
    f"C_{C:.2f}_"
    f"V_{V:.2f}_"
    f"gamma_{gamma}.png"
)

plt.savefig(filename,dpi=300,bbox_inches='tight')
plt.show()
plt.close(fig)