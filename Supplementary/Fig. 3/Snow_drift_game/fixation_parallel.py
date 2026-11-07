import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
import os
import time
start_time = time.time()
# ==============================================================================
# 1. Model Parameters & Payoff Matrix Definition
# ==============================================================================
N = 50            # Population size
k = 6              # Degree of regular network
omega = 0.005       # Weak selection strength (omega << 1)
dt=1e-3
max_steps=1000000

# Payoff Matrix A = [[a11, a12], [a21, a22]]
# Example: Cooperator vs Defector / Prisoner's Dilemma or Snowdrift
A = np.array([[0.0, 5.0],
              [2.0, 3.0]])

# Extract payoff elements for readability
a11, a12 = A[0, 0], A[0, 1]
a21, a22 = A[1, 0], A[1, 1]

# calculate payoff quantities
b11, b22 = 0.0, 0.0
b12 = (a12 + a11 - a22 - a21) / (k - 2)
b21 = (a21 + a22 - a11 - a12) / (k - 2)

# c matrices
c11 = (-(k-2)*a11 + (k-2)*a11 - k*a11 + k*a11)/(k*(k-2))
c12 = (-(k-2)*a12 + (k-2)*a11 - k*a22 + k*a21)/(k*(k-2))

# d matrices
d11 = (-(k-2)*a11 + (5*k-6)*a11 - (3*k-2)*a11 - (k-2)*a11) / ((k-2)*(3*k-2))
d12 = (-(k-2)*a12 + (5*k-6)*a11 - (3*k-2)*a22 - (k-2)*a21) / ((k-2)*(3*k-2))

# ==============================================================================
# 2. Theoretical Functions (Drift, Diffusion, and Analytical Fixation)
# ==============================================================================
def drift_A(x):
    """ Drift term A(x) from theoretical SDE formulation """
    f = x * a11 + (1 - x) * a12
    f2 = x * a21 + (1 - x) * a22
    phi = x * f + (1 - x) * f2

    g = x * b11 + (1 - x) * b12
    
    Ahat = omega * ((k - 2)**2 / (k - 1)) * x * (f + g - phi)
    return Ahat

def diff_D(x):
    """ Noise amplitude D(x) = sqrt(B(x)) from theoretical SDE """
    f = x * a11 + (1 - x) * a12
    f2 = x * a21 + (1 - x) * a22
    phi = x * f + (1 - x) * f2
    
    psi1 = x * c11 + (1 - x) * c12

    xi1 = x * d11 + (1 - x) * d12
    
    pref0 = 2.0 * (k - 2) / (k - 1)
    pref1 = (k - 2)**2 / (k - 1)**2
    
    B = (pref0 * x * (1 - x) + 
         omega * pref1 * k * x * (f + psi1 - phi) + 
         omega * pref1 * (3*k - 2) * (x**2) * (phi - f - xi1)) / N
    
    # Guard against tiny numerical negative values under square root near boundaries
    return np.sqrt(np.maximum(B, 0))

# fixation probability theory
def phi1_theory(x):
    """ Analytical Fixation Probability Phi_1(x) under weak selection """
    term1 = (k - 2) * (a11 - a12 - a21 + a22) * x
    term2 = (k + 1) * (a11 - a21)
    term3 = (2*k - 1) * (a12 - a22)
    
    added_term = term1 + term2 + term3
    return x + (omega * N * x * (1 - x) / 6.0) * added_term


# ==============================================================================
# 3. Monte Carlo Trajectory Simulation Function
# ==============================================================================

def single_trial(x0):
    """
    Simulates ONE trajectory.
    Returns 1 if type-1 fixes,
            0 if type-2 fixes.
    """

    x = x0
    sqrt_dt = np.sqrt(dt)

    for _ in range(max_steps):

        drift = drift_A(x)
        diff = diff_D(x)

        xi = np.random.normal()

        x_next = x + drift*dt + diff*sqrt_dt*xi

        if x_next >= 1:
            return 1

        if x_next <= 0:
            return 0

        x = x_next

    # Did not reach either absorbing boundary
    return None


num_workers = max(1, os.cpu_count() - 6)
def simulate_fixation_probability(x0,num_trials):

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(single_trial,[x0]*num_trials))

     # Convert None -> -1
    results = np.array([-1 if r is None else r for r in results],dtype=np.int8)

    return results

    # if len(results) != num_trials:
    #     print(f"{num_trials-len(results)} trajectories did not fix.")

    # return np.mean(results)



# ==============================================================================
# 5. Main Simulation
# ==============================================================================

if __name__ == "__main__":

    eps = 1e-8

    x_initial_points = np.linspace(eps,1.0 - eps,30)

    num_trials_per_point = 2000

    # Array to store every individual fixation event
    fixation_results = np.empty((len(x_initial_points), num_trials_per_point),dtype=np.int8)

    print("Running SDE Monte Carlo simulations...\n")

    for i, x0 in enumerate(x_initial_points):

        results = simulate_fixation_probability(x0,num_trials_per_point)

        fixation_results[i, :] = results

        # Calculate fixation probability only for reporting
        fixed_results = results[results != -1]
        print(
        f"x0 = {x0:.4f} | "
        f"type-1 = {np.sum(results == 1)} | "
        f"type-2 = {np.sum(results == 0)} | "
        f"not fixed = {np.sum(results == -1)}")

        # if len(fixed_results) > 0:
        #     p_fix = np.mean(fixed_results)
        # else:
        #     p_fix = np.nan

        # n_not_fixed = np.sum(results == -1)

        # print(f"x0 = {x0:.6f} | "f"Phi = {p_fix:.4f} | "f"not fixed = {n_not_fixed}")

    # ==========================================================================
    # 6. Save Simulation Data
    # ==========================================================================

    filename = (f"fixation_data_N{N}_k{k}_omega{omega}.npz")

    np.savez(filename,x_initial_points=x_initial_points,
        fixation_results=fixation_results,N=N,k=k,omega=omega,
        dt=dt,max_steps=max_steps,num_trials_per_point=num_trials_per_point)

    print("\nSimulation data saved to:")
    print(filename)

    print("\nData shape:")
    print(fixation_results.shape)

    end_time = time.time()
    runtime = end_time - start_time

    print(f"\nRuntime: {runtime:.6f} seconds")