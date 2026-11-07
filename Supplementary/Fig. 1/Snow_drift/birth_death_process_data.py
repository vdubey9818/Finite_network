import networkx as nx
import matplotlib.pyplot as plt
import random
import math
import numpy as np
import time
import os
import concurrent.futures
start_time = time.time()

#====================================================
#control parameters
#====================================================
m = 2  # number of (pheno-)types
A = np.array([[0, 5],[2,  3]]) #payoff matrix

omega=0.01 #selection strength
N, k = 50, 6 #number of agents, degree of the network k>2

#==============================================================
# Divide N into two integer parts 
#==============================================================
def divide_into_two(N, percents):
    if len(percents) != 2 or not math.isclose(sum(percents), 1.0):
        raise ValueError("percents must have 2 values summing to 1.")
    n1 = round(N * percents[0])
    return n1, N - n1


# =============================================================
# Assign types and colors
# =============================================================
# Color map
color_map = {0: "green", 1: "red"}

def assign_type_color(G,x1):
    percents = (x1, 1-x1)
    n1, n2 = divide_into_two(N, percents)
    types = [0]*n1 + [1]*n2 #starting with a fix number of different types
    random.shuffle(types)  #type 1---cooperator, type 2---defector
    for i, node in enumerate(G.nodes()):
        # print(node)
        node_type = types[i]
        G.nodes[node]["type"] = node_type
        G.nodes[node]["color"] = color_map[node_type]
        # print(G.nodes[node]["type"])
        # print(G.nodes[node]['color'])

# =======================================================================
# fitness calculation; with neigbours; 1-omega + omega*sum_lk_la_{il}
# =======================================================================

def fitness_of_node(G, u, m=2):
    i = G.nodes[u]["type"]
    # print(i)
    nbr_types = np.array([G.nodes[v]["type"] for v in G.neighbors(u)], dtype=int)
    # print(nbr_types)
    # counts the number of different neighbors
    k_arr = np.bincount(nbr_types, minlength=m)   # shape (m,)
    # print(type(k_arr))
    F_i=float(A[i] @ k_arr)
    # print(F_i)
    return 1-omega+omega*F_i

#assign fitness to all the nodes
def calculate_fitness_of_all_nodes(G):
    for node in G.nodes():
        # print('node',node)
        G.nodes[node]["fitness"]=fitness_of_node(G,node)
        # print(G.nodes[node]["fitness"])
    #fitness cannot be negative as it is being used as probabilities
    if any(G.nodes[node]["fitness"] < 0 for node in G.nodes()):
        print("Negative fitness found")

#========================================================
# single birth death process
#========================================================

def birth_death_process(G):
    calculate_fitness_of_all_nodes(G)
    nodes = list(G.nodes())
    fitness = np.array([G.nodes[u]["fitness"] for u in nodes], dtype=float)

    # 1) pick birth node proportional to fitness
    birth = random.choices(nodes, weights=fitness, k=1)[0]
    # print(birth,G.nodes[birth])

    # 2) pick one of its neighbors to die
    neighbors = list(G.neighbors(birth))
    # print(birth, list(G.neighbors(birth)))
    death = random.choice(neighbors)
    # print(death,G.nodes[death])

    # 3) replacement: copy type and color; from birth -> death
    birth_type = G.nodes[birth]["type"]
    G.nodes[death]["type"] = birth_type
    G.nodes[death]["color"] = G.nodes[birth]["color"]
    G.nodes[death]["fitness"]=0.0
    # print(death,G.nodes[death])


#============================================================
# collecting the frequencies of each type
#============================================================

def type_freqs(G):
    nodes = list(G.nodes())
    # print(nodes)
    # collect types as 1..m-1 integers
    t = np.array([G.nodes[u]["type"] for u in nodes], dtype=int)
    # print('t',t)
    # bincount on 0..m-1
    counts = np.bincount(t, minlength=m)
    # print(counts,counts.sum())
    freqs = counts / counts.sum()
    # print(freqs)
    return freqs

#========================================================
# running the BD process for T time steps
#========================================================
def run_bd_T_steps(G,T):
    traj_freq = np.zeros((T+1, m), dtype=float)
    # initial frequency
    f0 = type_freqs(G)
    traj_freq[0] = f0
    for t in range(1, T+1):
        birth_death_process(G)
        ft = type_freqs(G)
        traj_freq[t] = ft
    return traj_freq  # shape (T+1, m), row t is x(t)

# =============================================================
# Run the simulation for a single seed
# =============================================================
def run_single_realization(config):
    """Worker function executed by individual CPU cores."""
    x1_idx, seed_idx, x1, num_seeds, k, N = config

    # Compute the unique global seed
    global_seed = x1_idx * num_seeds + seed_idx

    # Seed the local process
    random.seed(global_seed)
    np.random.seed(global_seed)

    # Generate graph and execute dynamics
    G = nx.random_regular_graph(d=k, n=N, seed=global_seed)
    assign_type_color(G, x1)

    traj_freq = run_bd_T_steps(G, T=1000)
    t = np.arange(traj_freq.shape[0]) / N
    X = traj_freq[:, :2]

    return (t, X)


# ================================================
# Parallel execution of "run_single_realization"
# ================================================

if __name__ == "__main__":
    initial_x1_values = np.linspace(0.02, 0.98, 101)
    num_seeds = 1000

    tasks = []
    for x1_idx, x1 in enumerate(initial_x1_values):
        for seed_idx in range(num_seeds):
            tasks.append((x1_idx, seed_idx, x1, num_seeds, k, N))

    # Hardcoding to optimal high-performance core limit
    num_workers = 30
    print(f"Starting parallel execution of {len(tasks)} runs across {num_workers} performance cores")

    runs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = executor.map(run_single_realization, tasks, chunksize=200)

        for idx, res in enumerate(results):
            runs.append(res)
            if (idx + 1) % 1000 == 0:
                print(f"Completed {idx + 1}/{len(tasks)} trajectories")


# ====================================
# SAVE TO DISK
# ====================================


print("\n=== VERIFICATION BEFORE SAVING ===")

print(f"Total trajectories collected: {len(runs)}")
print(f"Shape of first run - Time array: {runs[0][0].shape}, "
      f"State Matrix: {runs[0][1].shape}")
print(f"Shape of last run - Time array: {runs[-1][0].shape}, "
      f"State Matrix: {runs[-1][1].shape}")
print(f"Print arbitrary value: {runs[5][0][16]}, "
      f"State Matrix: {runs[5][1][16]}")

# Convert runs into arrays
t = runs[0][0]
X_all = np.stack([X for t_i, X in runs], axis=0)

print(f"Complete trajectory array shape: {X_all.shape}")

filename = "BD_process_runs_data.npz"

np.savez_compressed(
    filename,
    time=t,
    trajectories=X_all,
    initial_x1=initial_x1_values,
    N=N,
    k=k,
    T=1000,
    num_seeds=num_seeds
)

print(f"Successfully saved {len(runs)} realizations to {filename}")

end_time = time.time()
runtime = end_time - start_time
print(f"Runtime: {runtime:.6f} seconds")