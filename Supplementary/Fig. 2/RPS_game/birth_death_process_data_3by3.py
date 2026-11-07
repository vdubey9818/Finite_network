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
m = 3  # number of (pheno-)types
A = np.array([[2, 1, 3],[3, 2, 1],[1, 3, 2]],dtype=np.float32) #Rock-Paper-Scissor game's payoff matrix

omega=0.01 #selection strength
N, k = 50, 6 #number of agents, degree of the network k>2

#============================================================
# Divide integer N into three integer parts 
#============================================================
def divide_into_parts(N, percents):
    if not math.isclose(sum(percents), 1.0, rel_tol=1e-7):
        raise ValueError("Percentages must sum to 1.0")

    # Initial allocation using floor (or round)
    parts = [math.floor(N * p) for p in percents]
    
    # Calculate how much total weight is missing due to rounding off
    diff = N - sum(parts)
    
    # Find the remainders (decimal parts) and sort by the largest remainder
    remainders = [(N * p - parts[i], i) for i, p in enumerate(percents)]
    remainders.sort(reverse=True, key=lambda x: x[0])
    
    # Distribute the missing +1s to the elements with the largest remainders
    for k in range(diff):
        idx = remainders[k][1]
        parts[idx] += 1

    return tuple(parts)

# =============================================================
# Assign types and colors
# =============================================================
# Color map
color_map = {0: "green", 1: "red", 2: "blue"}

def assign_type_color(G,x1,x2):
    percents = (x1, x2, 1-x1-x2)
    n1, n2, n3= divide_into_parts(N, percents)
    types = [0]*n1 + [1]*n2 + [2]*n3 #starting with a fix number of different types
    random.shuffle(types)
    # print(types)
    # print(G.nodes)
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

def fitness_of_node(G, u, m=3):
    i = G.nodes[u]["type"]
    # print(i)
    nbr_types = np.array([G.nodes[v]["type"] for v in G.neighbors(u)], dtype=int)
    # print(nbr_types)
    # counts the number of different neighbors
    k_arr = np.bincount(nbr_types, minlength=m)   # shape (m,)
    # print(k_arr)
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
        raise ValueError("Negative fitness found")




#========================================================
# single birth death process
#========================================================

def birth_death_process(G):
    calculate_fitness_of_all_nodes(G)
    nodes = list(G.nodes())
    fitness = np.array([G.nodes[u]["fitness"] for u in nodes], dtype=np.float32)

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
    traj_freq = np.zeros((T+1, m), dtype=np.float32)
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
    x1_idx, x2_idx, seed_idx, x1, x2, num_seeds, len_x2, k, N = config

    # Compute the unique global seed
    global_seed = (x1_idx * len_x2 + x2_idx) * num_seeds + seed_idx

    # Seed the local process
    random.seed(global_seed)
    np.random.seed(global_seed)

    # Generate graph and execute dynamics
    G = nx.random_regular_graph(d=k, n=N, seed=global_seed)
    assign_type_color(G, x1, x2)

    traj_freq = run_bd_T_steps(G, T=1000)
    t = np.arange(traj_freq.shape[0], dtype=np.float32) / np.float32(N)
    X = traj_freq[:, :3].astype(np.float32, copy=False)
    return (t, X)


# ================================================
# Parallel execution and saving to a single NPZ
# ================================================

# ================================================
# Parallel execution and saving to NPZ chunks
# ================================================

if __name__ == "__main__":

    initial_x1_values = np.linspace(0.02, 0.98, 51)
    initial_x2_values = np.linspace(0.02, 0.98, 51)
    num_seeds = 1500

    tasks = []

    for x1_idx, x1 in enumerate(initial_x1_values):
        for x2_idx, x2 in enumerate(initial_x2_values):

            if x1 + x2 >= 1.0:
                continue

            for seed_idx in range(num_seeds):

                tasks.append((x1_idx,x2_idx,seed_idx,x1,
                        x2,num_seeds,len(initial_x2_values),k,N))

    # Change according to your CPU
    num_workers = 25

    print(f"Starting parallel execution of "
        f"{len(tasks)} runs across {num_workers} performance cores")

    # -----------------------------------------------
    # Output directory
    # -----------------------------------------------

    output_dir = "BD_process_runs_data"
    os.makedirs(output_dir, exist_ok=True)

    # Number of trajectories saved in each NPZ file
    chunk_size = 1000

    buffer = []
    chunk_idx = 0

    # -----------------------------------------------
    # Run simulations
    # -----------------------------------------------

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:

        results = executor.map(run_single_realization,tasks,chunksize=500)

        for idx, res in enumerate(results):

            buffer.append(res)

            # ---------------------------------------
            # Save every 1000 trajectories
            # ---------------------------------------

            if len(buffer) == chunk_size:

                # All trajectories have the same time array
                t = buffer[0][0]

                # Extract and stack trajectory arrays
                X_all = np.stack([X for t_i, X in buffer],axis=0)

                # File name
                filename = os.path.join(output_dir,f"runs_{chunk_idx:05d}.npz")

                # Save compressed NPZ
                np.savez_compressed(filename,time=t,trajectories=X_all)

                print(f"Saved chunk {chunk_idx}: "
                    f"{X_all.shape} -> {filename}")

                # Clear memory
                buffer.clear()
                chunk_idx += 1

            # ---------------------------------------
            # Progress information
            # ---------------------------------------

            if (idx + 1) % 1500 == 0:
                percent = (100 * (idx + 1) / len(tasks))

                print(f"Completed {idx + 1}/{len(tasks)} "
                    f"trajectories ({percent:.2f}%)")

        # -------------------------------------------
        # Save remaining trajectories
        # -------------------------------------------

        if buffer:

            t = buffer[0][0]

            X_all = np.stack([X for t_i, X in buffer],axis=0)

            filename = os.path.join(output_dir,f"runs_{chunk_idx:05d}.npz")

            np.savez_compressed(filename,time=t,trajectories=X_all)

            print(f"Saved final chunk {chunk_idx}: "
                f"{X_all.shape} -> {filename}")

            buffer.clear()

    # ================================================
    # Runtime
    # ================================================

    end_time = time.time()
    runtime = end_time - start_time

    print(f"Runtime: {runtime:.6f} seconds")