from workload import generate_random_workload, generate_locality_workload
from algorithms import fifo, lru
from dqn_agent import DQNPager
import matplotlib.pyplot as plt

# ----------------------------
# Experiment Configuration
# ----------------------------

capacity = 3
runs = 5
episodes = 100
length = 300
page_range = 10

results = {}

# ----------------------------
# Workloads
# ----------------------------

workloads = {
    "Random": generate_random_workload,
    "Locality": generate_locality_workload
}

# ----------------------------
# Run Experiments
# ----------------------------

for workload_name, workload_function in workloads.items():

    fifo_total = 0
    lru_total = 0
    dqn_total = 0

    for _ in range(runs):

        workload = workload_function(length, page_range)

        # Classical Algorithms
        fifo_faults = fifo(workload, capacity)
        lru_faults = lru(workload, capacity)

        # DQN Agent
        agent = DQNPager(capacity, page_range)
        agent.train(workload, episodes=episodes)
        dqn_faults = agent.evaluate(workload)

        fifo_total += fifo_faults
        lru_total += lru_faults
        dqn_total += dqn_faults

    avg_fifo = fifo_total / runs
    avg_lru = lru_total / runs
    avg_dqn = dqn_total / runs

    results[workload_name] = [avg_fifo, avg_lru, avg_dqn]

    print("\n==============================")
    print("Workload:", workload_name)
    print("Average FIFO:", round(avg_fifo, 2))
    print("Average LRU:", round(avg_lru, 2))
    print("Average DQN:", round(avg_dqn, 2))
    print("==============================")

# ----------------------------
# Visualization
# ----------------------------

for workload_name, averages in results.items():

    algorithms = ["FIFO", "LRU", "DQN"]

    plt.figure()
    plt.bar(algorithms, averages)
    plt.ylabel("Average Page Faults")
    plt.title(f"{workload_name} Workload Comparison")
    plt.show()