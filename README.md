# Hybrid Reinforcement Learning Based Memory Management

## Overview
This project implements a Hybrid Adaptive Memory Management system using a Deep Q-Network (DQN) for page replacement and compares it with classical algorithms:

- FIFO (First-In-First-Out)
- LRU (Least Recently Used)
- DQN-based policy

The system evaluates performance under two workloads:
- Random workload
- Locality-based workload

---

## Motivation
Traditional page replacement algorithms rely on heuristics such as recency or arrival order. This project explores whether a learning-based approach can adaptively learn an effective replacement strategy.

---

## Project Structure

algorithms.py      -> FIFO & LRU implementations  
dqn_agent.py       -> DQN agent implementation  
workload.py        -> Workload generation (Random & Locality)  
main.py            -> Simulation and comparison logic  

---

## How It Works

1. A reference string is generated (Random or Locality).
2. Each algorithm processes the same reference sequence.
3. Page faults are recorded.
4. Results are averaged over multiple runs.
5. Graphs are generated for comparison.

---

## Results Summary

Random Workload:
- All algorithms perform similarly.
- No strong pattern to exploit.

Locality Workload:
- LRU performs best.
- DQN does not outperform heuristic policies.
- Learning-based methods require richer state encoding to compete.

---

## How to Run

Install dependencies:

pip install -r requirements.txt

Run simulation:

python main.py

---

## Key Insight

Heuristic algorithms like LRU remain highly competitive under locality patterns. Reinforcement Learning approaches require better state representation and reward design to consistently outperform classical policies.