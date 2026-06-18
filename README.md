# FIT5226 Multi-agent Learning of a Coordination Problem

**Student ID:** 30542766 | **Student Name:** Zhenyu Zhou

## Project Overview

This project implements a **Tabular Q-Learning** approach to solve a multi-agent coordination problem in a 5×5 Grid World environment. Four agents collaborate to transport packages from a randomly generated location **A** to a fixed delivery location **B**, while avoiding collisions and staying within a limited step budget per delivery.

## Environment

| Parameter | Value |
|-----------|-------|
| Grid Size | 5 × 5 |
| Number of Agents | 4 |
| Max Agent Steps Budget | 1,500,000 |
| Episode Limit | 50,000 |
| Max Steps per Episode | 180 rounds |
| Delivery Step Limit | 25 steps (B → A → B) |
| Delivery Location | Fixed Location B |

## Algorithm: Tabular Q-Learning

Each agent maintains its own **Q-table** and learns independently using the standard Q-learning update rule:

\[
Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \cdot \max_{a'} Q(s', a') - Q(s, a) \right]
\]

### Key Components

- **Action Selection:** ε-greedy policy
- **State Representation:** Agent position, package status, and delivery phase
- **Reward Structure:** Positive rewards for successful deliveries; penalties for collisions and exceeding step limits

### Hyperparameter Scheduling

Both ε (exploration rate) and α (learning rate) decay linearly over the training budget:

| Parameter | Initial Value | Final Value |
|-----------|--------------|-------------|
| α (Learning Rate) | 0.44 | 0.02 |
| ε (Exploration Rate) | 1.0 | 0.01 |
| γ (Discount Factor) | 0.95 | — |

The decay occurs over the first 1,170,000 agent steps, after which the parameters remain constant.

## Results

### Training Performance

| Metric | Value |
|--------|-------|
| Episodes Run | 8,837 |
| Total Agent Steps | 1,500,000 (100% budget used) |
| Final Training Success Rate | 57.30% |
| Successful Scenarios | 5,064 / 8,837 |
| Total Collisions | 35,674 |

### Evaluation Performance (Fixed Policy)

| Metric | Value |
|--------|-------|
| Evaluation Episodes | 384 (24 × 16 scenarios) |
| Evaluation Success Rate | **81.77%** |
| Successful Scenarios | 314 / 384 |
| Total Collisions | 104 |

The model shows strong generalization: achieving **81.77% success rate** during evaluation (with ε = 0, pure exploitation) compared to 57.30% during training, demonstrating effective learning of coordination strategies.

## Project Structure

```
.
├── FIT5226_30542766_ZhenyuZhou.ipynb      # Main notebook (Jupyter Notebook)
├── FIT5226_30542766_ZhenyuZhou.pdf        # Project report
├── FIT5226_30542766_ZhenyuZhou/           # Supplementary notebook
│   └── FIT5226_30542766_ZhenyuZhou.ipynb
└── README.md
```

## Key Features

- **Reproducibility:** Fixed random seed (SEED = 71) ensures consistent results across runs
- **Independent Learning:** Each agent learns its own Q-table without centralized coordination
- **Dynamic Hyperparameters:** Linear decay of learning rate and exploration rate for stable convergence
- **Budget-Constrained Training:** Training stops automatically when the 1,500,000 step budget is exhausted
- **Collision Handling:** Agents are penalized for occupying the same grid cell simultaneously

## Requirements

- Python 3.8+
- NumPy
- Matplotlib
- pickle (standard library)

```bash
pip install numpy matplotlib
```
