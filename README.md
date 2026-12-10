# 🚀 Reinforcement Learning, Gymnasium, Game Theory, and Agentic AI

A **PPO agent** trained on Gymnasium's **LunarLander-v3**, with a full technical report and a **Game Theory / RL analysis** of a multi-agent insurance claims system. Built as Task 5 of the AI Engineering Research Internship at Alphatron Technologies™ (in collaboration with MMSE Lab, NED University).

---

## 🏗️ System Architecture & Workflow

The project has two parts: a **training pipeline** (PPO on LunarLander-v3) and a **case study analysis** (a multi-agent claims system analyzed with RL and Game Theory concepts).

### 🔄 Training Pipeline

`src/task5_ppo_lunarlander.py` runs the whole pipeline in one pass: input (environment and hyperparameters) → processing (training) → output (evaluation, test logs, saved model, results JSON).

```mermaid
graph TD
    Env[LunarLander-v3<br/>16 parallel environments, seed 42] -->|States and rewards| PPO[PPO Agent<br/>Stable-Baselines3, MLP policy]
    PPO -->|1,000,000 timesteps| Train[Training<br/>about 18.5 minutes]
    Train --> Eval[Evaluation<br/>20 episodes, deterministic policy]
    Train --> Test[Testing<br/>5 episodes logged step by step]
    Train --> Model[(results/ppo_lunarlander_model.zip)]
    Eval --> JSON[(results/task5_training_results.json)]
    Test --> JSON
```

- **Environment:** LunarLander-v3. 8-number continuous state (position, velocity, angle, angular velocity, two leg contacts), 4 discrete actions (nothing, left engine, main engine, right engine). The reward is defined by the environment and is not modified.
- **Algorithm:** Proximal Policy Optimization (Stable-Baselines3, MLP policy).
- **Training:** 16 parallel environments, 1,000,000 timesteps, seed 42.
- **Evaluation:** 20 episodes with a deterministic policy, no learning updates.
- **Testing:** 5 episodes logged step by step with reward, step count, and outcome.
- **Hyperparameters:** Listed with their meaning in Section 4 of the report. The full source is in Appendix A and in `src/task5_ppo_lunarlander.py`.

### 📊 Results

PPO trained for 1,000,000 timesteps on 16 parallel environments (seed 42), in about 18.5 minutes (1,111.8 s) on a standard CPU.

| Metric | Value |
| :--- | :--- |
| Evaluation, 20 episodes, deterministic policy | mean reward 233.40, std 22.73 |
| Test episodes (5) | 5 of 5 successful landings, rewards 239.65 to 258.48 |
| "Solved" reference level | 200 |

Notes on how to read this:

- The formal "solved" criterion is a 200 average over 100 episodes. This run evaluated 20 episodes with one training seed, so the result is stated for that evaluation only.
- Training is seeded, but the evaluation and test environments are not. Re-running the script gives slightly different evaluation and test numbers, so expect values near the ones above, not identical ones.
- Training reward is lower than evaluation reward because training samples actions randomly to explore, and evaluation always takes the best action.
- An earlier run (one environment, 150,000 timesteps, different hyperparameters) scored a mean of -101.20 and mostly crashed. The report discusses why.
- The raw numbers from the final run are in `results/task5_training_results.json`.

### 🧩 Case Study Analysis

The report analyzes a multi-agent system for insurance claims and pre-authorization processing (seven AI agents plus a human approver) using RL and Game Theory concepts: actors, environment, states, actions, tools, rewards, costs, payoffs, a tabular analysis, and four diagrams (architecture, agent workflow, flow, state).

![Architecture Diagram](docs/diagrams/1_architecture_diagram.png)

**Key findings:**

- The agents form a cooperative, non-zero-sum game with a shared utility, so Nash equilibrium is not the right tool between them.
- The one real strategic choice is the human-escalation threshold, modeled as a decision under uncertainty. With the illustrative payoffs used in the report, escalation becomes better than auto-handling when the estimated problem probability exceeds about 14%.

**Limitations to keep in mind:**

- The payoff values in the report are illustrative assumptions, not measured data. The 14% threshold depends entirely on them.
- RL is not trained on the case study. The PPO agent trains on LunarLander. Applying RL to the claims system is listed as future work.

### 📘 Report Contents

Introduction and objectives; RL fundamentals; RL algorithm comparison (Q-Learning, SARSA, DQN, Policy Gradient, Actor-Critic, PPO); selected algorithm; Gymnasium exploration; selected environment; implementation and source code; training and testing results; Game Theory concepts and applications; RL in AI Agents and Agentic AI; Game Theory in multi-agent systems; case study analysis; challenges and limitations; future improvements; references.

---

## 🛠️ Technology Stack

### Language & Runtime
- **Language:** Python 3.10 or newer

### Machine Learning
- **RL Library:** Stable-Baselines3 (PPO, MLP policy)
- **Environment:** Gymnasium (`LunarLander-v3`, via `gymnasium[box2d]`)

### Documentation
- **Report:** Technical report in PDF, plus supporting PDFs for the algorithm comparison, environment selection, Game Theory / Agentic AI, and case study analysis
- **Diagrams:** Architecture, agent workflow, flow, and state diagrams (PNG)

---

## 📂 Project Directory Structure

```
rl-game-theory-agentic-ai/
├── src/
│   └── task5_ppo_lunarlander.py        # training, evaluation, and testing script
├── results/
│   ├── ppo_lunarlander_model.zip       # trained PPO model
│   └── task5_training_results.json     # results of the final run
├── docs/
│   ├── Task5_Technical_Report.pdf      # full report
│   ├── Task5A_RL_Algorithm_Comparison.pdf
│   ├── Task5B_Gymnasium_Environment_Selection.pdf
│   ├── Task5_CDE_GameTheory_AgenticAI.pdf
│   ├── Task5_CaseStudy_Analysis.pdf
│   └── diagrams/
│       ├── 1_architecture_diagram.png
│       ├── 2_agent_workflow_diagram.png
│       ├── 3_flow_diagram.png
│       └── 4_state_diagram.png
├── requirements.txt
└── README.md
```

---

## 🚀 Installation & Local Setup

### Prerequisites
- **Python** 3.10 or newer
- **pip** and **venv**
- **Box2D build support** (a C++ toolchain on Windows), or use Google Colab instead

### Step 1: Clone the Repository
```bash
git clone https://github.com/SameerAhmedAI/rl-game-theory-agentic-ai.git
cd rl-game-theory-agentic-ai
```

### Step 2: Create a Virtual Environment
```bash
python -m venv venv
```

Activate it:

```bash
# Windows PowerShell
venv\Scripts\activate
```

```bash
# Linux / macOS
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Train, Evaluate, and Test
```bash
python src/task5_ppo_lunarlander.py
```

The script trains the agent, evaluates it over 20 episodes, tests 5 episodes, saves the model to `results/ppo_lunarlander_model.zip`, and writes the numbers to `results/task5_training_results.json`. Training takes roughly 18 minutes on a standard CPU. Running it overwrites the model and results files already in the repo.

*Note: If installing `gymnasium[box2d]` fails on Windows (Box2D needs a C++ build toolchain), run the same commands in Google Colab.*

---

## 👤 Author

**Sameer Ahmed** — BSAI student at SZABIST Karachi (2023–2027).

- **GitHub:** [SameerAhmedAI](https://github.com/SameerAhmedAI)
- **LinkedIn:** [sameer-ahmed-ai](https://linkedin.com/in/sameer-ahmed-ai)
- **Portfolio:** [sameerahmed.me](https://sameerahmed.me)
- **Email:** [sameerahmedrahi@gmail.com](mailto:sameerahmedrahi@gmail.com)

---
