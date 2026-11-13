# Reinforcement Learning, Gymnasium, Game Theory, and Agentic AI

Task 5 of the AI Engineering Research Internship at Alphatron Technologies (in collaboration with MMSE Lab, NED University).

This repository contains a PPO agent trained on Gymnasium's LunarLander-v3, the full technical report, and a Game Theory / RL analysis of a multi-agent insurance claims system.

## Results

PPO trained for 1,000,000 timesteps on 16 parallel environments (seed 42), about 18.5 minutes.

| Metric | Value |
|---|---|
| Evaluation, 20 episodes, deterministic policy | mean reward **233.40**, std 22.73 |
| Test episodes (5) | 5 of 5 successful landings, rewards 239.65 to 258.48 |
| "Solved" reference level | 200 |

Notes on how to read this:

- The formal "solved" criterion is a 200 average over 100 episodes. This run evaluated 20 episodes, one seed, so the result is stated for that evaluation only.
- Training reward is lower than evaluation reward because training samples actions randomly to explore, and evaluation always takes the best action.
- An earlier run (one environment, 150,000 timesteps, different hyperparameters) scored a mean of -101.20 and mostly crashed. The report discusses why.

The raw numbers are in `results/task5_training_results.json`.

## Repository structure

```
.
├── src/
│   └── task5_ppo_lunarlander.py        # training, evaluation, and testing script
├── results/
│   └── task5_training_results.json     # results of the final run
├── docs/
│   ├── Task5_Technical_Report.pdf      # full report (also provided as .docx)
│   ├── Task5_Technical_Report.docx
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

## Setup and run

Requires Python 3.10 or newer.

```
python -m venv venv
venv\Scripts\activate          # Windows PowerShell; on Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python src/task5_ppo_lunarlander.py
```

The script trains the agent, evaluates it over 20 episodes, tests 5 episodes, saves the model to `results/ppo_lunarlander_model.zip`, and writes the numbers to `results/task5_training_results.json`. Training takes roughly 18 minutes on a standard CPU.

If installing `gymnasium[box2d]` fails on Windows (Box2D needs a C++ build toolchain), run the same commands in Google Colab.

## What the implementation does

- **Environment:** LunarLander-v3. 8-number continuous state (position, velocity, angle, angular velocity, two leg contacts), 4 discrete actions (nothing, left engine, main engine, right engine). The reward is defined by the environment and is not modified.
- **Algorithm:** Proximal Policy Optimization (Stable-Baselines3, MLP policy).
- **Evaluation:** 20 episodes with a deterministic policy, no learning updates.
- **Testing:** 5 episodes logged step by step with reward, step count, and outcome.

Hyperparameters and their meaning are listed in Section 4 of the report, and the full source is in Appendix A.

## Case study analysis

The report analyzes a multi-agent system for insurance claims and pre-authorization processing (seven AI agents plus a human approver) using RL and Game Theory concepts: actors, environment, states, actions, tools, rewards, costs, payoffs, a tabular analysis, and four diagrams (architecture, agent workflow, flow, state).

Key findings:

- The agents form a **cooperative, non-zero-sum game** with a shared utility, so Nash equilibrium is not the right tool between them.
- The one real strategic choice is the **human-escalation threshold**, modeled as a decision under uncertainty. With the illustrative payoffs used in the report, escalation becomes better than auto-handling when the estimated problem probability exceeds about 14%.

Limitations to keep in mind:

- The payoff values in the report are **illustrative assumptions**, not measured data.
- RL is **not trained on the case study**. The PPO agent trains on LunarLander. Applying RL to the claims system is listed as future work.

## Report contents

Introduction and objectives; RL fundamentals; RL algorithm comparison (Q-Learning, SARSA, DQN, Policy Gradient, Actor-Critic, PPO); selected algorithm; Gymnasium exploration; selected environment; implementation and source code; training and testing results; Game Theory concepts and applications; RL in AI Agents and Agentic AI; Game Theory in multi-agent systems; case study analysis; challenges and limitations; future improvements; references.

## Author

Sameer Ahmed, AI Engineering Research Intern, Alphatron Technologies.