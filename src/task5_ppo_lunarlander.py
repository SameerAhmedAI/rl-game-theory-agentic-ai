"""
Task 5 - Practical Reinforcement Learning Implementation
Algorithm : Proximal Policy Optimization (PPO)
Environment : LunarLander-v3 (Gymnasium)
Author : Sameer Ahmed - AI Engineering Research Internship, Alphatron Technologies

--------------------------------------------------------------------------------
STATE SPACE (Observation space) - Box(8,), continuous:
    [0] x coordinate of the lander
    [1] y coordinate of the lander
    [2] x velocity
    [3] y velocity
    [4] angle
    [5] angular velocity
    [6] left leg ground contact (bool: 0/1)
    [7] right leg ground contact (bool: 0/1)

ACTION SPACE - Discrete(4):
    0 = do nothing
    1 = fire left orientation engine
    2 = fire main engine
    3 = fire right orientation engine

REWARD MECHANISM (defined by the environment, not us):
    + reward for moving toward the landing pad and slowing down
    + additional reward for each leg making ground contact
    + large reward (+100) for a safe landing
    - penalty (-100) for crashing
    - small penalty per frame for firing the main engine (fuel cost)
    An episode is considered "solved" at an average reward of ~200 over 100 episodes.

WHY PPO:
    PPO is an Actor-Critic method that clips the policy update so a single batch of
    experience cannot push the policy too far in one step. This makes training stable
    on tasks like LunarLander where the state space is continuous and the reward
    signal is dense but the environment dynamics (physics) are non-trivial.

TRAINING SETUP:
    16 environments run in parallel, so each policy update uses 16 x 1024 steps of
    experience. This gives a much less noisy gradient than a single environment and
    is the main reason this version trains more reliably. A fixed seed makes runs
    comparable.

HOW TO RUN (from the repo root):
    pip install -r requirements.txt
    python src/task5_ppo_lunarlander.py
--------------------------------------------------------------------------------
"""

import json
import time
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

ENV_ID = "LunarLander-v3"
N_ENVS = 16                  # parallel environments collecting experience
TOTAL_TIMESTEPS = 1_000_000  # LunarLander needs roughly 1M steps to train reliably
SEED = 42

# Paths are relative to the repo root, so the script works on any machine/OS.
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
MODEL_PATH = RESULTS_DIR / "ppo_lunarlander_model"
RESULTS_PATH = RESULTS_DIR / "task5_training_results.json"


def train():
    print(f"Creating {N_ENVS} parallel environments: {ENV_ID}")
    # make_vec_env wraps each environment in a Monitor, which tracks episode reward/length.
    env = make_vec_env(ENV_ID, n_envs=N_ENVS, seed=SEED)

    # PPO with a small MLP policy - sufficient for an 8-dim state, 4-action problem
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=1024,        # steps per environment before each update (16 x 1024 per update)
        batch_size=64,       # minibatch size for the gradient updates
        n_epochs=4,          # passes over each collected batch
        gamma=0.999,         # discount factor - LunarLander rewards a landing far in the future
        gae_lambda=0.98,     # GAE smoothing for advantage estimation
        clip_range=0.2,      # PPO's signature clipping parameter
        ent_coef=0.01,       # small entropy bonus to encourage exploration
        seed=SEED,
        verbose=1,
    )

    print(f"Starting training for {TOTAL_TIMESTEPS} timesteps...")
    start = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False)
    elapsed = time.time() - start
    print(f"Training finished in {elapsed:.1f}s")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    print(f"Model saved to {MODEL_PATH}")

    return model, env, elapsed


def evaluate(model, n_eval_episodes=20):
    """Run the trained agent with no learning updates - pure exploitation of the learned policy."""
    eval_env = Monitor(gym.make(ENV_ID))
    mean_reward, std_reward = evaluate_policy(
        model, eval_env, n_eval_episodes=n_eval_episodes, deterministic=True
    )
    eval_env.close()
    return mean_reward, std_reward


def test_and_log_episodes(model, n_episodes=5):
    """Run a handful of episodes and log the outcome of each for the report."""
    test_env = gym.make(ENV_ID)
    episode_logs = []

    for ep in range(n_episodes):
        obs, info = test_env.reset()
        done = False
        truncated = False
        total_reward = 0.0
        steps = 0

        while not (done or truncated):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = test_env.step(action)
            total_reward += reward
            steps += 1

        if total_reward >= 200:
            outcome = "successful landing"
        elif total_reward <= -100:
            outcome = "crash"
        else:
            outcome = "landed but suboptimal / timed out"

        episode_logs.append({
            "episode": ep + 1,
            "total_reward": round(float(total_reward), 2),
            "steps": steps,
            "outcome": outcome,
        })
        print(f"Episode {ep+1}: reward={total_reward:.2f}, steps={steps}, outcome={outcome}")

    test_env.close()
    return episode_logs


if __name__ == "__main__":
    model, env, train_time = train()
    env.close()

    mean_reward, std_reward = evaluate(model, n_eval_episodes=20)
    print(f"\nEvaluation over 20 episodes: mean={mean_reward:.2f} +/- {std_reward:.2f}")

    test_logs = test_and_log_episodes(model, n_episodes=5)

    results = {
        "environment": ENV_ID,
        "algorithm": "PPO",
        "parallel_environments": N_ENVS,
        "seed": SEED,
        "total_training_timesteps": TOTAL_TIMESTEPS,
        "training_time_seconds": round(train_time, 1),
        "evaluation_mean_reward_20ep": round(float(mean_reward), 2),
        "evaluation_std_reward_20ep": round(float(std_reward), 2),
        "solved_threshold": 200,
        "test_episodes": test_logs,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {RESULTS_PATH}")
    print(json.dumps(results, indent=2))