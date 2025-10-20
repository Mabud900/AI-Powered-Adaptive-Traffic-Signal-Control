Requirements
Tested with:

Python 3.8+

NumPy, matplotlib, tensorflow (2.x), collections (stdlib)

Suggested requirements.txt:

shell
Copy code
numpy
matplotlib
tensorflow>=2.6
Install:

bash
Copy code
python3 -m venv venv
source venv/bin/activate           # macOS / Linux
# .\venv\Scripts\activate          # Windows PowerShell

pip install -r requirements.txt
Usage
1. Train the agent
This trains the DQN agent and saves the model:

bash
Copy code
python traffic_dqn.py
By default the script runs:

train_agent(episodes=50) — training episodes (adjustable inside script)

comparison with fixed controller (compare_with_fixed)

visualization functions that save PNGs.

To change training episodes or behavior, edit the call at the bottom of the script:

python
Copy code
agent, rewards, wait_times = train_agent(episodes=50)
2. Run only training (non-interactive)
If you want just training without visuals, modify the __main__ block or comment out the visualization calls. The important functions are:

train_agent(episodes=N)

compare_with_fixed(agent, episodes=M)

run_simulation_with_visualization(agent, steps=S)

3. Inspect results
After running, you'll get:

traffic_control_comparison.png — average wait time comparison.

traffic_simulation.png — queue length & phase timeline.

traffic_control_dqn.h5 — saved DQN weights.

Design Notes (why it’s simple and honest)
State: [N, S, E, W, current_phase, time_in_phase] — minimal, interpretable.

Actions: {0: keep phase, 1: switch phase}. Keeps decision space tiny and explainable.

Reward: negative total queue length (reward = -sum(queues)): simple objective — reduce queues.

Arrival model: per-direction Bernoulli/Poisson approximation (tunable arrival_rates).

Comparison baseline: fixed-time controller (switch after fixed seconds) — common industry baseline.

This is intentionally compact so you can iterate fast and show a working pipeline for a hackathon demo.

Hyperparameters (defaults used)
DQN: two dense layers with 24 units each, activation relu.

Learning rate: 0.001 (Adam).

Discount gamma = 0.95.

Replay memory: deque(maxlen=2000).

Batch size: 32.

Epsilon-greedy: start 1.0, min 0.01, decay 0.995.

Episode length / env termination: 1000 steps.

Tweak these values for stability or faster convergence.

How to improve (practical roadmap)
State augmentation: include arrival rate estimates, headway statistics, or short history windows.

Action space: allow variable green durations or phase extension decisions.

Reward shaping: combine queue length with per-vehicle delay, throughput, or fairness metrics.

More realistic arrivals: use real Indian traffic datasets (camera counts, GPS probes, Google traffic API) to replace simple Poisson arrivals.

Multi-intersection RL: scale to grid using multi-agent or centralized training.

Use stable RL algorithms: A2C, PPO, or Rainbow DQN for better sample efficiency.

Data & Citation
This prototype uses synthetic Poisson arrivals by default. To ground experiments in real India road behavior, consider these resources (use them in your presentation or experiments):

Delhi Traffic Density Dataset (multi-camera congestion data)

Field studies on queue length for Indian intersections (Hyderabad study)

Reproducibility & Seeds
The script sets:

python
Copy code
np.random.seed(42)
tf.random.set_seed(42)
This helps reproducibility but deep learning still contains nondeterministic elements depending on TF build and GPU.

Expected Output (after running)
Terminal logs for episodes: Episode: X, Total Reward: Y, Avg Wait Time: Z, Epsilon: ...

Two plots comparing DQN vs fixed time and queue/phase timelines.

Saved model file traffic_control_dqn.h5.

License
Use and adapt freely for research and hackathon submissions. Attribution appreciated.
