import numpy as np
import random
import matplotlib.pyplot as plt
from collections import deque
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import time

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Define the traffic environment
class TrafficEnvironment:
    def __init__(self):
        # Traffic light phases
        self.phases = {
            0: "NS_GREEN",  # North-South green
            1: "EW_GREEN"   # East-West green
        }
        
        # Phase durations (in seconds)
        self.phase_durations = {
            "NS_GREEN": 30,
            "EW_GREEN": 30
        }
        
        # Current state
        self.current_phase = 0
        self.time_in_phase = 0
        
        # Traffic parameters
        self.max_queue_length = 30
        self.arrival_rates = {
            "N": 0.3,  # Average cars arriving per second
            "S": 0.2,
            "E": 0.4,
            "W": 0.25
        }
        
        # Current queue lengths
        self.queues = {
            "N": 0,
            "S": 0,
            "E": 0,
            "W": 0
        }
        
        # Statistics
        self.total_wait_time = 0
        self.total_cars_passed = 0
        self.history = {
            "queues": [],
            "phases": [],
            "wait_times": []
        }
        
    def reset(self):
        """Reset the environment to initial state"""
        self.current_phase = 0
        self.time_in_phase = 0
        self.queues = {
            "N": 0,
            "S": 0,
            "E": 0,
            "W": 0
        }
        self.total_wait_time = 0
        self.total_cars_passed = 0
        self.history = {
            "queues": [],
            "phases": [],
            "wait_times": []
        }
        return self.get_state()
    
    def get_state(self):
        """Return current state as a numpy array"""
        return np.array([
            self.queues["N"],
            self.queues["S"],
            self.queues["E"],
            self.queues["W"],
            self.current_phase,
            self.time_in_phase
        ])
    
    def step(self, action):
        """
        Execute one time step in the environment
        
        Args:
            action: 0 = keep current phase, 1 = switch to other phase
            
        Returns:
            next_state, reward, done, info
        """
        # Process action
        if action == 1:  # Switch phase
            self.current_phase = 1 - self.current_phase
            self.time_in_phase = 0
        
        # Increment time in current phase
        self.time_in_phase += 1
        
        # Process traffic flow based on current phase
        if self.current_phase == 0:  # NS_GREEN
            # Cars pass from N and S
            cars_passing_N = min(self.queues["N"], 2)  # 2 cars can pass per second
            cars_passing_S = min(self.queues["S"], 2)
            
            # Update wait time
            self.total_wait_time += self.queues["N"] + self.queues["S"]
            self.total_cars_passed += cars_passing_N + cars_passing_S
            
            # Update queues
            self.queues["N"] -= cars_passing_N
            self.queues["S"] -= cars_passing_S
        else:  # EW_GREEN
            # Cars pass from E and W
            cars_passing_E = min(self.queues["E"], 2)
            cars_passing_W = min(self.queues["W"], 2)
            
            # Update wait time
            self.total_wait_time += self.queues["E"] + self.queues["W"]
            self.total_cars_passed += cars_passing_E + cars_passing_W
            
            # Update queues
            self.queues["E"] -= cars_passing_E
            self.queues["W"] -= cars_passing_W
        
        # New cars arrive
        for direction in ["N", "S", "E", "W"]:
            # Poisson arrival process
            if np.random.random() < self.arrival_rates[direction]:
                self.queues[direction] = min(self.queues[direction] + 1, self.max_queue_length)
        
        # Calculate reward
        total_queue = sum(self.queues.values())
        reward = -total_queue  # Negative reward for total queue length
        
        # Record history
        self.history["queues"].append(self.queues.copy())
        self.history["phases"].append(self.current_phase)
        self.history["wait_times"].append(self.total_wait_time / max(1, self.total_cars_passed))
        
        # Check if episode is done (after 1000 steps)
        done = len(self.history["phases"]) >= 1000
        
        return self.get_state(), reward, done, {"total_queue": total_queue}

# Define the DQN Agent
class DQNAgent:
    def __init__(self, state_size, action_size):
        self.state_size = state_size
        self.action_size = action_size
        self.memory = deque(maxlen=2000)
        self.gamma = 0.95    # discount rate
        self.epsilon = 1.0   # exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.learning_rate = 0.001
        self.model = self._build_model()
        self.target_model = self._build_model()
        self.update_target_model()
    
    def _build_model(self):
        # Neural Net for Deep-Q learning Model
        model = Sequential()
        model.add(Dense(24, input_dim=self.state_size, activation='relu'))
        model.add(Dense(24, activation='relu'))
        model.add(Dense(self.action_size, activation='linear'))
        model.compile(loss='mse', optimizer=Adam(lr=self.learning_rate))
        return model
    
    def update_target_model(self):
        # copy weights from model to target_model
        self.target_model.set_weights(self.model.get_weights())
    
    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
    
    def act(self, state):
        if np.random.rand() <= self.epsilon:
            return random.randrange(self.action_size)
        act_values = self.model.predict(state)
        return np.argmax(act_values[0])  # returns action
    
    def replay(self, batch_size):
        minibatch = random.sample(self.memory, batch_size)
        for state, action, reward, next_state, done in minibatch:
            target = self.model.predict(state)
            if done:
                target[0][action] = reward
            else:
                t = self.target_model.predict(next_state)[0]
                target[0][action] = reward + self.gamma * np.amax(t)
            self.model.fit(state, target, epochs=1, verbose=0)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def load(self, name):
        self.model.load_weights(name)
    
    def save(self, name):
        self.model.save_weights(name)

# Fixed-time controller for comparison
class FixedTimeController:
    def __init__(self, switch_time=30):
        self.switch_time = switch_time
        self.time_in_phase = 0
        self.current_phase = 0
    
    def get_action(self, state):
        self.time_in_phase += 1
        if self.time_in_phase >= self.switch_time:
            self.time_in_phase = 0
            self.current_phase = 1 - self.current_phase
            return 1  # Switch phase
        return 0  # Keep current phase

# Training function
def train_agent(episodes=100):
    env = TrafficEnvironment()
    state_size = len(env.get_state())
    action_size = 2  # 0: keep phase, 1: switch phase
    agent = DQNAgent(state_size, action_size)
    batch_size = 32
    
    # For metrics
    rewards = []
    wait_times = []
    
    for e in range(episodes):
        state = env.reset()
        state = np.reshape(state, [1, state_size])
        total_reward = 0
        
        for time in range(1000):
            # Agent takes action
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            total_reward += reward
            next_state = np.reshape(next_state, [1, state_size])
            
            # Store experience
            agent.remember(state, action, reward, next_state, done)
            state = next_state
            
            if done:
                # Update target model every episode
                agent.update_target_model()
                break
        
        # Train the agent
        if len(agent.memory) > batch_size:
            agent.replay(batch_size)
        
        # Record metrics
        rewards.append(total_reward)
        avg_wait_time = env.total_wait_time / max(1, env.total_cars_passed)
        wait_times.append(avg_wait_time)
        
        print(f"Episode: {e+1}/{episodes}, Total Reward: {total_reward}, Avg Wait Time: {avg_wait_time:.2f}s, Epsilon: {agent.epsilon:.2f}")
    
    return agent, rewards, wait_times

# Compare with fixed-time controller
def compare_with_fixed(agent, episodes=10):
    env = TrafficEnvironment()
    fixed_controller = FixedTimeController()
    
    agent_rewards = []
    fixed_rewards = []
    agent_wait_times = []
    fixed_wait_times = []
    
    for e in range(episodes):
        # Test agent
        state = env.reset()
        state = np.reshape(state, [1, len(state)])
        total_reward = 0
        
        for time in range(1000):
            action = agent.act(state)
            next_state, reward, done, _ = env.step(action)
            total_reward += reward
            state = np.reshape(next_state, [1, len(state)])
            
            if done:
                break
        
        agent_rewards.append(total_reward)
        agent_wait_times.append(env.total_wait_time / max(1, env.total_cars_passed))
        
        # Test fixed controller
        state = env.reset()
        total_reward = 0
        
        for time in range(1000):
            action = fixed_controller.get_action(state)
            next_state, reward, done, _ = env.step(action)
            total_reward += reward
            state = next_state
            
            if done:
                break
        
        fixed_rewards.append(total_reward)
        fixed_wait_times.append(env.total_wait_time / max(1, env.total_cars_passed))
        
        print(f"Episode {e+1}: Agent Wait Time: {agent_wait_times[-1]:.2f}s, Fixed Wait Time: {fixed_wait_times[-1]:.2f}s")
    
    return agent_rewards, fixed_rewards, agent_wait_times, fixed_wait_times

# Visualize results
def visualize_results(agent_wait_times, fixed_wait_times):
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(agent_wait_times, 'b-', label='DQN Agent')
    plt.plot(fixed_wait_times, 'r-', label='Fixed-Time Controller')
    plt.title('Average Wait Time Comparison')
    plt.xlabel('Episode')
    plt.ylabel('Wait Time (seconds)')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.bar(['DQN Agent', 'Fixed-Time'], 
            [np.mean(agent_wait_times), np.mean(fixed_wait_times)],
            color=['blue', 'red'])
    plt.title('Average Wait Time')
    plt.ylabel('Wait Time (seconds)')
    
    plt.tight_layout()
    plt.savefig('traffic_control_comparison.png')
    plt.show()

# Run simulation with visualization
def run_simulation_with_visualization(agent, steps=500):
    env = TrafficEnvironment()
    state = env.reset()
    state = np.reshape(state, [1, len(state)])
    
    # For visualization
    queue_history = []
    phase_history = []
    
    for time in range(steps):
        action = agent.act(state)
        next_state, reward, done, info = env.step(action)
        state = np.reshape(next_state, [1, len(state)])
        
        queue_history.append(info["total_queue"])
        phase_history.append(env.current_phase)
        
        if done:
            break
    
    # Visualize
    plt.figure(figsize=(12, 6))
    
    plt.subplot(2, 1, 1)
    plt.plot(queue_history)
    plt.title('Total Queue Length Over Time')
    plt.ylabel('Number of Cars')
    
    plt.subplot(2, 1, 2)
    plt.plot(phase_history)
    plt.title('Traffic Light Phase (0=NS_GREEN, 1=EW_GREEN)')
    plt.xlabel('Time Step')
    plt.ylabel('Phase')
    plt.yticks([0, 1])
    
    plt.tight_layout()
    plt.savefig('traffic_simulation.png')
    plt.show()

# Main execution
if __name__ == "__main__":
    # Train the agent
    print("Training DQN Agent...")
    agent, rewards, wait_times = train_agent(episodes=50)
    
    # Compare with fixed-time controller
    print("\nComparing with Fixed-Time Controller...")
    agent_rewards, fixed_rewards, agent_wait_times, fixed_wait_times = compare_with_fixed(agent, episodes=10)
    
    # Visualize results
    print("\nVisualizing Results...")
    visualize_results(agent_wait_times, fixed_wait_times)
    
    # Run simulation with visualization
    print("\nRunning Simulation with Visualization...")
    run_simulation_with_visualization(agent, steps=500)
    
    # Save the trained model
    agent.save("traffic_control_dqn.h5")
    print("\nModel saved as traffic_control_dqn.h5")
