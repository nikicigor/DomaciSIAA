import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# Filip Trisic IN9/2022
# Igor Nikic IN14/2022

class MountainCarSARSA:
    def __init__(self, n_bins=20, alpha=0.1, gamma=0.99, epsilon=0.1):
        """
        SARSA algoritam za Mountain Car problem
        
        Args:
            n_bins: Broj binova za diskretizaciju prostora stanja
            alpha: Learning rate
            gamma: Discount factor
            epsilon: Exploration rate (epsilon-greedy)
        """
        self.env = gym.make('MountainCar-v0')
        self.n_bins = n_bins
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        
        # Diskretizacija kontinualnog prostora stanja
        # Pozicija: [-1.2, 0.6], Brzina: [-0.07, 0.07]
        self.pos_bins = np.linspace(-1.2, 0.6, n_bins)
        self.vel_bins = np.linspace(-0.07, 0.07, n_bins)
        
        # Inicijalizacija Q-tabele: (pozicija, brzina, akcija)
        self.Q = np.zeros((n_bins, n_bins, self.env.action_space.n))
        
        # Metrike
        self.episode_rewards = []
        self.episode_lengths = []
    
    def discretize_state(self, state):
        """Diskretizacija kontinualnog stanja"""
        pos, vel = state
        pos_idx = np.digitize(pos, self.pos_bins) - 1
        vel_idx = np.digitize(vel, self.vel_bins) - 1
        
        # Ograničavanje indeksa
        pos_idx = np.clip(pos_idx, 0, self.n_bins - 1)
        vel_idx = np.clip(vel_idx, 0, self.n_bins - 1)
        
        return pos_idx, vel_idx
    
    def epsilon_greedy_policy(self, state):
        """Epsilon-greedy politika za izbor akcije"""
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()  # Eksploracija
        else:
            pos_idx, vel_idx = state
            return np.argmax(self.Q[pos_idx, vel_idx])  # Eksploatacija
    
    def train(self, n_episodes=500, verbose=True):
        """
        Treniranje agenta koristeći SARSA algoritam
        
        SARSA je ON-POLICY algoritam:
        Q(s,a) = Q(s,a) + α[r + γ*Q(s',a') - Q(s,a)]
        
        gde je a' akcija koja će se zaista izvršiti u stanju s'
        """
        for episode in range(n_episodes):
            # Reset okruženja
            state, _ = self.env.reset()
            state = self.discretize_state(state)
            
            # Izbor početne akcije prema epsilon-greedy politici
            action = self.epsilon_greedy_policy(state)
            
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                # Izvršavanje akcije
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                next_state = self.discretize_state(next_state)
                
                # Izbor sledeće akcije prema epsilon-greedy politici (ključna razlika od Q-learning!)
                next_action = self.epsilon_greedy_policy(next_state)
                
                # SARSA update
                pos_idx, vel_idx = state
                next_pos_idx, next_vel_idx = next_state
                
                # TD error
                td_target = reward + self.gamma * self.Q[next_pos_idx, next_vel_idx, next_action] * (not done)
                td_error = td_target - self.Q[pos_idx, vel_idx, action]
                
                # Update Q-vrednosti
                self.Q[pos_idx, vel_idx, action] += self.alpha * td_error
                
                # Prelazak na sledeće stanje i akciju
                state = next_state
                action = next_action  # Koristi akciju koju smo već izabrali (ON-POLICY)
                
                total_reward += reward
                steps += 1
            
            # Čuvanje metrika
            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(steps)
            
            # Decay epsilon
            self.epsilon = max(0.01, self.epsilon * 0.995)
            
            if verbose and (episode + 1) % 50 == 0:
                avg_reward = np.mean(self.episode_rewards[-50:])
                avg_length = np.mean(self.episode_lengths[-50:])
                print(f"Episode {episode + 1}/{n_episodes} | "
                      f"Avg Reward: {avg_reward:.2f} | "
                      f"Avg Length: {avg_length:.0f} | "
                      f"Epsilon: {self.epsilon:.3f}")
        
        self.env.close()
    
    def test(self, n_episodes=5, render=True):
        """Testiranje naučenog agenta"""
        if render:
            test_env = gym.make('MountainCar-v0', render_mode='human')
        else:
            test_env = gym.make('MountainCar-v0')
        
        test_rewards = []
        test_lengths = []
        
        for episode in range(n_episodes):
            state, _ = test_env.reset()
            state = self.discretize_state(state)
            
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                # Greedy politika (bez eksploracije)
                pos_idx, vel_idx = state
                action = np.argmax(self.Q[pos_idx, vel_idx])
                
                next_state, reward, terminated, truncated, _ = test_env.step(action)
                done = terminated or truncated
                state = self.discretize_state(next_state)
                
                total_reward += reward
                steps += 1
            
            test_rewards.append(total_reward)
            test_lengths.append(steps)
            print(f"Test Episode {episode + 1}: Reward = {total_reward:.2f}, Steps = {steps}")
        
        test_env.close()
        
        print(f"\nTest Average Reward: {np.mean(test_rewards):.2f}")
        print(f"Test Average Steps: {np.mean(test_lengths):.0f}")
    
    def plot_results(self):
        """Vizualizacija rezultata treniranja"""
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Grafik nagrade
        axes[0].plot(self.episode_rewards, alpha=0.3, label='Episode Reward')
        
        # Srednja vrednost (rolling average)
        window = 50
        rolling_avg = np.convolve(self.episode_rewards, 
                                  np.ones(window)/window, 
                                  mode='valid')
        axes[0].plot(range(window-1, len(self.episode_rewards)), 
                    rolling_avg, 
                    'r-', 
                    linewidth=2, 
                    label=f'{window}-Episode Moving Average')
        
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Total Reward')
        axes[0].set_title('SARSA Training Progress - Rewards')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Grafik dužine epizoda
        axes[1].plot(self.episode_lengths, alpha=0.3, label='Episode Length')
        
        rolling_avg_length = np.convolve(self.episode_lengths, 
                                         np.ones(window)/window, 
                                         mode='valid')
        axes[1].plot(range(window-1, len(self.episode_lengths)), 
                    rolling_avg_length, 
                    'r-', 
                    linewidth=2, 
                    label=f'{window}-Episode Moving Average')
        
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Steps')
        axes[1].set_title('SARSA Training Progress - Episode Length')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('mountain_car_sarsa_results.png', dpi=300, bbox_inches='tight')
        plt.show()


# ===========================
# GLAVNA SKRIPTA
# ===========================

if __name__ == "__main__":
    print("Mountain Car - SARSA Algoritam")
    
    # Kreiranje i treniranje agenta
    agent = MountainCarSARSA(
        n_bins=20,      # Diskretizacija prostora stanja
        alpha=0.1,      # Learning rate
        gamma=0.99,     # Discount factor
        epsilon=0.1     # Početna epsilon vrednost
    )
    
    agent.train(n_episodes=5000, verbose=True)
    

    print("Treniranje završeno!")

    
    # Vizualizacija rezultata
    agent.plot_results()
    
    # Testiranje naučenog agenta
    print("\nTestiranje naučenog agenta...\n")
    agent.test(n_episodes=5, render=True)
    
