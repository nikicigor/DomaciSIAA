import gymnasium as gym
import numpy as np
from collections import defaultdict
import warnings
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

# Filip Trisic IN9/2022
# Igor Nikic IN14/2022
SEED = 42
np.random.seed(SEED)


env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=False)
n_states = env.observation_space.n
n_actions = env.action_space.n

print(f"  - Broj stanja: {n_states}")
print(f"  - Broj akcija: {n_actions}")
print(f"  - Deterministički režim (is_slippery=False)")
print()

def epsilon_greedy_policy(Q, state, epsilon, n_actions):
    if np.random.random() < epsilon:
        return np.random.randint(n_actions)
    else:
        return np.argmax(Q[state])

def generate_episode(env, Q, epsilon, n_actions):
    episode = []
    state, _ = env.reset()
    done = False
    
    while not done:
        action = epsilon_greedy_policy(Q, state, epsilon, n_actions)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode.append((state, action, reward))
        state = next_state
    
    return episode

def naive_monte_carlo(env, n_episodes=5000, gamma=0.95, 
                      epsilon_start=0.5, epsilon_end=0.01, epsilon_decay_episodes=4000):
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    
    Q = np.ones((n_states, n_actions)) * 1.0 / (1 - gamma)
    
    returns = defaultdict(list)
    returns_history = []
    episode_lengths = []
    successes = 0
    
    print(f"Parametri: n_episodes={n_episodes}, gamma={gamma}")
    print(f"Epsilon: {epsilon_start} → {epsilon_end} linearno")
    print()
    
    for episode_num in range(n_episodes):
        if episode_num < epsilon_decay_episodes:
            epsilon = epsilon_start - (epsilon_start - epsilon_end) * (episode_num / epsilon_decay_episodes)
        else:
            epsilon = epsilon_end
        
        episode = generate_episode(env, Q, epsilon, n_actions)
        
        G = 0
        for t in range(len(episode) - 1, -1, -1):
            state, action, reward = episode[t]
            G = gamma * G + reward
            returns[(state, action)].append(G)
            Q[state, action] = np.mean(returns[(state, action)])
        
        episode_return = sum([r for _, _, r in episode])
        returns_history.append(episode_return)
        episode_lengths.append(len(episode))
        
        if episode_return > 0:
            successes += 1
        
        if (episode_num + 1) % 500 == 0:
            recent_avg = np.mean(returns_history[-500:])
            recent_success = np.sum([r > 0 for r in returns_history[-500:]]) / 500
            avg_length = np.mean(episode_lengths[-500:])
            print(f"Epizoda {episode_num + 1:4d} , "
                  f"Avg povrat: {recent_avg:.3f} , "
                  f"Uspeh: {recent_success*100:5.1f}% , "
                  f"Avg koraka: {avg_length:.1f} , "
                  f"ε={epsilon:.3f}")
    
    success_rate = successes / n_episodes

    
    return Q, returns_history, episode_lengths

def incremental_monte_carlo(env, n_episodes=5000, gamma=0.95, alpha=0.1,
                           epsilon_start=0.5, epsilon_end=0.01, epsilon_decay_episodes=4000):
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    
    Q = np.ones((n_states, n_actions)) * 1.0 / (1 - gamma)
    
    returns_history = []
    episode_lengths = []
    successes = 0
    
    print("pocetak treniranja")

    print(f"Parametri: n_episodes={n_episodes}, gamma={gamma}, alpha={alpha}")
    print(f"Epsilon: {epsilon_start} → {epsilon_end} linearno")
    print()
    
    for episode_num in range(n_episodes):
        if episode_num < epsilon_decay_episodes:
            epsilon = epsilon_start - (epsilon_start - epsilon_end) * (episode_num / epsilon_decay_episodes)
        else:
            epsilon = epsilon_end
        
        episode = generate_episode(env, Q, epsilon, n_actions)
        
        G = 0
        for t in range(len(episode) - 1, -1, -1):
            state, action, reward = episode[t]
            G = gamma * G + reward
            Q[state, action] = Q[state, action] + alpha * (G - Q[state, action])
        
        episode_return = sum([r for _, _, r in episode])
        returns_history.append(episode_return)
        episode_lengths.append(len(episode))
        
        if episode_return > 0:
            successes += 1
        
        if (episode_num + 1) % 500 == 0:
            recent_avg = np.mean(returns_history[-500:])
            recent_success = np.sum([r > 0 for r in returns_history[-500:]]) / 500
            avg_length = np.mean(episode_lengths[-500:])
            print(f"Epizoda {episode_num + 1:4d} , "
                  f"Avg povrat: {recent_avg:.3f} , "
                  f"Uspeh: {recent_success*100:5.1f}% , "
                  f"Avg koraka: {avg_length:.1f} , "
                  f"ε={epsilon:.3f}")
    
    success_rate = successes / n_episodes
    print()
    print(f"Ukupna stopa uspeha je: {success_rate*100:.2f}%")
    print()
    
    return Q, returns_history, episode_lengths



Q_naive, returns_naive, lengths_naive = naive_monte_carlo(env)

np.random.seed(SEED)
env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=False)

Q_incremental, returns_incremental, lengths_incremental = incremental_monte_carlo(env)

def evaluate_policy(env, Q, n_episodes=1000):
    successes = 0
    total_steps = 0
    
    for _ in range(n_episodes):
        state, _ = env.reset()
        done = False
        steps = 0
        
        while not done and steps < 100:
            action = np.argmax(Q[state])
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
            
            if reward > 0:
                successes += 1
                total_steps += steps
                break
    
    success_rate = successes / n_episodes
    avg_steps = total_steps / successes if successes > 0 else 0
    
    return success_rate, avg_steps



success_naive, steps_naive = evaluate_policy(env, Q_naive)
print(f"Naivni Monte Karlo:")
print(f"Stopa uspeha: {success_naive * 100:.2f}%")
print(f"Prosečan broj koraka: {steps_naive:.2f}")
print()

success_incremental, steps_incremental = evaluate_policy(env, Q_incremental)
print(f"Inkrementalni Monte Karlo:")
print(f"Stopa uspeha: {success_incremental * 100:.2f}%")
print(f"Prosečan broj koraka: {steps_incremental:.2f}")
print()






def rolling_average(data, window=100):
    return np.convolve(data, np.ones(window)/window, mode='valid')

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

ax1 = axes[0, 0]
success_naive_bin = [1 if r > 0 else 0 for r in returns_naive]
rolling_naive = rolling_average(success_naive_bin, 100)
ax1.plot(range(100, len(success_naive_bin)+1), rolling_naive * 100, 
         color='#2E86AB', linewidth=2)
ax1.set_xlabel('Epizoda', fontsize=11)
ax1.set_ylabel('Stopa uspeha (%)', fontsize=11)
ax1.set_title('Naivni Monte Carlo - Stopa uspeha (rolling avg 100)', 
              fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_ylim([0, 105])

ax2 = axes[0, 1]
success_incr_bin = [1 if r > 0 else 0 for r in returns_incremental]
rolling_incr = rolling_average(success_incr_bin, 100)
ax2.plot(range(100, len(success_incr_bin)+1), rolling_incr * 100, 
         color='#A23B72', linewidth=2)
ax2.set_xlabel('Epizoda', fontsize=11)
ax2.set_ylabel('Stopa uspeha (%)', fontsize=11)
ax2.set_title('Inkrementalni Monte Carlo - Stopa uspeha (rolling avg 100)', 
              fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.set_ylim([0, 105])

ax3 = axes[1, 0]
rolling_lengths_naive = rolling_average(lengths_naive, 100)
rolling_lengths_incr = rolling_average(lengths_incremental, 100)
ax3.plot(range(100, len(lengths_naive)+1), rolling_lengths_naive, 
         label='Naivni MC', color='#2E86AB', linewidth=2)
ax3.plot(range(100, len(lengths_incremental)+1), rolling_lengths_incr, 
         label='Inkrementalni MC', color='#A23B72', linewidth=2)
ax3.set_xlabel('Epizoda', fontsize=11)
ax3.set_ylabel('Broj koraka', fontsize=11)
ax3.set_title('Prosečan broj koraka po epizodi (rolling avg 100)', 
              fontsize=12, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)

ax4 = axes[1, 1]
categories = ['Naivni MC', 'Inkrementalni MC']
success_rates = [success_naive * 100, success_incremental * 100]
colors = ['#2E86AB', '#A23B72']
bars = ax4.bar(categories, success_rates, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
ax4.set_ylabel('Stopa uspeha (%)', fontsize=11)
ax4.set_title('Finalna stopa uspeha (1000 test epizoda)', 
              fontsize=12, fontweight='bold')
ax4.set_ylim([0, 105])
ax4.grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars, success_rates):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{val:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

action_symbols = ['←', '↓', '→', '↑']  # LEVO, DOLE, DESNO, GORE
lake_map = [
    ['S', 'F', 'F', 'F'],
    ['F', 'H', 'F', 'H'],
    ['F', 'F', 'F', 'H'],
    ['F', 'F', 'F', 'G']
]

def visualize_policy(ax, Q, title):
    for i in range(4):
        for j in range(4):
            state = i * 4 + j
            cell = lake_map[i][j]
            
            # Boja polja
            if cell == 'S':
                color = '#90EE90'  # svetlo zelena
            elif cell == 'H':
                color = '#FF6B6B'  # svetlo crvena
            elif cell == 'G':
                color = '#FFD700'  # zlatna
            else:
                color = '#E8F4F8'  # svetlo plava
            
            rect = plt.Rectangle((j, 3-i), 1, 1, facecolor=color, 
                                edgecolor='black', linewidth=2)
            ax.add_patch(rect)
            
            # Oznaka tipa polja
            ax.text(j + 0.5, 3-i + 0.75, cell, ha='center', va='center',
                   fontsize=14, fontweight='bold')
            
            # Strelica (osim za H i G)
            if cell not in ['H', 'G']:
                best_action = np.argmax(Q[state])
                ax.text(j + 0.5, 3-i + 0.35, action_symbols[best_action], 
                       ha='center', va='center', fontsize=28, color='blue',
                       fontweight='bold')
                
                # Q-vrednost
                max_q = np.max(Q[state])
                ax.text(j + 0.5, 3-i + 0.1, f'{max_q:.2f}', 
                       ha='center', va='center', fontsize=8, color='darkblue')
    
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)

visualize_policy(axes[0], Q_naive, 'Naučena politika - Naivni Monte Carlo')
visualize_policy(axes[1], Q_incremental, 'Naučena politika - Inkrementalni Monte Carlo')

plt.tight_layout()
plt.show()

# 3. HEATMAP Q-VREDNOSTI
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

action_names = ['LEVO (0)', 'DOLE (1)', 'DESNO (2)', 'GORE (3)']

for action in range(4):
    # Naivni MC
    q_values_naive = Q_naive[:, action].reshape(4, 4)
    im1 = axes[0, action].imshow(q_values_naive, cmap='RdYlGn', aspect='auto')
    axes[0, action].set_title(f'Naivni MC - {action_names[action]}', fontsize=10, fontweight='bold')
    
    for i in range(4):
        for j in range(4):
            text = axes[0, action].text(j, i, f'{q_values_naive[i, j]:.2f}',
                                       ha="center", va="center", color="black", fontsize=9)
    
    axes[0, action].set_xticks([])
    axes[0, action].set_yticks([])
    plt.colorbar(im1, ax=axes[0, action], fraction=0.046, pad=0.04)
    
    # Inkrementalni MC
    q_values_incr = Q_incremental[:, action].reshape(4, 4)
    im2 = axes[1, action].imshow(q_values_incr, cmap='RdYlGn', aspect='auto')
    axes[1, action].set_title(f'Inkrementalni MC - {action_names[action]}', fontsize=10, fontweight='bold')
    
    for i in range(4):
        for j in range(4):
            text = axes[1, action].text(j, i, f'{q_values_incr[i, j]:.2f}',
                                       ha="center", va="center", color="black", fontsize=9)
    
    axes[1, action].set_xticks([])
    axes[1, action].set_yticks([])
    plt.colorbar(im2, ax=axes[1, action], fraction=0.046, pad=0.04)

fig.suptitle('Q-vrednosti za sve akcije', fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
plt.show()

