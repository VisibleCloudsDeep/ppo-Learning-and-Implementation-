import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import gymnasium as gym
import numpy as np

# 1. 定义 Actor-Critic 网络
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        # Actor: 输出动作的概率分布 (Policy)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )
        # Critic: 估计状态的价值 (Baseline B(s))
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, state):
        return self.actor(state), self.critic(state)

# 2. PPO 核心算法类
class PPO:
    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, eps_clip=0.2, K_epochs=4):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs # 同一份数据重复训练多少次
        
        self.policy = ActorCritic(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.MseLoss = nn.MSELoss()

    def select_action(self, state):
        state = torch.FloatTensor(state)
        probs, _ = self.policy(state)  # 输入状态 获取动作的概率分布值
        dist = Categorical(probs)  #根据概率进行抽签
        print(f"dist:{dist}") 
        action = dist.sample()  #什么作用
        return action.item(), dist.log_prob(action).detach()#这个动作的对数概率 后续计算

    def update(self, memory):
        # 转换 memory 中的数据为 tensor
        old_states = torch.FloatTensor(np.array(memory['states']))
        old_actions = torch.LongTensor(np.array(memory['actions']))
        old_logprobs = torch.stack(memory['logprobs']).detach()
        
        # 计算 Reward-to-go (R_t)
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory['rewards']), reversed(memory['is_terminals'])):
            #倒序计算 所以是先计算最后一步的奖励
            if is_terminal: discounted_reward = 0
            # 公式: G_t = r_t + gamma * G_{t+1} 此处对应的就是GSE advantage优势函数 逐步乘以gamma(倒叙)
            # 但是并不完整 并没有减去对应状态的价值函数（没有减去base_line） 在后续有减去
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)  #插入列表开头 恢复正序 0是index
        rewards = torch.FloatTensor(rewards)

        # 归一化 Rewards (稳定训练技巧)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-7)

        # K-Epoch 循环更新
        for _ in range(self.K_epochs):
            # 用当前网络计算新的 probs 和 values
            # 5. 用此时此刻正在更新的 policy 网络，重新计算一遍所有旧状态的输出
            # probs: 新策略的动作概率 pi_theta_new
            # state_values: 新的 Critic 对局面的打分 V(s)
            probs, state_values = self.policy(old_states) #对每一个状态在预测一个动作和该状态的价值函数 在当前数据中状态是不变的
            dist = Categorical(probs)
            logprobs = dist.log_prob(old_actions)
            entropy = dist.entropy()

            # 重要性采样系数: ratio = p_new / p_old  目标/采样
            ratio = torch.exp(logprobs - old_logprobs)

            # 计算优势函数 Advantage (A = R_t - B(s))
            advantages = rewards - state_values.detach().squeeze()

            # PPO 核心 Loss: Clipped Objective
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # 总 Loss = -Policy_Loss + Value_Loss - Entropy_Loss
            # 注意: RL 通常是梯度上升，PyTorch 是最小化 Loss，所以策略项加负号
            loss = -torch.min(surr1, surr2).mean() + \
                    0.5 * self.MseLoss(state_values.squeeze(), rewards) - \
                    0.01 * entropy.mean()
            # Part A: Policy Loss  # Part B: Value Loss # Part C: Entropy Loss
            # actor  critic actor
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

# 3. 运行 demo
if __name__ == '__main__':
    env = gym.make('CartPole-v1')
    ppo = PPO(state_dim=4, action_dim=2)
    
    for episode in range(500):  #玩500局 对应的是训练500个epoch? 
        state, _ = env.reset()
        memory = {'states': [], 'actions': [], 'logprobs': [], 'rewards': [], 'is_terminals': []}
        ep_reward = 0
        
        #for 循环内只是用于采集数据而已
        for t in range(200): #每一局最多200步
            action, logprob = ppo.select_action(state) #其会将当前状态传入给policy 脑干网络
            #把动作给环境后 返回下一个状态 奖励 是否结束 
            next_state, reward, done, truncated, _ = env.step(action) 
            
            #记录当前这一局每一步操作
            memory['states'].append(state)
            memory['actions'].append(action)
            memory['logprobs'].append(logprob)
            memory['rewards'].append(reward)
            memory['is_terminals'].append(done or truncated)
            
            state = next_state
            ep_reward += reward
            if done or truncated: break
        
        # 这一回合结束后进行 PPO 更新
        ppo.update(memory)
        
        if episode % 20 == 0:
            print(f"Episode {episode} \t Reward: {ep_reward}")