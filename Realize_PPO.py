import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
import gymnasium as gym
import numpy as np


class Policy(nn.Module):
    def __init__(self,state_dim,action_dim):
        super(self).__init__()
        #策略网络
        self.actor = nn.Sequential(
            nn.Linear(state_dim,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,action_dim),
            nn.Softmax(dim=-1)
        )

        #价值函数
        self.critic = nn.Sequential(
            nn.Linear(state_dim,64),
            nn.Tanh(),
            nn.Linear(64,64),
            nn.Tanh(),
            nn.Linear(64,1)
        )

    def init_instance(self):
        pass

    def forward(self,state):
        return self.actor(state),self.critic(state)

class PPO:
    def __init__(self,state_dim,action_dim,lr=3e-4,gamma=0.9,eps_clip=0.2,K_epochs=4):
        self.policy = Policy(state_dim,action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(),lr=lr)
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.MseLoss = nn.MSELoss() #用于计算价值函数的损失

    def select_action(self,state):
        state = torch.FloatTensor(state)
        action_probs,_ = self.policy(state)
        dict = Categorical(action_probs) #创建动作的概率分布
        #采样这个状态下输出的动作
        action = dict.sample()
        logprob = dict.log_prob(action) #计算log概率 后续用于计算策略梯度
        return action.item(),logprob.detach().item()
    
    def update(self,memory):
        #将数据全部转换成tensor
        old_states = torch.FloatTensor(np.array(memory['states']))
        old_actions = torch.LongTensor(np.array(memory['actions']))
        old_logprobs = torch.stack(memory['logprobs']).detach() 
        old_rewards = torch.FloatTensor(np.array(memory['rewards']))
        old_is_terminals = torch.FloatTensor(np.array(memory['is_terminals']).astype(np.int))

        advantages = []
        for reward,is_terminal in zip(reversed(old_rewards),reversed(old_is_terminals)):
            if is_terminal: discounted_reward = 0
            discounted_reward = reward + self.gamma*discounted_reward
            advantages.insert(0,discounted_reward) #插入到列表开头
        advantages= torch.FloatTensor(advantages)
        advantages = (advantages - advantages.mean())/(advantages.std()+1e-7) #标准化优势函数

        for _ in range(self.K_epochs):
            #计算新的动作概率和状态价值
            action_probs,state_values = self.policy(old_states)
            dict = Categorical(action_probs)
            new_action = dict.sample()
            new_logprobs = dict.log_prob(old_actions) #新动作分布下采样老动作的概率
            #还有一步计算entropy的 不知道怎么写

            #开始构建损失函数
            #完善优势函数
            advantages = advantages - state_values.detach().squeeze() 
            ratio = torch.exp(new_logprobs - old_logprobs.detach())
            
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio,1-self.eps_clip,1+self.eps_clip)*advantages

            loss = -torch.min(surr1,surr2).mean() + \
                    0.5*self.MseLoss(state_values,old_rewards.unsqueeze(1)) - \
                    0.01*dict.entropy().mean()
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            


if __name__=='main':
    env = gym.make('CartPole-v1')
    ppo = PPO(state_dim=4,action_dim=2)

    #on policy策略
    #先进行数据采样后再进行策略更新
    for episode in range(500):
        memory = {'states':[], 'actions':[], 'logprobs':[], 'rewards':[],'is_terminals':[]}
        state,_ = env.reset()
        ep_reward = 0  #回合总奖励

        for t in range(200):
            action,logprob = ppo.select_action(state)
            next_state,reward,done,truncated,_ = env.step(action)

            #存储轨迹
            memory['states'].append(state)
            memory['actions'].append(action)
            memory['logprobs'].append(logprob)
            memory['rewards'].append(reward)
            memory['is_terminals'].append(done or truncated)

            state = next_state
            ep_reward += reward #回合奖励直接累加 其实可以优化 不固定

        ppo.update(memory)

        if episode%20==0:
            print('Episode: {}, Reward: {:.2f}'.format(episode,ep_reward))


