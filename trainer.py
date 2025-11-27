import numpy as np
import torch

class PPOTrainer:
    def __init__(self, env, agent, num_epochs=4, batch_size=64):
        self.env = env
        self.agent = agent
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        print(f"🎯 训练器初始化完成，使用设备: {agent.device}")
        
    def compute_advantages(self, rewards, values, dones, next_value):
        """计算优势函数"""
        advantages = []
        returns = []
        gae = 0
        next_value = next_value
        
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.agent.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.agent.gamma * 0.95 * (1 - dones[t]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
            next_value = values[t]
            
        return advantages, returns
    
    def _state_to_tensor(self, state):
        """将状态转换为张量"""
        return np.concatenate([state['hand'], state['discards'], state['last_tile']])
    
    def train(self, num_episodes=1000):
        episode_rewards = []
        device = self.agent.device
        print(f"🚀 开始训练，使用设备: {device}")
        
        for episode in range(num_episodes):
            state = self.env.reset()
            states = []
            actions = []
            log_probs = []
            rewards = []
            dones = []
            
            episode_reward = 0
            done = False
            
            while not done:
                obs = self._state_to_tensor(state)
                # 使用agent的get_action方法，确保在正确设备上运行
                action, log_prob = self.agent.get_action(state)
                next_state, reward, done, _ = self.env.step(action)
                
                states.append(obs)
                actions.append(action)
                log_probs.append(log_prob)
                rewards.append(reward)
                dones.append(done)
                
                state = next_state
                episode_reward += reward
            
            # 将数据转换为numpy数组
            states = np.array(states)
            actions = np.array(actions)
            log_probs = np.array(log_probs)
            rewards = np.array(rewards)
            dones = np.array(dones)
            
            # 计算最后一个状态的值，确保在正确设备上运行
            with torch.no_grad():
                last_obs_tensor = torch.FloatTensor(self._state_to_tensor(state)).unsqueeze(0).to(device, non_blocking=True)
                _, last_value = self.agent.policy(last_obs_tensor)
                last_value = last_value.item()
            
            # 计算优势和回报
            advantages, returns = self.compute_advantages(rewards, np.zeros_like(rewards), dones, last_value)
            
            # 准备rollout数据，符合agent.update的新接口
            rollouts = (states, actions, log_probs, returns, dones)
            
            # 多个epoch的优化
            for epoch in range(self.num_epochs):
                indices = np.random.permutation(len(states))
                
                for start in range(0, len(states), self.batch_size):
                    end = start + self.batch_size
                    batch_indices = indices[start:end]
                    
                    # 提取批次数据
                    batch_rollouts = (
                        states[batch_indices],
                        actions[batch_indices],
                        log_probs[batch_indices],
                        np.array(returns)[batch_indices],
                        dones[batch_indices]
                    )
                    
                    # 更新agent，传递完整的rollout批次
                    loss_info = self.agent.update(batch_rollouts)
            
            episode_rewards.append(episode_reward)
            
            # 定期打印训练信息
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:]) if episode_rewards else 0
                print(f"📊 Episode {episode:4d} | 平均奖励: {avg_reward:.2f} | 设备: {device}")
                
                # 清理CUDA缓存（如果可用）
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        return episode_rewards