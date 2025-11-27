from trainer import PPOTrainer
import numpy as np
import torch

class CurriculumTrainer(PPOTrainer):
    def __init__(self, env, agent, difficulty_levels=5, num_epochs=4, batch_size=64):
        super().__init__(env, agent, num_epochs, batch_size)
        self.difficulty_levels = difficulty_levels
        self.current_level = 0
        self.success_count = 0
        self.total_episodes = 0
        self._apply_difficulty_settings()
        print(f"🎓 课程训练器初始化完成，当前难度: {self.current_level}")
    
    def adjust_difficulty(self, episode, success_rate):
        if episode < 500:
            self.current_level = 0
        elif episode < 1000 and success_rate > 0.3:
            self.current_level = 1
        elif episode < 2000 and success_rate > 0.4:
            self.current_level = 2
        elif episode < 3000 and success_rate > 0.5:
            self.current_level = 3
        else:
            self.current_level = 4
        self._apply_difficulty_settings()
    
    def _apply_difficulty_settings(self):
        self.env.enable_special_actions = False
        self.env.enable_pong = False
        self.env.enable_kong = False
        self.env.enable_chow = False
        self.env.enable_all_actions = False
        
        if self.current_level == 0:
            pass
        elif self.current_level == 1:
            self.env.enable_pong = True
        elif self.current_level == 2:
            self.env.enable_pong = True
            self.env.enable_kong = True
        elif self.current_level == 3:
            self.env.enable_pong = True
            self.env.enable_kong = True
            self.env.enable_chow = True
        else:
            self.env.enable_all_actions = True

    def train_episode(self):
        self.total_episodes += 1
        episode_reward = 0
        done = False
        success = False
        device = self.agent.device
        
        state = self.env.reset()
        states = []
        actions = []
        log_probs = []
        rewards = []
        dones = []
        
        while not done:
            # 获取当前状态的观察
            obs = self._state_to_tensor(state)
            # 使用agent的get_action方法，确保在正确设备上运行
            action, log_prob = self.agent.get_action(state)
            next_state, reward, done, info = self.env.step(action)
            
            # 存储轨迹数据
            states.append(obs)
            actions.append(action)
            log_probs.append(log_prob)
            rewards.append(reward)
            dones.append(done)
            
            episode_reward += reward
            state = next_state
            
            if done and info.get("is_win", False):
                success = True
        
        # 更新成功计数和难度
        if success:
            self.success_count += 1
        success_rate = self.success_count / self.total_episodes if self.total_episodes > 0 else 0.0
        self.adjust_difficulty(self.total_episodes, success_rate)
        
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
        
        return episode_reward

    def train(self, num_episodes=1000):
        episode_rewards = []
        device = self.agent.device
        print(f"🎯 课程训练开始，初始难度: {self.current_level}, 使用设备: {device}")
        
        for episode in range(num_episodes):
            episode_reward = self.train_episode()
            episode_rewards.append(episode_reward)
            
            if episode % 100 == 0:
                avg_reward = np.mean(episode_rewards[-100:]) if episode_rewards else 0
                success_rate = self.success_count / self.total_episodes if self.total_episodes > 0 else 0.0
                print(f"📈 Episode {episode:4d} | 平均奖励: {avg_reward:.2f} | 难度: {self.current_level} | 胜率: {success_rate:.3f} | 设备: {device}")

                # 清理CUDA缓存（如果可用）
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    print(f"🧹 CUDA缓存已清理")

        return episode_rewards