from agent import PPOAgent


class SelfPlayTrainer:
    def __init__(self, env_class, num_agents=4):
        self.env_class = env_class
        self.num_agents = num_agents
        self.agents = [PPOAgent() for _ in range(num_agents)]
        self.elo_ratings = [1200] * num_agents  # ELO评分系统
        
    def train_round(self, num_games=100):
        """进行一轮自对弈训练"""
        for game in range(num_games):
            env = self.env_class()
            observations = env.reset()
            dones = [False] * self.num_agents
            
            while not any(dones):
                current_player = env.current_player
                state = observations
                
                # 当前玩家选择动作
                action, log_prob = self.agents[current_player].get_action(state)
                next_state, reward, done, info = env.step(action)
                
                # 存储经验并学习
                self._store_experience(current_player, state, action, reward, next_state, done)
                
                observations = next_state
                dones = [done] * self.num_agents
            
            # 更新ELO评分
            self._update_elo_ratings(env.rewards)
            
        # 定期更新对手池
        if game % 50 == 0:
            self._update_opponent_pool()
    
    def _update_elo_ratings(self, rewards):
        """更新ELO评分"""
        # 简化的ELO更新逻辑
        k_factor = 32
        for i in range(self.num_agents):
            for j in range(self.num_agents):
                if i != j:
                    expected = 1 / (1 + 10 ** ((self.elo_ratings[j] - self.elo_ratings[i]) / 400))
                    actual = 1 if rewards[i] > rewards[j] else 0
                    self.elo_ratings[i] += k_factor * (actual - expected)