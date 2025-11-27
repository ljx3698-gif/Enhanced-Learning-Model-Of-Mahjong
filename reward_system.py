from collections import defaultdict


class AdvancedRewardSystem:
    def __init__(self):
        self.reward_weights = {
            'win': 10.0,
            'ting': 2.0,
            'kong': 3.0,
            'pong': 1.0,
            'hand_quality': 0.1,
            'defensive_play': 0.5
        }
    
    def calculate_reward(self, env, action):
        """计算综合奖励"""
        reward = 0
        
        # 基础胡牌奖励
        if env._check_win() > 0:
            reward += self.reward_weights['win']
        
        # 听牌奖励
        if env._is_ting_state():
            reward += self.reward_weights['ting']
            
        # 手牌质量奖励
        hand_quality = self._evaluate_hand_quality(env.players_hands[env.current_player])
        reward += hand_quality * self.reward_weights['hand_quality']
        
        # 防守性打牌奖励
        defensive_score = self._evaluate_defensive_play(env, action)
        reward += defensive_score * self.reward_weights['defensive_play']
        
        return reward
    
    def _evaluate_hand_quality(self, hand):
        """评估手牌质量"""
        score = 0
        tile_counts = defaultdict(int)
        
        for tile in hand:
            tile_counts[tile] += 1
            
        # 对子加分
        pairs = sum(1 for count in tile_counts.values() if count >= 2)
        score += pairs * 0.5
        
        # 刻子加分
        triplets = sum(1 for count in tile_counts.values() if count >= 3)
        score += triplets * 1.0
        
        # 顺子加分
        score += self._count_sequences(hand) * 0.3
        
        return score
    
    def _evaluate_defensive_play(self, env, action):
        """评估防守性打牌"""
        if action >= 30:  # 不是打牌动作
            return 0
            
        tile = action
        # 检查是否打出了安全牌（其他玩家弃过的牌）
        for discard_pile in env.discards:
            if tile in discard_pile:
                return 1.0
                
        return -0.5  # 打出危险牌惩罚