import numpy as np
from environment import MahjongEnv


class EnhancedMahjongEnv(MahjongEnv):
    def __init__(self):
        super().__init__()
        self.history_length = 8  # 历史动作记忆长度
        self.action_history = []
        
    def _get_enhanced_observation(self):
        """增强的观察空间"""
        basic_obs = self._get_observation()
        
        # 添加历史信息
        history_obs = np.zeros(30 * self.history_length)
        for i, (player, action) in enumerate(self.action_history[-self.history_length:]):
            start_idx = i * 30
            if action < 30:  # 打牌动作
                history_obs[start_idx + action] = 1
            else:
                # 特殊动作编码
                pass
        
        # 添加游戏阶段信息
        phase_obs = np.zeros(4)  # 4个阶段
        tiles_remaining = len(self.wall)
        if tiles_remaining > 80:
            phase_obs[0] = 1  # 早期
        elif tiles_remaining > 40:
            phase_obs[1] = 1  # 中期
        elif tiles_remaining > 10:
            phase_obs[2] = 1  # 后期
        else:
            phase_obs[3] = 1  # 尾局
            
        # 添加听牌状态
        ting_obs = np.zeros(1)
        if self._is_ting_state():
            ting_obs[0] = 1
            
        # 组合所有观察
        enhanced_obs = {
            'basic': basic_obs,
            'history': history_obs,
            'phase': phase_obs,
            'ting_state': ting_obs
        }
        
        return enhanced_obs
    
    def _is_ting_state(self):
        """判断是否听牌"""
        hand = self.players_hands[self.current_player]
        # 简化版听牌判断逻辑
        for tile in range(30):
            test_hand = hand + [tile]
            if self._is_winning_hand(test_hand):
                return True
        return False
    
    def step(self, action):
        # 记录历史动作
        self.action_history.append((self.current_player, action))
        if len(self.action_history) > self.history_length:
            self.action_history.pop(0)
            
        return super().step(action)