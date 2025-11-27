import numpy as np
import random
from collections import defaultdict
from enum import Enum

class ActionType(Enum):
    DISCARD = 0      # 打牌
    CHOW = 1         # 吃
    PONG = 2         # 碰
    KONG = 3         # 杠
    WIN = 4          # 胡
    PASS = 5         # 过

class MahjongEnv:
    def __init__(self):
        self.reset()
        
    def reset(self):
        # 初始化牌墙 (简化版: 108张条筒万)
        self.tiles = []
        for suit in range(3):  # 条、筒、万
            for value in range(1, 10):  # 1-9
                self.tiles.extend([suit * 10 + value] * 4)
        
        random.shuffle(self.tiles)
        
        # 初始化玩家手牌
        self.players_hands = [[] for _ in range(4)]
        for i in range(4):
            self.players_hands[i] = self.tiles[i*13:(i+1)*13]
            self.players_hands[i].sort()
        
        self.wall = self.tiles[52:]  # 剩余牌墙
        self.discards = [[] for _ in range(4)]  # 弃牌堆
        self.current_player = 0
        self.last_action = None
        self.last_tile = None
        self.done = False
        self.rewards = [0, 0, 0, 0]
        
        return self._get_observation()
    
    def _get_observation(self):
        """获取当前玩家的观察状态"""
        obs = {}
        
        # 当前玩家手牌 (one-hot编码)
        hand_obs = np.zeros(30)  # 30种牌型
        for tile in self.players_hands[self.current_player]:
            hand_obs[tile] += 1
        
        # 其他玩家的弃牌
        discard_obs = np.zeros(30)
        for i in range(4):
            if i != self.current_player:
                for tile in self.discards[i]:
                    discard_obs[tile] += 1
        
        # 最近打出的牌
        last_tile_obs = np.zeros(30)
        if self.last_tile is not None:
            last_tile_obs[self.last_tile] = 1
        
        # 可用动作掩码
        action_mask = self._get_action_mask()
        
        obs['hand'] = hand_obs
        obs['discards'] = discard_obs
        obs['last_tile'] = last_tile_obs
        obs['action_mask'] = action_mask
        obs['player_id'] = self.current_player
        
        return obs
    
    def _get_action_mask(self):
        """获取可用动作掩码"""
        mask = np.zeros(30 + 5)  # 30种打牌动作 + 5种特殊动作
        
        # 总是可以打出手牌中的牌
        for tile in set(self.players_hands[self.current_player]):
            mask[tile] = 1
        
        # 特殊动作 (简化版，实际需要复杂判断)
        mask[30:] = 1  # PASS, CHOW, PONG, KONG, WIN
        
        return mask
    
    def step(self, action):
        reward = 0
        info = {}
        
        if action < 30:  # 打牌动作
            tile_to_discard = action
            if tile_to_discard in self.players_hands[self.current_player]:
                self.players_hands[self.current_player].remove(tile_to_discard)
                self.discards[self.current_player].append(tile_to_discard)
                self.last_tile = tile_to_discard
                self.last_action = ActionType.DISCARD
                
                # 摸牌
                if self.wall:
                    new_tile = self.wall.pop(0)
                    self.players_hands[self.current_player].append(new_tile)
                    self.players_hands[self.current_player].sort()
                
                reward = self._check_win()  # 检查是否胡牌
                
        else:  # 特殊动作
            action_type = ActionType(action - 30)
            if action_type == ActionType.PASS:
                # 过，轮到下家
                pass
            # 其他特殊动作实现略...
        
        # 切换到下一个玩家
        self.current_player = (self.current_player + 1) % 4
        
        # 检查游戏结束条件
        if not self.wall:  # 牌墙摸完
            self.done = True
            reward = self._calculate_final_reward()
        
        next_obs = self._get_observation()
        return next_obs, reward, self.done, info
    
    def _check_win(self):
        """检查是否可以胡牌 (简化版)"""
        hand = self.players_hands[self.current_player]
        if self._is_winning_hand(hand):
            return 10  # 胡牌奖励
        return 0
    
    def _is_winning_hand(self, hand):
        """判断是否胡牌 (简化版七对判断)"""
        tile_count = defaultdict(int)
        for tile in hand:
            tile_count[tile] += 1
        
        # 简单判断七对
        pairs = sum(1 for count in tile_count.values() if count == 2)
        if pairs == 7:
            return True
        return False
    
    def _calculate_final_reward(self):
        """计算最终奖励"""
        # 简化实现
        return 0