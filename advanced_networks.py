import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class AttentionLayer(nn.Module):
    """自注意力层，捕捉牌之间的关系"""
    def __init__(self, hidden_dim, num_heads=8):
        super(AttentionLayer, self).__init__()
        self.multihead_attn = nn.MultiheadAttention(hidden_dim, num_heads)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x):
        # x: (seq_len, batch_size, hidden_dim)
        attn_out, _ = self.multihead_attn(x, x, x)
        return self.layer_norm(x + attn_out)

class AdvancedMahjongNet(nn.Module):
    def __init__(self, input_dim=90, hidden_dim=512, output_dim=35):
        super(AdvancedMahjongNet, self).__init__()
        
        # 特征提取层
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # 注意力机制处理手牌序列
        self.hand_attention = AttentionLayer(hidden_dim)
        
        # 策略头和价值头
        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        self.critic_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # 基础特征提取
        features = self.feature_net(x)  # (batch_size, hidden_dim)
        
        # 应用注意力 (将特征视为序列)
        features_seq = features.unsqueeze(0)  # (1, batch_size, hidden_dim)
        attended_features = self.hand_attention(features_seq)
        attended_features = attended_features.squeeze(0)
        
        # 输出头
        action_probs = F.softmax(self.actor_head(attended_features), dim=-1)
        state_value = self.critic_head(attended_features)
        
        return action_probs, state_value