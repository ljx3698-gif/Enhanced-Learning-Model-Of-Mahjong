import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

# 设置CUDA优先级
torch.backends.cudnn.benchmark = True  # 为CNN加速
torch.backends.cudnn.enabled = True    # 启用CuDNN

class MahjongNet(nn.Module):
    def __init__(self, input_dim=90, hidden_dim=256, output_dim=35):
        super(MahjongNet, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        self.actor = nn.Linear(hidden_dim, output_dim)
        self.critic = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        features = self.network(x)
        action_probs = F.softmax(self.actor(features), dim=-1)
        state_value = self.critic(features)
        return action_probs, state_value

class PPOAgent:
    def __init__(self, state_dim=90, action_dim=35, lr=3e-4, gamma=0.99, clip_epsilon=0.2):
        # 强制优先使用GPU
        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
            # 确保CUDA初始化
            torch.cuda.init()
            # 设置默认张量类型为CUDA
            torch.set_default_tensor_type('torch.cuda.FloatTensor')
            print(f"✅ GPU可用: {torch.cuda.get_device_name(0)}")
            print(f"✅ CUDA版本: {torch.version.cuda}")
        else:
            self.device = torch.device("cpu")
            print(f"⚠️ GPU不可用，使用CPU")
            print(f"⚠️ 建议安装CUDA兼容的PyTorch以获得更好性能")
        
        # 初始化模型并移到设备
        self.policy = MahjongNet(state_dim, 256, action_dim)
        self.policy = self.policy.to(self.device)
        
        # 初始化优化器和超参数
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 打印设备使用情况
        print(f"📱 模型已移至设备: {next(self.policy.parameters()).device}")
        
    def get_action(self, state):
        # 提取状态信息
        hand = state['hand']
        discards = state['discards']
        last_tile = state['last_tile']
        action_mask = state['action_mask']
    
        # 状态转换
        obs = np.concatenate([hand, discards, last_tile])
    
        # 直接在设备上创建张量，避免不必要的CPU-GPU数据传输
        obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device, non_blocking=True)
        action_mask_tensor = torch.FloatTensor(action_mask).unsqueeze(0).to(self.device, non_blocking=True)
        
        # 模型推理
        self.policy.eval()
        with torch.no_grad():
            action_probs, _ = self.policy(obs_tensor)
            masked_probs = action_probs * action_mask_tensor
            masked_probs = masked_probs / (masked_probs.sum(-1, keepdim=True) + 1e-8)
        
            dist = torch.distributions.Categorical(masked_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
    
        self.policy.train()
        return action.item(), log_prob.item()
    
    def update(self, rollouts):
        states, actions, old_log_probs, returns, masks = rollouts
        
        # 确保所有数据直接在GPU上处理，使用non_blocking加速传输
        states_tensor = torch.FloatTensor(np.array(states)).to(self.device, non_blocking=True)
        actions_tensor = torch.LongTensor(actions).to(self.device, non_blocking=True)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device, non_blocking=True)
        returns_tensor = torch.FloatTensor(returns).to(self.device, non_blocking=True)
        masks_tensor = torch.FloatTensor(masks).to(self.device, non_blocking=True)
        
        # 计算优势函数
        with torch.no_grad():
            _, values = self.policy(states_tensor)
            values = values.squeeze(1)
            # 使用广义优势估计
            next_values = torch.cat([values[1:], torch.zeros(1).to(self.device)])
            deltas = returns_tensor + self.gamma * next_values * masks_tensor - values
            advantages = torch.zeros_like(returns_tensor).to(self.device)
            running_advantage = 0
            for t in reversed(range(len(deltas))):
                running_advantage = deltas[t] + self.gamma * running_advantage * masks_tensor[t]
                advantages[t] = running_advantage
        
        # 归一化优势函数
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 优化策略网络
        action_probs, _ = self.policy(states_tensor)
        dist = torch.distributions.Categorical(action_probs)
        new_log_probs = dist.log_prob(actions_tensor)
        
        # PPO裁剪目标
        ratio = torch.exp(new_log_probs - old_log_probs_tensor)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()
        
        # 计算值函数损失
        _, values = self.policy(states_tensor)
        values = values.squeeze(1)
        value_loss = F.mse_loss(values, returns_tensor)
        
        # 计算总损失
        total_loss = policy_loss + 0.5 * value_loss
        
        # 梯度更新，使用梯度裁剪防止梯度爆炸
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
        self.optimizer.step()
        
        # 清理可能的CUDA缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'total_loss': total_loss.item()
        }
    
    def save_model(self, path="model.pth"):
        # 保存模型到CPU以确保兼容性
        torch.save({
            'model_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': {
                'state_dim': self.state_dim,
                'action_dim': self.action_dim,
                'lr': self.optimizer.param_groups[0]['lr'],
                'gamma': self.gamma,
                'clip_epsilon': self.clip_epsilon
            },
            'device': str(self.device)
        }, path)
        print(f"📥 模型已保存到: {path}")
    
    def load_model(self, path="model.pth"):
        # 加载模型时使用map_location确保在当前设备上运行
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 更新配置
        config = checkpoint.get('config', {})
        self.state_dim = config.get('state_dim', self.state_dim)
        self.action_dim = config.get('action_dim', self.action_dim)
        self.gamma = config.get('gamma', self.gamma)
        self.clip_epsilon = config.get('clip_epsilon', self.clip_epsilon)
        
        # 将模型移至当前设备
        self.policy = self.policy.to(self.device)
        print(f"📤 模型已加载并移至设备: {next(self.policy.parameters()).device}")
        return True