import os
# 设置环境变量以避免OpenMP库冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import numpy as np
from advanced_networks import AdvancedMahjongNet
from agent import PPOAgent
from curriculum_trainer import CurriculumTrainer
from enhanced_environment import EnhancedMahjongEnv
from experience_replay import PrioritizedExperienceReplay
from reward_system import AdvancedRewardSystem

# 全局CUDA优化设置
def setup_cuda_optimization():
    """设置CUDA优化参数"""
    if torch.cuda.is_available():
        # 启用CuDNN加速
        torch.backends.cudnn.enabled = True
        # 为CNN自动选择最佳算法
        torch.backends.cudnn.benchmark = True
        # 允许非确定性算法（在某些情况下可以提高性能）
        torch.backends.cudnn.deterministic = False
        print(f"🌐 CUDA优化已启用: {torch.cuda.get_device_name(0)}")
        print(f"🌐 CUDA版本: {torch.version.cuda}")
        print(f"🌐 可用GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("🌐 GPU不可用，使用CPU模式")


def main():
    print("🚀 开始优化训练流程...")
    
    # 0. 初始化CUDA优化
    setup_cuda_optimization()
    
    # 1. 创建增强环境
    env = EnhancedMahjongEnv()
    print("🎮 环境已初始化")
    
    # 2. 创建改进的智能体（会自动检测并使用GPU）
    agent = PPOAgent()
    
    # 使用改进的网络并确保移到正确的设备上
    print(f"🔄 替换为高级网络模型")
    advanced_net = AdvancedMahjongNet()
    # 直接在创建时就移到正确设备，避免额外的数据传输
    advanced_net = advanced_net.to(agent.device, non_blocking=True)
    agent.policy = advanced_net
    print(f"✅ 高级网络已加载到: {next(agent.policy.parameters()).device}")
    
    # 3. 设置奖励系统
    reward_system = AdvancedRewardSystem()
    print("🎯 奖励系统已初始化")
    
    # 4. 创建课程学习训练器
    trainer = CurriculumTrainer(env, agent)
    print("📚 课程训练器已初始化")
    
    # 5. 添加经验回放
    replay_buffer = PrioritizedExperienceReplay()
    print("📝 经验回放缓冲区已初始化")
    
    # 6. 训练监控
    best_reward = -float('inf')
    rewards_history = []
    print(f"🎢 开始训练，使用设备: {agent.device}")
    
    for episode in range(10000):
        # 调整难度
        if episode % 100 == 0:
            avg_reward = np.mean(rewards_history[-100:]) if rewards_history else 0
            trainer.adjust_difficulty(episode, avg_reward)
        
        # 训练一个episode
        episode_reward = trainer.train_episode()
        rewards_history.append(episode_reward)
        
        # 保存最佳模型
        if episode_reward > best_reward:
            best_reward = episode_reward
            model_path = f'best_model_{episode}.pth'
            agent.save_model(model_path)
            print(f"🏆 新的最佳模型已保存: {model_path}, 奖励值: {episode_reward:.2f}")
        
        # 定期评估和清理
        if episode % 500 == 0:
            eval_score = evaluate_model(agent, env)
            print(f"📊 Episode {episode}, 评估分数: {eval_score:.2f}, 当前设备: {agent.device}")
            
            # 清理CUDA缓存（如果可用）
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                print("🧹 CUDA缓存已清理")

def evaluate_model(agent, env, num_eval_episodes=100):
    """评估模型性能，确保在正确设备上运行"""
    print(f"🔍 开始评估模型，使用设备: {agent.device}")
    total_rewards = 0
    
    # 在评估模式下，确保模型设置为eval模式
    agent.policy.eval()
    
    try:
        for i in range(num_eval_episodes):
            state = env.reset()
            episode_reward = 0
            done = False
            
            while not done:
                # 确保get_action在正确设备上运行
                action, _ = agent.get_action(state)
                next_state, reward, done, _ = env.step(action)
                episode_reward += reward
                state = next_state
                
            total_rewards += episode_reward
            
            # 每10个评估回合打印一次进度
            if (i + 1) % 10 == 0:
                print(f"   已完成 {i + 1}/{num_eval_episodes} 评估回合")
    finally:
        # 评估完成后切换回训练模式
        agent.policy.train()
    
    avg_reward = total_rewards / num_eval_episodes
    print(f"✅ 评估完成，平均奖励: {avg_reward:.2f}")
    return avg_reward

if __name__ == "__main__":
    main()