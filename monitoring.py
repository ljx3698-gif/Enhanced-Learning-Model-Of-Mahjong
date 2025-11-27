import matplotlib.pyplot as plt

class TrainingMonitor:
    def __init__(self):
        self.metrics = {
            'rewards': [],
            'losses': [],
            'win_rates': [],
            'ting_rates': []
        }
    
    def plot_training_progress(self):
        """绘制训练进度图"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 奖励曲线
        axes[0,0].plot(self.metrics['rewards'])
        axes[0,0].set_title('Training Rewards')
        axes[0,0].set_ylabel('Reward')
        
        # 损失曲线
        axes[0,1].plot(self.metrics['losses'])
        axes[0,1].set_title('Training Loss')
        axes[0,1].set_ylabel('Loss')
        
        # 胜率曲线
        axes[1,0].plot(self.metrics['win_rates'])
        axes[1,0].set_title('Win Rate')
        axes[1,0].set_ylabel('Win Rate')
        
        # 听牌率曲线
        axes[1,1].plot(self.metrics['ting_rates'])
        axes[1,1].set_title('Ting Rate')
        axes[1,1].set_ylabel('Ting Rate')
        
        plt.tight_layout()
        plt.savefig('training_progress.png')
        plt.close()