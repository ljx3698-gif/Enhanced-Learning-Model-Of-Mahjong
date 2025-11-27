import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

from agent import PPOAgent
from environment import MahjongEnv
from trainer import PPOTrainer

class ParallelTrainer:
    def __init__(self, num_processes=4):
        self.num_processes = min(num_processes, mp.cpu_count())
        
    def parallel_training(self, num_episodes):
        """并行训练"""
        episodes_per_process = num_episodes // self.num_processes
        
        with ProcessPoolExecutor(max_workers=self.num_processes) as executor:
            futures = [
                executor.submit(self._train_process, episodes_per_process)
                for _ in range(self.num_processes)
            ]
            
            results = [future.result() for future in futures]
        
        # 合并结果
        return self._merge_results(results)
    
    def _train_process(self, num_episodes):
        """单个训练进程"""
        env = MahjongEnv()
        agent = PPOAgent()
        trainer = PPOTrainer(env, agent)
        return trainer.train(num_episodes)