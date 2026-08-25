# verl/utils/training_monitor.py
import json
import time
from pathlib import Path
import numpy as np
from typing import Dict

class TrainingMonitor:
    """监控训练进度和系统健康状况。"""
    
    def __init__(self, log_dir: str = "./training_logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.metrics = {
            'rewards': [],
            'turn_counts': [],
            'success_rates': [],
            'gemini_latencies': [],
            'student_latencies': []
        }
        
    def log_episode(self, episode_data: Dict):
        """记录训练episode的数据。"""
        self.metrics['rewards'].append(episode_data.get('reward', 0))
        self.metrics['turn_counts'].append(episode_data.get('turns', 0))
        self.metrics['success_rates'].append(episode_data.get('success', 0))
        
        # 保存到文件
        timestamp = int(time.time())
        with open(self.log_dir / f"episode_{timestamp}_{len(self.metrics['rewards'])}.json", 'w') as f:
            json.dump(episode_data, f, indent=2)
            
    def get_summary(self) -> Dict:
        """获取训练摘要统计。"""
        if not self.metrics['rewards']:
            return {}
            
        return {
            'total_episodes': len(self.metrics['rewards']),
            'avg_reward': np.mean(self.metrics['rewards']),
            'avg_turns': np.mean(self.metrics['turn_counts']),
            'success_rate': np.mean(self.metrics['success_rates']),
            'last_10_avg_reward': np.mean(self.metrics['rewards'][-10:]) if len(self.metrics['rewards']) >= 10 else np.mean(self.metrics['rewards'])
        }
