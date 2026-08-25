import asyncio
import aiohttp
from typing import List, Dict, Any, Tuple
import numpy as np
import logging

logger = logging.getLogger(__name__)

class SharedStudentService:
    """共享的学生模型服务，避免每个worker都加载模型"""
    
    def __init__(self, service_url: str = "http://localhost:30000"):
        self.service_url = service_url
        self.session = None
        
    async def initialize(self):
        """初始化HTTP会话"""
        if self.session is None:
            self.session = aiohttp.ClientSession()
            
    async def close(self):
        """关闭HTTP会话"""
        if self.session:
            await self.session.close()
            
    async def get_log_probs_batch(self, 
                                  prompts: List[str], 
                                  responses: List[str],
                                  batch_size: int = 16) -> List[float]:
        """批量计算学生模型对响应的对数概率"""
        if not self.session:
            await self.initialize()
            
        all_log_probs = []
        
        # 分批处理
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i+batch_size]
            batch_responses = responses[i:i+batch_size]
            
            # 构建请求
            requests = []
            for prompt, response in zip(batch_prompts, batch_responses):
                # 构建对话格式
                messages = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response}
                ]
                
                requests.append({
                    "messages": messages,
                    "sampling_params": {
                        "temperature": 0.0,
                        "max_tokens": 1,
                        "logprobs": 1,
                        "prompt_logprobs": 1,
                        "echo": True
                    }
                })
            
            # 发送批量请求
            try:
                async with self.session.post(
                    f"{self.service_url}/v1/completions/batch",
                    json={"requests": requests},
                    timeout=aiohttp.ClientTimeout(total=60)
                ) as resp:
                    if resp.status == 200:
                        results = await resp.json()
                        
                        # 提取log probs
                        for result in results['responses']:
                            # 计算响应部分的平均log prob
                            if 'prompt_logprobs' in result:
                                response_logprobs = result['prompt_logprobs']
                                # 只取响应部分的logprobs
                                avg_logprob = np.mean([lp for lp in response_logprobs if lp is not None])
                            else:
                                avg_logprob = -10.0  # 默认值
                                
                            all_log_probs.append(avg_logprob)
                    else:
                        logger.error(f"Student service error: {resp.status}")
                        all_log_probs.extend([-10.0] * len(batch_prompts))
                        
            except Exception as e:
                logger.error(f"Error calling student service: {e}")
                all_log_probs.extend([-10.0] * len(batch_prompts))
                
        return all_log_probs
