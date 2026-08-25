# verl/utils/data_flow_coordinator.py
import asyncio
import aiohttp
from typing import Dict, List, Optional
import logging
import json
from pathlib import Path
import time

logger = logging.getLogger(__name__)

class DataFlowCoordinator:
    """协调在线和离线组件之间的数据流。"""
    
    def __init__(self, 
                 gemini_url: str,
                 cache_dir: str = "./candidate_cache",
                 batch_size: int = 32):
        self.gemini_url = gemini_url.rstrip('/')
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.batch_size = batch_size
        self._session = None
        
    async def ensure_session(self):
        """确保aiohttp会话存在。"""
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=300)
            # 处理复杂的URL
            connector = aiohttp.TCPConnector(ssl=False)  # 如果需要SSL验证，改为True
            self._session = aiohttp.ClientSession(timeout=timeout, connector=connector)
            
    async def fetch_candidates(self, 
                              problems: List[Dict],
                              num_candidates: int = 5) -> Dict[str, List[str]]:
        """为一批问题获取候选响应。"""
        await self.ensure_session()
        
        results = {}
        
        # 分批处理
        for i in range(0, len(problems), self.batch_size):
            batch = problems[i:i + self.batch_size]
            
            # 首先尝试缓存
            cache_hits = 0
            for prob in batch:
                cache_key = self._get_cache_key(prob)
                cached = self._load_from_cache(cache_key)
                if cached:
                    results[prob['id']] = cached
                    cache_hits += 1
                    
            logger.info(f"缓存命中: {cache_hits}/{len(batch)}")
            
            # 从Gemini获取缺失的
            missing = [p for p in batch if p['id'] not in results]
            if missing:
                fetched = await self._fetch_from_gemini(missing, num_candidates)
                results.update(fetched)
                
        return results
        
    async def _fetch_from_gemini(self, 
                               problems: List[Dict], 
                               num_candidates: int) -> Dict[str, List[str]]:
        """从Gemini服务获取候选项。"""
        results = {}
        
        tasks = []
        for prob in problems:
            task = self._fetch_single_problem(prob, num_candidates)
            tasks.append(task)
            
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        for prob, resp in zip(problems, responses):
            if isinstance(resp, Exception):
                logger.error(f"获取 {prob['id']} 的候选项失败: {resp}")
                # 不提供默认候选项，直接跳过
                continue
            else:
                results[prob['id']] = resp
                # 缓存结果
                self._save_to_cache(self._get_cache_key(prob), resp)
                
        return results
        
    async def _fetch_single_problem(self, problem: Dict, num_candidates: int) -> List[str]:
        """为单个问题获取候选项。"""
        payload = {
            "problem": problem['text'],
            "dialogue_history": problem.get('history', []),
            "teacher_hint": problem.get('hint', ''),
            "num_candidates": num_candidates
        }
        
        try:
            async with self._session.post(
                f"{self.gemini_url}/generate_candidates",
                json=payload,
                headers={'Content-Type': 'application/json'}
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    candidates = data.get('candidates', [])
                    if not candidates:
                        raise ValueError("Gemini返回空候选列表")
                    return candidates
                else:
                    error_text = await resp.text()
                    raise ValueError(f"Gemini服务错误: {resp.status}, {error_text}")
                    
        except Exception as e:
            logger.error(f"调用Gemini时出错: {e}")
            raise  # 向上传播错误，不返回默认值
            
    def _get_cache_key(self, problem: Dict) -> str:
        """为问题生成缓存键。"""
        import hashlib
        content = f"{problem.get('text', '')}{problem.get('hint', '')}"
        return hashlib.md5(content.encode()).hexdigest()
        
    def _load_from_cache(self, key: str) -> Optional[List[str]]:
        """从缓存加载候选项。"""
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, 'r') as f:
                    data = json.load(f)
                    # 检查缓存是否最近（24小时内）
                    if time.time() - data['timestamp'] < 86400:
                        return data['candidates']
            except:
                pass
        return None
        
    def _save_to_cache(self, key: str, candidates: List[str]):
        """将候选项保存到缓存。"""
        cache_file = self.cache_dir / f"{key}.json"
        try:
            with open(cache_file, 'w') as f:
                json.dump({
                    'candidates': candidates,
                    'timestamp': time.time()
                }, f)
        except Exception as e:
            logger.error(f"保存缓存失败: {e}")
        
    async def cleanup(self):
        """清理资源。"""
        if self._session:
            await self._session.close()
