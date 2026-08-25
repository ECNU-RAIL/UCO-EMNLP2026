# test_client.py - 在不联网GPU环境运行
import asyncio
import aiohttp
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TestClient:
    def __init__(self, server_url: str):
        self.server_url = server_url
        self.session = None
        
    async def ensure_session(self):
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession()
    
    async def test_connection(self):
        """测试基本连接"""
        await self.ensure_session()
        
        try:
            # 1. 测试健康检查
            logger.info("Testing health endpoint...")
            async with self.session.get(f"{self.server_url}/health") as response:
                if response.status == 200:
                    data = await response.json()
                    logger.info(f"✓ Health check passed: {data}")
                else:
                    logger.error(f"✗ Health check failed: {response.status}")
                    return False
            
            # 2. 测试POST请求
            logger.info("\nTesting POST endpoint...")
            test_data = {
                "message": "Hello from GPU environment!",
                "count": 5
            }
            
            async with self.session.post(
                f"{self.server_url}/test",
                json=test_data
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    logger.info(f"✓ POST test passed: {data}")
                else:
                    logger.error(f"✗ POST test failed: {response.status}")
                    return False
            
            # 3. 测试多个并发请求
            logger.info("\nTesting concurrent requests...")
            tasks = []
            for i in range(5):
                task = self.send_test_request(f"Concurrent request {i}", i)
                tasks.append(task)
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            success_count = sum(1 for r in results if not isinstance(r, Exception))
            logger.info(f"✓ Concurrent test: {success_count}/5 requests succeeded")
            
            # 4. 测试超时处理
            logger.info("\nTesting timeout handling...")
            try:
                async with self.session.post(
                    f"{self.server_url}/test",
                    json={"message": "Timeout test", "count": 1},
                    timeout=aiohttp.ClientTimeout(total=0.1)  # 100ms超时
                ) as response:
                    await response.json()
            except asyncio.TimeoutError:
                logger.info("✓ Timeout handling works correctly")
            
            return True
            
        except Exception as e:
            logger.error(f"Connection test failed: {e}")
            return False
        finally:
            if self.session:
                await self.session.close()
    
    async def send_test_request(self, message: str, count: int):
        """发送单个测试请求"""
        await self.ensure_session()
        
        async with self.session.post(
            f"{self.server_url}/test",
            json={"message": message, "count": count}
        ) as response:
            return await response.json()
    
    async def test_gemini_service(self):
        """测试Gemini服务"""
        await self.ensure_session()
        
        try:
            logger.info("\nTesting Gemini service...")
            
            # 准备测试数据
            test_request = {
                "problem": "Solve x + 2 = 5",
                "dialogue_history": [
                    {"role": "user", "content": "How do I solve this equation?"},
                    {"role": "assistant", "content": "I need to isolate x."}
                ],
                "teacher_hint": "Try subtracting 2 from both sides",
                "num_candidates": 3
            }
            
            logger.info("Sending request to Gemini service...")
            start_time = time.time()
            
            async with self.session.post(
                f"{self.server_url}/generate_candidates",
                json=test_request,
                timeout=aiohttp.ClientTimeout(total=None)  # 无超时限制
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    elapsed = time.time() - start_time
                    logger.info(f"✓ Gemini service test passed in {elapsed:.2f}s")
                    logger.info(f"  Candidates: {data['candidates']}")
                    logger.info(f"  Retry count: {data['retry_count']}")
                    return True
                else:
                    logger.error(f"✗ Gemini service test failed: {response.status}")
                    return False
                    
        except Exception as e:
            logger.error(f"Gemini service test failed: {e}")
            return False
        finally:
            if self.session:
                await self.session.close()

async def main():
    # 修改为你的联网服务器地址
    SERVER_URL = "https://nat-notebook-inspire.sii.edu.cn/ws-6e6ba362-e98e-45b2-9c5a-311998e93d65/project-b795c114-135a-40db-b3d0-19b60f25237b/user-d0623b35-4fec-4894-b928-4d02b41e8306/vscode/b1c261c4-127d-4496-8b7f-a1ca6daf4134/ad8b82b3-f48a-40d0-baed-14ec650dfeda/proxy/8889/"  # 测试服务器
    GEMINI_URL = "https://nat-notebook-inspire.sii.edu.cn/ws-6e6ba362-e98e-45b2-9c5a-311998e93d65/project-b795c114-135a-40db-b3d0-19b60f25237b/user-d0623b35-4fec-4894-b928-4d02b41e8306/vscode/b1c261c4-127d-4496-8b7f-a1ca6daf4134/ad8b82b3-f48a-40d0-baed-14ec650dfeda/proxy/8888/"  # Gemini服务
    
    # 1. 测试基本通信
    logger.info("=== Testing Basic Communication ===")
    test_client = TestClient(SERVER_URL)
    if await test_client.test_connection():
        logger.info("✓ Basic communication test PASSED\n")
    else:
        logger.error("✗ Basic communication test FAILED\n")
    
    # 2. 测试Gemini服务
    logger.info("=== Testing Gemini Service ===")
    gemini_client = TestClient(GEMINI_URL)
    if await gemini_client.test_gemini_service():
        logger.info("✓ Gemini service test PASSED\n")
    else:
        logger.error("✗ Gemini service test FAILED\n")

if __name__ == "__main__":
    asyncio.run(main())
