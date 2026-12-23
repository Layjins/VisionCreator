#!/usr/bin/env python
# coding=utf-8
# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import logging
import os
from io import BytesIO
from typing import Optional

import aiohttp
from PIL import Image

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


async def download_image_to_pil(image_url: str, timeout: int = 10, max_retries: int = 3) -> Optional[Image.Image]:
    """Download image from URL and convert to PIL Image.
    
    Args:
        image_url: The URL of the image to download
        timeout: Request timeout in seconds (default: 10)
        max_retries: Maximum number of retry attempts (default: 3)
        
    Returns:
        PIL Image object if successful, None if failed
    """
    if not image_url or not isinstance(image_url, str):
        logger.error(f"[download_image_to_pil] Invalid image URL: {image_url}")
        return None
    
    for attempt in range(max_retries):
        try:
            logger.info(f"[download_image_to_pil] Downloading image from: {image_url} (attempt {attempt + 1}/{max_retries})")
            proxy = os.getenv("IMAGE_PROXY") or os.getenv("HTTPS_PROXY") or os.getenv("HTTP_PROXY") or None

            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
                async with session.get(image_url, proxy=proxy) as response:
                    if response.status != 200:
                        logger.error(f"[download_image_to_pil] Failed to download image, status: {response.status}")
                        if attempt < max_retries - 1:
                            continue
                        return None
                    
                    # Check content type
                    content_type = response.headers.get('content-type', '').lower()
                    if not content_type.startswith('image/'):
                        logger.warning(f"[download_image_to_pil] Unexpected content type: {content_type}")
                    
                    # Read image data
                    image_data = await response.read()
                    
                    if not image_data:
                        logger.error("[download_image_to_pil] Empty image data received")
                        if attempt < max_retries - 1:
                            continue
                        return None
                    
                    # Convert to PIL Image
                    image_stream = BytesIO(image_data)
                    pil_image = Image.open(image_stream)
                    
                    # Ensure image is loaded
                    pil_image.load()
                    logger.info(f"[download_image_to_pil] Successfully downloaded and converted image, size: {pil_image.size}, mode: {pil_image.mode}")
                    return pil_image
            
        except asyncio.TimeoutError:
            logger.error(f"[download_image_to_pil] Timeout downloading image from: {image_url} (attempt {attempt + 1}/{max_retries})")
            if attempt < max_retries - 1:
                continue
            return None
            
        except aiohttp.ClientError as e:
            logger.error(f"[download_image_to_pil] Network error downloading image: {str(e)} (attempt {attempt + 1}/{max_retries})")
            if attempt < max_retries - 1:
                continue
            return None
            
        except Exception as e:
            logger.error(f"[download_image_to_pil] Error processing image: {str(e)} (attempt {attempt + 1}/{max_retries})")
            if attempt < max_retries - 1:
                continue
            return None
    
    return None


def download_image_to_pil_sync(image_url: str, timeout: int = 10, max_retries: int = 3) -> Optional[Image.Image]:
    """Synchronous wrapper for download_image_to_pil.
    
    Args:
        image_url: The URL of the image to download
        timeout: Request timeout in seconds (default: 10)
        max_retries: Maximum number of retry attempts (default: 3)
        
    Returns:
        PIL Image object if successful, None if failed
    """
    try:
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(download_image_to_pil(image_url, timeout, max_retries))
    except RuntimeError:
        # If no event loop is running, create a new one
        return asyncio.run(download_image_to_pil(image_url, timeout, max_retries))


async def main():
    """测试函数：测试图片下载功能，包括重试机制和超时处理"""
    # 设置日志级别为INFO以便查看详细信息
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    
    print("=" * 80)
    print("测试1: 下载有效的图片URL")
    print("=" * 80)
    # 测试有效的图片URL
    valid_url = "https://example.com/sample.png"
    image = await download_image_to_pil(valid_url, timeout=10, max_retries=3)
    if image:
        print(f"✓ 成功下载图片，尺寸: {image.size}, 模式: {image.mode}")
    else:
        print("✗ 下载失败")
    
    print("=" * 80)


if __name__ == "__main__":
    # 运行测试
    asyncio.run(main())
