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
import json
import logging
import os
from typing import Any, Optional, Tuple
from uuid import uuid4
from PIL import Image   

import aiohttp

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.utils.rollout_trace import rollout_trace_op
from verl.tools.download import download_image_to_pil
logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class SandboxText2ImageTool(BaseTool):
    """Text to Image tool that calls external text2image server API.
    
    This tool provides text-to-image generation functionality 
    by calling an external text2image API server.
    
    Methods:
        get_openai_tool_schema: Return the tool schema in OpenAI format
        create: Create a tool instance for a trajectory
        execute: Execute the text2image tool by calling server API
        calc_reward: Calculate the reward with respect to tool state
        release: Release the tool instance
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema = None):
        """Initialize SandboxText2ImageTool with configuration and schema.
        
        Args:
            config: Configuration dictionary containing tool settings
            tool_schema: OpenAI function tool schema definition

        Config options:
            - default_size: Default image size (default: "1024x1024")
        """
        super().__init__(config, tool_schema)
        self._instance_dict = {}
        
        # Get server configuration from environment
        server_host = os.environ.get("T2I_SERVER_HOST", os.environ.get("SERVER_HOST", "127.0.0.1"))
        server_port = os.environ.get("T2I_SERVER_PORT", "9022")
        if not server_host:
            raise ValueError(f"SERVER_HOST({server_host}) is not set")
        self.text2image_endpoint = os.environ.get(
            "T2I_SERVER_URL", f"http://{server_host}:{server_port}/text2image"
        )
        
        # Tool configuration
        self.default_size = config.get("default_size", "1024x1024")
        
        # API configuration
        self.api_url = os.environ.get("TEXT2IMAGE_API_BASE_URL", "test")
        self.api_key = os.environ.get("TEXT2IMAGE_API_KEY", "test") 
        self.model = os.environ.get("TEXT2IMAGE_MODEL", "dall-e-3")

        if not self.api_url or not self.api_key:
            raise ValueError("Text2Image API configuration not complete")
        # text2image_endpoint is always set above, so no need to check again

        logger.info(f"Initialized SandboxText2ImageTool with server: {self.text2image_endpoint}")

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        """Return the OpenAI tool schema."""
        if self.tool_schema:
            return self.tool_schema
        
        return OpenAIFunctionToolSchema(
            type="function",
            function={
                "name": "text_to_image",
                "description": "Generate an image from a text prompt using AI. Returns the URL of the generated image.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "The text prompt describing the image you want to generate. Be detailed and specific for better results."
                        },
                        "size": {
                            "type": "string",
                            "description": f"Size of the generated image (default: {self.default_size})",
                            "enum": ["1024x1024"],
                            "default": self.default_size
                        }
                    },
                    "required": ["prompt"]
                }
            }
        )

    async def create(self, instance_id: Optional[str] = None,sssp: Optional[str] = None, **kwargs) -> Tuple[str, ToolResponse]:
        """Create a tool instance for a trajectory.
        
        Args:
            instance_id: The instance ID of the tool
            
        Returns:
            Tuple of (instance_id, ToolResponse)
        """
        if instance_id is None:
            instance_id = str(uuid4())
        self._instance_dict[instance_id] = {}
        return instance_id, ToolResponse()

    @rollout_trace_op
    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> Tuple[ToolResponse, float, dict]:
        """Execute the text2image tool by calling server API.
        
        Args:
            instance_id: The instance ID of the tool
            parameters: Tool parameters containing prompt and optional settings
            kwargs: Additional arguments

        Returns: tool_response, tool_reward_score, tool_metrics
            tool_response: The response of the tool (image URL or error message).
            tool_reward_score: The step reward score of the tool.
            tool_metrics: The metrics of the tool.
        """
        prompt = parameters.get("prompt")
        if not prompt or not isinstance(prompt, str):
            error_msg = "Error: 'prompt' is missing, empty, or not a string in parameters."
            logger.error(f"[SandboxText2ImageTool] {error_msg} Received parameters: {parameters}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_parameters"}

        # Get optional parameters
        size = parameters.get("size", self.default_size)
        
        try:
            # 构建请求payload
            payload = {
                "prompt": prompt,
                "size": size,
                "api_url": self.api_url,
                "api_key": self.api_key,
                "model": self.model
            }

            # Prepare headers
            headers = {"Content-Type": "application/json"}

            logger.info(f"[SandboxText2ImageTool] Generating image with prompt: {prompt[:100]}...")

            # 调用服务器API
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.text2image_endpoint,
                    json=payload,
                    headers=headers,
                ) as response:
                    
                    if response.status != 200:
                        error_msg = f"Server returned status {response.status}, fail to call {self.text2image_endpoint}, parms {payload}"
                        logger.error(f"[SandboxText2ImageTool] {error_msg}")
                        return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "server_error", "status": response.status}

                    try:
                        result = await response.json()
                    except (aiohttp.ContentTypeError, json.JSONDecodeError) as e:
                        error_msg = f"Invalid JSON response from server: {str(e)}, fail to use {self.text2image_endpoint}"
                        logger.error(f"[SandboxText2ImageTool] {error_msg}")
                        return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_json_response"}
            
            # 检查服务器响应
            if not result.get("success", False):
                error_msg = result.get("error_message", "Unknown server error") + f", fail to use {self.text2image_endpoint}"
                logger.error(f"[SandboxText2ImageTool] Server error: {error_msg}")
                return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "server_processing_error"}

            # 获取结果
            image_url = result.get("image_url", "")
            processing_time = result.get("processing_time", 0)
            

            # 下载图片并转换为PIL Image
            pil_image = None
            if image_url:
                try:
                    logger.info(f"[SandboxText2ImageTool] Downloading image from: {image_url}")
                    pil_image = await download_image_to_pil(image_url)
                    if pil_image:
                        logger.info(f"[SandboxText2ImageTool] Successfully downloaded image, size: {pil_image.size}, mode: {pil_image.mode}")
                        
                        # 压缩图片，保持长宽比不变，长边不超过224
                        max_size = 224
                        width, height = pil_image.size
                        if max(width, height) > max_size:
                            if width > height:
                                new_width = max_size
                                new_height = int(height * max_size / width)
                            else:
                                new_height = max_size
                                new_width = int(width * max_size / height)
                            pil_image = pil_image.resize((new_width, new_height), resample=Image.LANCZOS)
                            logger.info(f"[SandboxText2ImageTool] Resized image from ({width}, {height}) to ({new_width}, {new_height})")
                    else:
                        logger.warning(f"[SandboxText2ImageTool] Failed to download image from: {image_url}")
                except Exception as e:
                    logger.error(f"[SandboxText2ImageTool] Error downloading image: {str(e)}")
            
            # 准备返回的metrics
            metrics = {
                "prompt_length": len(prompt),
                "size": size,
                "processing_time": processing_time,
                 "image_size": pil_image.size if pil_image else None,
            }

            # 存储结果到实例字典
            self._instance_dict[instance_id]["response"] = image_url
            self._instance_dict[instance_id]["metrics"] = metrics

            logger.info(f"[SandboxText2ImageTool] Successfully generated image in {processing_time:.2f}s url:{image_url}")
            if pil_image is None:
                return ToolResponse(text=image_url), 0.0, metrics
            # 增加图片响应
            return ToolResponse(text=image_url, image=[pil_image]), 0.0, metrics

        except asyncio.TimeoutError:
            error_msg = f"Request to text2image server timed out, fail to use {self.text2image_endpoint}"
            logger.error(f"[SandboxText2ImageTool] {error_msg}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "timeout"}

        except aiohttp.ClientError as e:
            error_msg = f"Failed to connect to text2image server: {str(e)}, fail to use {self.text2image_endpoint}"
            logger.error(f"[SandboxText2ImageTool] {error_msg}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "connection_error"}

        except Exception as e:
            error_msg = f"Text2image execution failed: {str(e)}, fail to use {self.text2image_endpoint}"
            logger.error(f"[SandboxText2ImageTool] Unexpected error: {error_msg}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "unexpected_error"}

    async def calc_reward(self, instance_id: str, **kwargs) -> float:
        """Calculate the reward with respect to tool state.
        
        Args:
            instance_id: The instance ID of the tool
            
        Returns:
            The reward score
        """
        # Simple reward calculation based on successful execution
        if instance_id in self._instance_dict and "response" in self._instance_dict[instance_id]:
            response = self._instance_dict[instance_id]["response"]
            # Give reward based on successful image generation
            if response and response.startswith("http"):  # Valid image URL
                return 1.0
            elif response:
                return 0.5
        return 0.0

    async def release(self, instance_id: str, **kwargs) -> None:
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]
        else:
            logger.warning(f"[SandboxText2ImageTool] Attempted to release non-existent instance: {instance_id}")
