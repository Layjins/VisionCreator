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
from typing import Any, List, Optional, Tuple, Union
from uuid import uuid4
from PIL import Image

import aiohttp

from verl.tools.base_tool import BaseTool
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse
from verl.utils.rollout_trace import rollout_trace_op
from verl.tools.download import download_image_to_pil
logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class SandboxImage2ImageTool(BaseTool):
    """Image to Image tool that calls external image2image server API.
    
    This tool provides image-to-image editing functionality 
    by calling an external image2image API server.
    
    Methods:
        get_openai_tool_schema: Return the tool schema in OpenAI format
        create: Create a tool instance for a trajectory
        execute: Execute the image2image tool by calling server API
        calc_reward: Calculate the reward with respect to tool state
        release: Release the tool instance
    """

    def __init__(self, config: dict, tool_schema: OpenAIFunctionToolSchema = None):
        """Initialize SandboxImage2ImageTool with configuration and schema.
        
        Args:
            config: Configuration dictionary containing tool settings
            tool_schema: OpenAI function tool schema definition

        Config options:
            - default_mode: Default processing mode (default: "consistency")
            - default_size: Default image size (default: "1024x1024")
        """
        super().__init__(config, tool_schema)
        self._instance_dict = {}
        
        # Get server configuration from environment
        server_host = os.environ.get("I2I_SERVER_HOST", os.environ.get("SERVER_HOST", "127.0.0.1"))
        server_port = os.environ.get("I2I_SERVER_PORT", "9033")
        if not server_host:
            raise ValueError(f"SERVER_HOST({server_host}) is not set")
        self.image2image_endpoint = os.environ.get(
            "I2I_SERVER_URL", f"http://{server_host}:{server_port}/image2image"
        )
        
        # Tool configuration
        self.default_mode = config.get("default_mode", "consistency")
        self.default_size = config.get("default_size", "1024x1024")
        
        # API configuration
        self.api_url = os.environ.get("IMAGE2IMAGE_API_BASE_URL", "test")
        self.api_key = os.environ.get("IMAGE2IMAGE_API_KEY", "test") 
        self.model = os.environ.get("IMAGE2IMAGE_MODEL", "qwen-image-edit")

        if not self.api_url or not self.api_key:
            raise ValueError("Image2Image API configuration not complete")
        # image2image_endpoint is always set above, so no need to check again

        logger.info(f"Initialized SandboxImage2ImageTool with server: {self.image2image_endpoint}")

    def get_openai_tool_schema(self) -> OpenAIFunctionToolSchema:
        """Return the OpenAI tool schema."""
        if self.tool_schema:
            return self.tool_schema
        
        return OpenAIFunctionToolSchema(
            type="function",
            function={
                "name": "image_to_image",
                "description": "Professional image editing tool - supports single image editing and multi-image consistency generation. Suitable for image modification, style conversion, content generation, etc. Supports edit/consistency dual modes. Only outputs processed images, does not generate actual videos or other formats.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "Text instruction for image editing, describing the desired modification effect or generated content. Recommended length: 10-500 characters, clear and specific description, including key visual elements, style, color requirements, etc."
                        },
                        "img_url": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Input image URL list. For edit mode: provide a list with a single image URL string. For consistency mode: provide a list of multiple image URL strings for reference image consistency generation. Supports http/https links."
                        },
                        "mode": {
                            "type": "string",
                            "description": f"Processing mode identifier (default: {self.default_mode}). 'edit': single image editing mode, suitable for image modification, content adjustment, etc. 'consistency': multi-image consistency generation mode, suitable for keyframe generation, style unification, etc.",
                            "enum": ["edit", "consistency"],
                            "default": self.default_mode
                        }
                    },
                    "required": ["prompt", "img_url"]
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
        """Execute the image2image tool by calling server API.
        
        Args:
            instance_id: The instance ID of the tool
            parameters: Tool parameters containing prompt, img_url and optional settings
            kwargs: Additional arguments

        Returns: tool_response, tool_reward_score, tool_metrics
            tool_response: The response of the tool (processed image URL or error message).
            tool_reward_score: The step reward score of the tool.
            tool_metrics: The metrics of the tool.
        """
        prompt = parameters.get("prompt")
        img_url = parameters.get("img_url")
        
        if not prompt or not isinstance(prompt, str):
            error_msg = "Error: 'prompt' is missing, empty, or not a string in parameters."
            logger.error(f"[SandboxImage2ImageTool] {error_msg} Received parameters: {parameters}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_parameters"}

        if not img_url:
            error_msg = "Error: 'img_url' is missing in parameters."
            logger.error(f"[SandboxImage2ImageTool] {error_msg} Received parameters: {parameters}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_parameters"}

        # Get optional parameters
        mode = parameters.get("mode", self.default_mode)        
        # Validate mode parameter
        if mode not in ["edit", "consistency"]:
            error_msg = "Error: 'mode' parameter must be 'edit' or 'consistency'."
            logger.error(f"[SandboxImage2ImageTool] {error_msg}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_mode"}
        
        # Validate img_url type - must always be a list
        if not isinstance(img_url, list):
            error_msg = "Error: 'img_url' must be a list of strings."
            logger.error(f"[SandboxImage2ImageTool] {error_msg} Received img_url type: {type(img_url)}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_img_url_type"}
        
        if not all(isinstance(url, str) for url in img_url):
            error_msg = "Error: All items in 'img_url' list must be strings."
            logger.error(f"[SandboxImage2ImageTool] {error_msg}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_img_url_items"}
        
        # Validate img_url length based on mode
        if mode == "edit" and len(img_url) != 1:
            error_msg = "Error: For 'edit' mode, 'img_url' must contain exactly one image URL."
            logger.error(f"[SandboxImage2ImageTool] {error_msg} Received {len(img_url)} URLs")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_img_url_length"}
        
        if mode == "consistency" and len(img_url) < 1:
            error_msg = "Error: For 'consistency' mode, 'img_url' must contain at least one image URL."
            logger.error(f"[SandboxImage2ImageTool] {error_msg}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_img_url_length"}
        
        try:
            # 构建请求payload
            payload = {
                "prompt": prompt,
                "img_url": img_url,
                "mode": mode,
                # "api_url": self.api_url,
                # "api_key": self.api_key,
                # "model": self.model
            }

            # Prepare headers
            headers = {"Content-Type": "application/json"}

            logger.info(f"[SandboxImage2ImageTool] Processing image with mode: {mode}, prompt: {prompt[:100]}...")

            # 调用服务器API
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.image2image_endpoint,
                    json=payload,
                    headers=headers,
                ) as response:
                    
                    if response.status != 200:
                        error_msg = f"Server returned status {response.status}, fail to call {self.image2image_endpoint}, parms {payload}"
                        logger.error(f"[SandboxImage2ImageTool] {error_msg}")
                        return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "server_error", "status": response.status}

                    try:
                        result = await response.json()
                    except (aiohttp.ContentTypeError, json.JSONDecodeError) as e:
                        error_msg = f"Invalid JSON response from server: {str(e)}, fail to use {self.image2image_endpoint}"
                        logger.error(f"[SandboxImage2ImageTool] {error_msg}")
                        return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "invalid_json_response"}
            
            # 检查服务器响应
            if result.get("code") != 0:
                error_msg = result.get("msg", "Unknown server error") + f", fail to use {self.image2image_endpoint}, params {payload}"
                logger.error(f"[SandboxImage2ImageTool] Server error: {error_msg}")
                return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "server_processing_error"}

            # 获取结果
            content = result.get("content", [])
            if not content or not isinstance(content, list) or len(content) == 0:
                error_msg = f"No valid content in server response, fail to use {self.image2image_endpoint}"
                logger.error(f"[SandboxImage2ImageTool] {error_msg}")
                return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "empty_content"}
            
            # 提取图片URL
            image_result = content[0]
            image_url = image_result.get("value", "")
            image_format = image_result.get("format", "url")
            image_suffix = image_result.get("suffix", "png")
            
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
                "mode": mode,
                "image_format": image_format,
                "image_suffix": image_suffix,
                "image_size": pil_image.size if pil_image else None,
            }

            # 存储结果到实例字典
            self._instance_dict[instance_id]["response"] = image_url
            self._instance_dict[instance_id]["metrics"] = metrics

            logger.info(f"[SandboxImage2ImageTool] Successfully processed image with mode: {mode}, url:{image_url}")

            if pil_image is None:
                return ToolResponse(text=image_url), 0.0, metrics
            # 增加图片响应
            return ToolResponse(text=image_url, image=[pil_image]), 0.0, metrics

        except asyncio.TimeoutError:
            error_msg = f"Request to image2image server timed out, fail to use {self.image2image_endpoint}"
            logger.error(f"[SandboxImage2ImageTool] {error_msg}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "timeout"}

        except aiohttp.ClientError as e:
            error_msg = f"Failed to connect to image2image server: {str(e)}, fail to use {self.image2image_endpoint}"
            logger.error(f"[SandboxImage2ImageTool] {error_msg}")
            return ToolResponse(text=json.dumps({"error": error_msg})), 0.0, {"error": "connection_error"}

        except Exception as e:
            error_msg = f"Image2image execution failed: {str(e)}, fail to use {self.image2image_endpoint}"
            logger.error(f"[SandboxImage2ImageTool] Unexpected error: {error_msg}")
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
            # Give reward based on successful image processing
            if response and (response.startswith("http") or response.startswith("data:image")):  # Valid image URL or base64
                return 1.0
            elif response:
                return 0.5
        return 0.0

    async def release(self, instance_id: str, **kwargs) -> None:
        if instance_id in self._instance_dict:
            del self._instance_dict[instance_id]
        else:
            logger.warning(f"[SandboxImage2ImageTool] Attempted to release non-existent instance: {instance_id}")