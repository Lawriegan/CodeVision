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

"""
Visual Probe evaluation module for CodeVision.

Supports multiple evaluation modes:
- VLM-based evaluation (GPT-4V, Qwen2.5-VL, etc.)
- LLMJudge evaluation
- Simple text matching

Compatible with visual_probe_easy, visual_probe_hard, and similar datasets.
"""

import os
import re
import time
import json
import uuid
import logging
import requests
import base64
import mimetypes
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from enum import Enum

logger = logging.getLogger(__name__)


# ============================================================================
# API Type Enum
# ============================================================================

class APIType(str, Enum):
    """Supported API types for VLM evaluation."""
    OPENAI = "openai"      # OpenAI-compatible API (includes GPT-4, GPT-5, local vLLM, SGLang, etc.)
    GEMINI3 = "gemini3"    # Google Gemini 3 API
    LOCAL = "local"        # Can use same config as OPENAI, but treated as alias for clarity
    
    @classmethod
    def from_string(cls, value: str) -> 'APIType':
        """Convert string to APIType, with fallback to OPENAI."""
        value = value.lower().strip()
        mapping = {
            'openai': cls.OPENAI,
            'oai': cls.OPENAI,          # oai is alias for openai
            'gemini3': cls.GEMINI3,
            'gemini': cls.GEMINI3,
            'local': cls.LOCAL,
        }
        return mapping.get(value, cls.OPENAI)


# ============================================================================
# Prompt Templates
# ============================================================================

SYSTEM_PROMPT = """You are an intelligent chatbot designed for evaluating the correctness of generative outputs for question-answer pairs.
Your task is to compare the predicted answer with the correct answer and determine if they match meaningfully. Here's how you can accomplish the task:
------
##INSTRUCTIONS:
- Focus on the meaningful match between the predicted answer and the correct answer.
- Consider synonyms or paraphrases as valid matches.
- Evaluate the correctness of the prediction compared to the answer."""

QUERY_PROMPT = """I will give you a question related to an image and the following text as inputs:

1. **Question Related to the Image**: {question}
2. **Ground Truth Answer**: {ground_truth}
3. **Model Predicted Answer**: {prediction}

Your task is to evaluate the model's predicted answer against the ground truth answer, based on the context provided by the question related to the image. Consider the following criteria for evaluation:
- **Relevance**: Does the predicted answer directly address the question posed, considering the information provided by the given question?
- **Accuracy**: Compare the predicted answer to the ground truth answer. You need to evaluate from the following two perspectives:
(1) If the ground truth answer is open-ended, consider whether the prediction accurately reflects the information given in the ground truth without introducing factual inaccuracies. If it does, the prediction should be considered correct.
(2) If the ground truth answer is a definitive answer, strictly compare the model's prediction to the actual answer. Pay attention to unit conversions such as length and angle, etc. As long as the results are consistent, the model's prediction should be deemed correct.
**Output Format**:
Your response should include an integer score indicating the correctness of the prediction: 1 for correct and 0 for incorrect. Note that 1 means the model's prediction strictly aligns with the ground truth, while 0 means it does not.
The format should be "Score: 0 or 1\""""


# ============================================================================
# VLM Client for Evaluation
# ============================================================================

class VLMEvalClient:
    """
    Client for interacting with VLM APIs (GPT-4V, Qwen2.5-VL, Gemini, etc.) for evaluation.
    
    Supports multiple backends:
    - OpenAI-compatible API (local vLLM, SGLang, etc.)
    - Remote OpenAI API (GPT-4, GPT-5, Gemini-2.5-pro via proxy)
    - Google Gemini 3 API (native format)
    """
    
    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout: int = 100,
        max_retries: int = 3,
        api_type: Union[str, APIType, None] = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        debug: bool = None,
        debug_dir: str = None,
    ):
        """
        Initialize the VLM evaluation client.
        
        Args:
            api_url: API endpoint URL. Falls back to LLM_JUDGE_BASE_URL env var.
            api_key: API key. Falls back to API_KEY env var.
            model_name: Model name. Falls back to LLM_JUDGE_MODEL_NAME env var.
            timeout: Request timeout in seconds.
            max_retries: Maximum number of retry attempts.
            api_type: API type - "openai", "oai", "gemini3", or "local". Falls back to LLM_JUDGE_API_TYPE env var.
            temperature: Temperature for generation.
            max_tokens: Maximum tokens to generate.
            debug: Enable debug mode to log requests/responses. Defaults to VLM_EVAL_DEBUG env var.
            debug_dir: Directory to save debug logs. Defaults to VLM_EVAL_DEBUG_DIR or /tmp/vlm_eval_debug.
        """
        # Parse API type from parameter or environment variable
        api_type_str = api_type or os.environ.get("LLM_JUDGE_API_TYPE", "openai")
        if isinstance(api_type_str, str):
            self.api_type = APIType.from_string(api_type_str)
        else:
            self.api_type = api_type_str
        
        # Handle LOCAL as alias for OPENAI
        if self.api_type == APIType.LOCAL:
            self.api_type = APIType.OPENAI
        
        # Read configuration from environment variables (set in runtime_env.yaml)
        self.api_url = api_url or os.environ.get("LLM_JUDGE_BASE_URL", "")
        self.api_key = api_key or os.environ.get("API_KEY", "")
        self.model_name = model_name or os.environ.get("LLM_JUDGE_MODEL_NAME", "")
        
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Debug mode configuration
        self.debug = debug if debug is not None else os.environ.get("VLM_EVAL_DEBUG", "").lower() in ("1", "true", "yes")
        self.debug_dir = debug_dir or os.environ.get("VLM_EVAL_DEBUG_DIR", "/tmp/vlm_eval_debug")
        if self.debug:
            os.makedirs(self.debug_dir, exist_ok=True)
            logger.info(f"VLMEvalClient debug mode enabled. Logs saved to: {self.debug_dir}")
        
        if not self.api_url:
            logger.warning("No API URL provided. VLMEvalClient will not be functional.")

    def _log_debug(self, request_data: Dict, response_data: Any = None, error: Optional[str] = None):
        """
        Log request/response to a file for debugging.
        
        Uses unique filenames (timestamp + UUID) to avoid multi-process write conflicts.
        
        Args:
            request_data: The request payload sent to the API.
            response_data: The response received (if any).
            error: Error message if the request failed.
        """
        if not self.debug:
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        unique_id = str(uuid.uuid4())[:8]
        filename = f"vlm_eval_{timestamp}_{unique_id}.json"
        filepath = os.path.join(self.debug_dir, filename)
        
        # For request data, truncate or simplify image data to avoid huge log files
        log_request = request_data.copy() if request_data else {}
        if "messages" in log_request:
            # Summarize image data in messages
            log_request["messages"] = self._summarize_messages_for_log(log_request["messages"])
        if "contents" in log_request:
            # Summarize image data in Gemini contents
            log_request["contents"] = self._summarize_contents_for_log(log_request["contents"])
        
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "api_type": str(self.api_type.value),
            "model": self.model_name,
            "api_url": self.api_url,
            "request": log_request,
            "response": response_data,
            "error": error,
            "success": error is None,
        }
        
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(log_entry, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"Failed to write debug log to {filepath}: {e}")

    def _summarize_messages_for_log(self, messages: List[Dict]) -> List[Dict]:
        """Summarize messages for logging, truncating base64 image data."""
        result = []
        for msg in messages:
            new_msg = msg.copy()
            if "content" in new_msg and isinstance(new_msg["content"], list):
                new_content = []
                for item in new_msg["content"]:
                    if item.get("type") == "image_url":
                        url = item.get("image_url", {}).get("url", "")
                        if url.startswith("data:"):
                            new_content.append({"type": "image_url", "image_url": {"url": "[BASE64_IMAGE_TRUNCATED]"}})
                        else:
                            new_content.append(item)
                    else:
                        new_content.append(item)
                new_msg["content"] = new_content
            result.append(new_msg)
        return result

    def _summarize_contents_for_log(self, contents: List[Dict]) -> List[Dict]:
        """Summarize Gemini contents for logging, truncating base64 image data."""
        result = []
        for content in contents:
            new_content = content.copy()
            if "parts" in new_content and isinstance(new_content["parts"], list):
                new_parts = []
                for part in new_content["parts"]:
                    if "inline_data" in part:
                        new_parts.append({"inline_data": {"mime_type": part["inline_data"].get("mime_type", ""), "data": "[BASE64_TRUNCATED]"}})
                    else:
                        new_parts.append(part)
                new_content["parts"] = new_parts
            result.append(new_content)
        return result

    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def _get_image_media_type(self, image_path: str) -> str:
        """Get MIME type from file extension."""
        ext = os.path.splitext(image_path)[1].lower()
        mime_types = {
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.png': 'image/png',
            '.gif': 'image/gif',
            '.webp': 'image/webp',
            '.bmp': 'image/bmp',
        }
        return mime_types.get(ext, 'image/jpeg')

    def _build_openai_messages(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[str]] = None,
    ) -> List[Dict]:
        """Build OpenAI-format messages."""
        messages = []
        
        if system_prompt:
            messages.append({
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            })

        user_content = []
        
        # Add images if provided
        if images:
            for img in images:
                if img.startswith("data:") or img.startswith("http"):
                    user_content.append({"type": "image_url", "image_url": {"url": img}})
                elif os.path.exists(img):
                    data_url = self._get_image_data_url(img)
                    user_content.append({"type": "image_url", "image_url": {"url": data_url}})
                else:
                    logger.warning(f"Image not found: {img}")
        
        user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})
        
        return messages

    def _build_gemini3_contents(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[str]] = None,
    ) -> List[Dict]:
        """Build Gemini 3 format contents."""
        contents = []
        
        # Gemini 3 system prompt as first user message
        if system_prompt:
            contents.append({
                "role": "user",
                "parts": [{"text": system_prompt}]
            })
            # Add empty model response to separate system from actual query
            contents.append({
                "role": "model", 
                "parts": [{"text": "I understand. I will follow these instructions."}]
            })
        
        parts = []
        
        # Add images
        if images:
            for img in images:
                if img.startswith("data:"):
                    # Parse data URL
                    mime_match = re.match(r'data:([^;]+);base64,(.+)', img)
                    if mime_match:
                        parts.append({
                            "inline_data": {
                                "mime_type": mime_match.group(1),
                                "data": mime_match.group(2)
                            }
                        })
                elif os.path.exists(img):
                    image_base64 = self._encode_image(img)
                    media_type = self._get_image_media_type(img)
                    parts.append({
                        "inline_data": {
                            "mime_type": media_type,
                            "data": image_base64
                        }
                    })
                elif img.startswith("http"):
                    # For URLs, try to download and encode
                    try:
                        resp = requests.get(img, timeout=30)
                        resp.raise_for_status()
                        data = base64.b64encode(resp.content).decode("utf-8")
                        content_type = resp.headers.get("content-type", "image/jpeg")
                        parts.append({
                            "inline_data": {
                                "mime_type": content_type,
                                "data": data
                            }
                        })
                    except Exception as e:
                        logger.warning(f"Failed to download image {img}: {e}")
        
        parts.append({"text": prompt})
        contents.append({"role": "user", "parts": parts})
        
        return contents

    def _query_openai(
        self,
        messages: List[Dict],
    ) -> str:
        """Query OpenAI-compatible API."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        url = self.api_url if "/chat/completions" in self.api_url else f"{self.api_url}/chat/completions"
        
        response = requests.post(
            url,
            json=data,
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()
        
        return response.json()["choices"][0]["message"]["content"]

    def _query_gemini3(
        self,
        contents: List[Dict],
    ) -> str:
        """Query Gemini 3 API."""
        payload = {
            "model": self.model_name,
            "stream": False,
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": self.max_tokens,
                "temperature": self.temperature,
            }
        }
        
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        response = requests.post(
            self.api_url,
            headers=headers,
            json=payload,
            timeout=self.timeout
        )
        response.raise_for_status()
        
        resp_json = response.json()
        
        # Extract response text from Gemini 3 format
        if "candidates" in resp_json and len(resp_json["candidates"]) > 0:
            candidate = resp_json["candidates"][0]
            if "content" in candidate and "parts" in candidate["content"]:
                parts = candidate["content"]["parts"]
                if len(parts) > 0 and "text" in parts[0]:
                    return parts[0]["text"]
        
        raise ValueError(f"Unexpected Gemini 3 response format: {resp_json}")

    def query(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[str]] = None,
    ) -> str:
        """
        Query the VLM with a prompt and optional images.
        
        Args:
            prompt: The user prompt to send.
            system_prompt: Optional system prompt.
            images: List of image paths or URLs.
            
        Returns:
            The model's response text, or empty string on failure.
        """
        if not self.api_url:
            logger.error("API URL not configured")
            return ""

        for attempt in range(self.max_retries):
            try:
                if self.api_type == APIType.GEMINI3:
                    contents = self._build_gemini3_contents(prompt, system_prompt, images)
                    request_data = {"contents": contents, "prompt": prompt, "system_prompt": system_prompt, "images": images}
                    content = self._query_gemini3(contents)
                else:
                    messages = self._build_openai_messages(prompt, system_prompt, images)
                    request_data = {"messages": messages, "prompt": prompt, "system_prompt": system_prompt, "images": images}
                    content = self._query_openai(messages)
                
                # Validate response contains expected score format
                if "1" not in content and "0" not in content:
                    error_msg = f"No '0' nor '1' in the response: {content}"
                    self._log_debug(request_data, {"content": content}, error=error_msg)
                    raise ValueError(error_msg)

                # Log successful request
                self._log_debug(request_data, {"content": content})
                return content

            except Exception as e:
                logger.warning(f"Request attempt {attempt + 1}/{self.max_retries} failed: {e}")
                # Log failed attempt (if request_data not set yet, create minimal one)
                if 'request_data' not in locals():
                    request_data = {"prompt": prompt, "system_prompt": system_prompt, "images": images}
                self._log_debug(request_data, None, error=f"Attempt {attempt + 1}: {str(e)}")
                if attempt < self.max_retries - 1:
                    time.sleep(1 + attempt)  # Progressive backoff

        logger.warning(f"Failed after {self.max_retries} attempts")
        return ""

    def _get_image_data_url(self, image_path: str) -> str:
        """Convert local image to data URL."""
        mime_type = self._get_image_media_type(image_path)
        data = self._encode_image(image_path)
        return f"data:{mime_type};base64,{data}"


# ============================================================================
# Format Validation Functions
# ============================================================================

def is_valid_direct_answer(response: str, pattern: str = r'^<think>.*</think>.*<answer>.*</answer>$') -> bool:
    """
    Validate direct answer format: <think>...</think><answer>...</answer>
    
    Rules:
    1. Match overall structure
    2. Exactly one <think>...</think> and <answer>...</answer>
    3. No <tool_call> tags allowed
    """
    if not re.match(pattern, response, re.DOTALL):
        return False
    if response.count('<think>') != 1 or response.count('</think>') != 1:
        return False
    if response.count('<answer>') != 1 or response.count('</answer>') != 1:
        return False
    if '<tool_call>' in response or '</tool_call>' in response:
        return False
    return True


def is_valid_direct_answer_grounding(response: str, pattern: str = r'^<think>.*</think>.*<answer>.*</answer>$') -> bool:
    """
    Validate direct answer format for grounding tasks.
    Same as is_valid_direct_answer but disallows <grounding> tags.
    """
    if not re.match(pattern, response, re.DOTALL):
        return False
    if response.count('<think>') != 1 or response.count('</think>') != 1:
        return False
    if response.count('<answer>') != 1 or response.count('</answer>') != 1:
        return False
    if '<grounding>' in response or '</grounding>' in response:
        return False
    return True


def is_valid_tool_call(response: str, pattern: str = r'^<think>.*</think>.*<tool_call>.*</tool_call>$') -> bool:
    """
    Validate tool call format: <think>...</think><tool_call>...</tool_call>
    
    Rules:
    1. Match overall structure
    2. Exactly one <think>...</think>
    3. Exactly one <tool_call>...</tool_call>
    4. No <answer> tags allowed
    """
    if not re.match(pattern, response, re.DOTALL):
        return False
    if response.count('<think>') != 1 or response.count('</think>') != 1:
        return False
    if response.count('<tool_call>') != 1 or response.count('</tool_call>') != 1:
        return False
    if '<answer>' in response or '</answer>' in response:
        return False
    return True


def is_valid_tool_call_grounding(response: str, pattern: str = r'^<think>.*</think>.*<grounding>.*</grounding>$') -> bool:
    """
    Validate grounding format: <think>...</think><grounding>...</grounding>
    """
    if not re.match(pattern, response, re.DOTALL):
        return False
    if response.count('<think>') != 1 or response.count('</think>') != 1:
        return False
    if response.count('<grounding>') != 1 or response.count('</grounding>') != 1:
        return False
    if '<answer>' in response or '</answer>' in response:
        return False
    return True


# ============================================================================
# Reward Functions
# ============================================================================

def format_reward(
    predict_str_list: List[str],
    extra_info: Optional[Dict[str, Any]] = None,
    use_grounding: bool = False,
) -> Tuple[float, int]:
    """
    Check if the model's response follows the required formats.
    
    Supported formats:
    - Single turn: <think>...</think><answer>...</answer>
    - Multi-turn: <think>...</think><tool_call>...</tool_call> (intermediate)
                  <think>...</think><answer>...</answer> (final)
    
    Args:
        predict_str_list: List of model responses (one per turn).
        extra_info: Optional extra information.
        use_grounding: If True, use <grounding> instead of <tool_call>.
        
    Returns:
        Tuple of (format_score, tool_call_count)
    """
    conv_rounds = len(predict_str_list)
    format_score, tool_call_count = 0.0, 0

    # Pattern definitions
    direct_answer_format = r'^<think>.*</think>.*<answer>.*</answer>$'
    
    if use_grounding:
        step_tool_call_format = r'^<think>.*</think>.*<grounding>.*</grounding>$'
        tool_call_pattern = re.compile(r'<grounding>(.*?)</grounding>', re.DOTALL)
        is_valid_answer_fn = is_valid_direct_answer_grounding
        is_valid_tool_fn = is_valid_tool_call_grounding
    else:
        step_tool_call_format = r'^<think>.*</think>.*<tool_call>.*</tool_call>$'
        tool_call_pattern = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)
        is_valid_answer_fn = is_valid_direct_answer
        is_valid_tool_fn = is_valid_tool_call

    # Single turn
    if conv_rounds == 1:
        response = predict_str_list[0].strip()
        tool_call_contents = tool_call_pattern.findall(response)
        if len(tool_call_contents) > 0:
            tool_call_count += 1
        if is_valid_answer_fn(response, direct_answer_format):
            format_score = 1.0

    # Multi-turn
    else:
        tool_call_match_flag = True
        for response in predict_str_list[:-1]:
            response = response.strip()
            tool_call_contents = tool_call_pattern.findall(response)
            if len(tool_call_contents) > 0:
                tool_call_count += 1
            if not is_valid_tool_fn(response, step_tool_call_format):
                tool_call_match_flag = False
                break
        
        final_answer_match_flag = is_valid_answer_fn(predict_str_list[-1].strip(), direct_answer_format)
        if tool_call_match_flag and final_answer_match_flag:
            format_score = 1.0

    return format_score, tool_call_count


def extract_answer_from_response(
    response: str,
    mode: str = "split",
) -> Optional[str]:
    """
    Extract the answer content from model response.
    
    Args:
        response: The full model response.
        mode: Extraction mode:
            - "split": Use string split (lenient)
            - "strict": Use regex, return None if no match
            - "strict_v2": Use regex with end anchor
            
    Returns:
        Extracted answer string, or None if extraction fails.
    """
    if mode == "split":
        return response.split("<answer>")[-1].split("</answer>")[0].strip()
    elif mode == "strict":
        match = re.search(r'<answer>(.*?)</answer>', response, re.DOTALL)
        return match.group(1).strip() if match else None
    elif mode == "strict_v2":
        match = re.search(r'<answer>(.*?)</answer>$', response, re.DOTALL)
        return match.group(1).strip() if match else None
    else:
        raise ValueError(f"Unknown extraction mode: {mode}")


def acc_reward_vlm(
    question: str,
    predict_str_list: List[str],
    ground_truth: str,
    client: Optional[VLMEvalClient] = None,
    extract_answer: bool = False,
    extract_mode: str = "split",
    api_type: Union[str, APIType] = "openai",
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Union[float, Dict[str, Any]]:
    """
    Compute accuracy reward using VLM-based evaluation.
    
    Args:
        question: The original question.
        predict_str_list: List of model responses.
        ground_truth: The ground truth answer.
        client: VLMEvalClient instance. If None, creates one with given params.
        extract_answer: Whether to extract answer from <answer> tags.
        extract_mode: Extraction mode for extract_answer.
        api_type: API type - "openai", "oai", "gemini3", or "local".
        api_url: API endpoint URL (optional, uses env/defaults if not set).
        api_key: API key (optional, uses env/defaults if not set).
        model_name: Model name (optional, uses defaults if not set).
        
    Returns:
        Accuracy score (0.0 or 1.0), or dict with error info on failure.
    """
    original_predict_str = ' '.join(predict_str_list)
    
    if extract_answer:
        extracted = extract_answer_from_response(original_predict_str, mode=extract_mode)
        if extracted is None:
            return 0.0
        original_predict_str = extracted

    prompt = QUERY_PROMPT.format(
        question=question,
        ground_truth=ground_truth,
        prediction=original_predict_str,
    )
    
    # Create client if not provided
    if client is None:
        client = VLMEvalClient(
            api_url=api_url,
            api_key=api_key,
            model_name=model_name,
            api_type=api_type,
        )
    
    response = client.query(prompt=prompt, system_prompt=SYSTEM_PROMPT)
    
    if not response:
        return {"is_filter": True, "info": "error with VLM evaluation"}
    
    return 1.0 if '1' in response else 0.0


def acc_reward_llmjudge(
    question: str,
    predict_str_list: List[str],
    ground_truth: str,
    extract_answer: bool = False,
    extract_mode: str = "split",
    api_type: Union[str, APIType] = "openai",
    api_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> float:
    """
    Compute accuracy reward using LLMJudge (text-only).
    
    Args:
        question: The original question.
        predict_str_list: List of model responses.
        ground_truth: The ground truth answer.
        extract_answer: Whether to extract answer from tags.
        extract_mode: Extraction mode.
        api_type: API type - "openai", "oai", "gemini3", or "local".
        api_url: API endpoint URL (optional).
        api_key: API key (optional).
        model_name: Model name (optional).
    
    Returns:
        Accuracy score (0.0 or 1.0).
    """
    from .llmjudge import LLMJudgeClient
    
    base_url = api_url or os.environ.get("LLM_JUDGE_BASE_URL", "")
    model = model_name or os.environ.get("LLM_JUDGE_MODEL_NAME")
    key = api_key or os.environ.get("API_KEY", "")
    
    if not base_url:
        logger.warning("LLM_JUDGE_BASE_URL not set, falling back to simple matching")
        return acc_reward_simple(predict_str_list, ground_truth, extract_answer, extract_mode)
    
    client = LLMJudgeClient(
        base_url=base_url, 
        model_name=model,
        api_key=key,
        api_type=api_type,
    )
    
    original_predict_str = ' '.join(predict_str_list)
    if extract_answer:
        extracted = extract_answer_from_response(original_predict_str, mode=extract_mode)
        if extracted is None:
            return 0.0
        original_predict_str = extracted
    
    score, _ = client.verify(
        answer=original_predict_str,
        ground_truth=ground_truth,
        question=question,
        task="general",
    )
    return score


def acc_reward_simple(
    predict_str_list: List[str],
    ground_truth: str,
    extract_answer: bool = True,
    extract_mode: str = "split",
) -> float:
    """
    Simple text matching accuracy reward.
    
    Performs case-insensitive comparison after normalization.
    """
    original_predict_str = ' '.join(predict_str_list)
    
    if extract_answer:
        extracted = extract_answer_from_response(original_predict_str, mode=extract_mode)
        if extracted is None:
            return 0.0
        original_predict_str = extracted
    
    # Normalize: lowercase, strip, remove extra whitespace
    pred_normalized = ' '.join(original_predict_str.lower().strip().split())
    gt_normalized = ' '.join(ground_truth.lower().strip().split())
    
    if pred_normalized == gt_normalized:
        return 1.0
    
    # Check if ground truth is contained in prediction (for short answers)
    if len(gt_normalized) > 0 and gt_normalized in pred_normalized:
        return 1.0
    
    return 0.0


# ============================================================================
# Main Compute Score Function
# ============================================================================

def compute_score(
    solution_str: str,
    ground_truth: str,
    question: str = "",
    extra_info: Optional[Dict[str, Any]] = None,
) -> Union[float, Dict[str, Any]]:
    """
    Compute the overall score for Visual Probe evaluation.
    
    This is the main entry point, compatible with CodeVision's reward scoring interface.
    
    Args:
        solution_str: The model's full response (may be multi-turn concatenated).
        ground_truth: The ground truth answer.
        question: The original question (optional for backward compatibility).
        extra_info: Optional configuration dict with keys:
            - acc_reward_weight: Weight for accuracy reward (default: 1.0)
            - format_reward_weight: Weight for format reward (default: 0.0)
            - tool_call_penalty: Penalty factor per tool call (default: 0.1)
            - use_tool_reward_weight: Bonus for using tools (default: 0.0)
            - gpt_extract_answer: Whether to extract answer from tags (default: True)
            - extract_answer_tags: Extraction mode (default: "split")
            - use_grounding: Whether to expect <grounding> tags (default: False)
            - eval_mode: "vlm", "llmjudge", or "simple" (default: "llmjudge")
            - api_type: API type - "openai", "oai", "gemini3", "local" (default: "openai")
            - api_url: API endpoint URL (optional)
            - api_key: API key (optional)
            - model_name: Model name for evaluation (optional)
            
    Returns:
        Score as float, or dict with score components.
    """
    extra_info = extra_info or {}
    
    # Configuration
    acc_reward_weight = extra_info.get("acc_reward_weight", 1.0)
    format_reward_weight = extra_info.get("format_reward_weight", 0.0)
    tool_call_penalty = extra_info.get("tool_call_penalty", 0.1)
    use_tool_reward_weight = extra_info.get("use_tool_reward_weight", 0.0)
    extract_answer = extra_info.get("gpt_extract_answer", True)
    extract_mode = extra_info.get("extract_answer_tags", "split")
    use_grounding = extra_info.get("use_grounding", False)
    eval_mode = extra_info.get("eval_mode", "llmjudge")
    
    # API configuration
    api_type = extra_info.get("api_type", "openai")
    api_url = extra_info.get("api_url")
    api_key = extra_info.get("api_key")
    model_name = extra_info.get("model_name")
    
    # Parse multi-turn responses if concatenated
    # Try to split by common turn delimiters
    if isinstance(solution_str, str):
        # Try to detect multi-turn format
        if '</answer>' in solution_str and solution_str.count('<think>') > 1:
            # Split by answer tags for multi-turn
            turns = re.split(r'(?<=</answer>)\s*(?=<think>)', solution_str)
            predict_str_list = [t.strip() for t in turns if t.strip()]
        else:
            predict_str_list = [solution_str]
    elif isinstance(solution_str, list):
        predict_str_list = solution_str
    else:
        predict_str_list = [str(solution_str)]
    
    # Compute format reward
    fmt_score, tool_call_count = format_reward(
        predict_str_list,
        extra_info=extra_info,
        use_grounding=use_grounding,
    )
    
    # Compute accuracy reward based on eval_mode
    if eval_mode == "vlm":
        acc = acc_reward_vlm(
            question=question,
            predict_str_list=predict_str_list,
            ground_truth=ground_truth,
            extract_answer=extract_answer,
            extract_mode=extract_mode,
            api_type=api_type,
            api_url=api_url,
            api_key=api_key,
            model_name=model_name,
        )
    elif eval_mode == "llmjudge":
        acc = acc_reward_llmjudge(
            question=question,
            predict_str_list=predict_str_list,
            ground_truth=ground_truth,
            extract_answer=extract_answer,
            extract_mode=extract_mode,
            api_type=api_type,
            api_url=api_url,
            api_key=api_key,
            model_name=model_name,
        )
    else:  # simple
        acc = acc_reward_simple(
            predict_str_list=predict_str_list,
            ground_truth=ground_truth,
            extract_answer=extract_answer,
            extract_mode=extract_mode,
        )
    
    # Handle error cases
    if isinstance(acc, dict):
        return acc
    
    # Compute final score
    acc_score = acc_reward_weight * acc
    format_score = format_reward_weight * fmt_score
    tool_penalty_factor = (1 - tool_call_penalty) if tool_call_count > 0 else 1.0
    tool_reward = use_tool_reward_weight if tool_call_count > 0 else 0.0
    
    total_score = tool_penalty_factor * acc_score + format_score + tool_reward
    
    # Return detailed dict for analysis
    return {
        "score": total_score,
        "acc": acc,
        "acc_score": acc_score,
        "format_score": format_score,
        "tool_call_count": tool_call_count,
    }


# ============================================================================
# Simple Interface for default_compute_score
# ============================================================================

def compute_score_simple(
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Simplified compute_score that returns just a float.
    
    For compatibility with default_compute_score interface.
    """
    result = compute_score(
        solution_str=solution_str,
        ground_truth=ground_truth,
        question=extra_info.get("question", "") if extra_info else "",
        extra_info=extra_info,
    )
    
    if isinstance(result, dict):
        if "is_filter" in result:
            return 0.0
        return result.get("score", result.get("acc", 0.0))
    return float(result)


# ============================================================================
# Test Entry Point
# ============================================================================

if __name__ == "__main__":
    """
    Simple test to verify Visual Probe evaluation with different backends.
    
    Usage:
        python -m verl.utils.reward_score.visual_probe
        
    Or with custom options:
        API_TYPE=oai python -m verl.utils.reward_score.visual_probe
        API_TYPE=gemini3 python -m verl.utils.reward_score.visual_probe --eval-mode vlm
    """
    import argparse
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    parser = argparse.ArgumentParser(description="Test Visual Probe evaluation")
    parser.add_argument(
        "--api-type", 
        type=str, 
        default=os.environ.get("API_TYPE", "gemini3"),
        choices=["openai", "oai", "gemini3", "local"],
        help="API type to test"
    )
    parser.add_argument(
        "--eval-mode",
        type=str,
        default="vlm",
        choices=["vlm", "llmjudge", "simple"],
        help="Evaluation mode"
    )
    parser.add_argument("--api-url", type=str, default=None, help="Override API URL")
    parser.add_argument("--model", type=str, default=None, help="Override model name")
    parser.add_argument("--api-key", type=str, default=None, help="Override API key")
    args = parser.parse_args()
    
    print("=" * 60)
    print(f"Testing Visual Probe Evaluation")
    print(f"  API Type: {args.api_type}")
    print(f"  Eval Mode: {args.eval_mode}")
    print("=" * 60)
    
    # Test data with proper format
    test_cases = [
        {
            "question": "What is 2 + 2?",
            "solution": "<think>Let me calculate 2 + 2. It equals 4.</think><answer>4</answer>",
            "ground_truth": "4",
            "description": "Simple math - correct answer",
        },
        {
            "question": "What is the capital of France?",
            "solution": "<think>The capital of France is Paris.</think><answer>Paris</answer>",
            "ground_truth": "Paris",
            "description": "Geography - correct answer",
        },
        {
            "question": "What is 10 * 5?",
            "solution": "<think>10 times 5 is 45.</think><answer>45</answer>",
            "ground_truth": "50",
            "description": "Math - wrong answer",
        },
        {
            "question": "What color is the sky?",
            "solution": "The sky is blue",  # Missing format tags
            "ground_truth": "blue",
            "description": "Invalid format (no tags)",
        },
    ]
    
    extra_info = {
        "api_type": args.api_type,
        "eval_mode": args.eval_mode,
        "api_url": args.api_url,
        "api_key": args.api_key,
        "model_name": args.model,
        "gpt_extract_answer": True,
        "format_reward_weight": 0.1,  # Enable format checking
    }
    
    print("\n--- Testing VLMEvalClient Initialization ---")
    try:
        client = VLMEvalClient(
            api_url=args.api_url,
            api_key=args.api_key,
            model_name=args.model,
            api_type=args.api_type,
        )
        print(f"VLMEvalClient initialized successfully!")
        print(f"  - API Type: {client.api_type}")
        print(f"  - API URL: {client.api_url}")
        print(f"  - Model: {client.model_name}")
    except Exception as e:
        print(f"Failed to initialize VLMEvalClient: {e}")
    
    print("\n--- Testing compute_score ---")
    for i, tc in enumerate(test_cases, 1):
        print(f"\nTest {i}: {tc['description']}")
        print(f"  Question: {tc['question']}")
        print(f"  Solution: {tc['solution'][:50]}..." if len(tc['solution']) > 50 else f"  Solution: {tc['solution']}")
        print(f"  Ground Truth: {tc['ground_truth']}")
        
        try:
            result = compute_score(
                solution_str=tc["solution"],
                ground_truth=tc["ground_truth"],
                question=tc["question"],
                extra_info=extra_info,
            )
            
            if isinstance(result, dict):
                print(f"  Result:")
                print(f"    - Total Score: {result.get('score', 'N/A')}")
                print(f"    - Accuracy: {result.get('acc', 'N/A')}")
                print(f"    - Format Score: {result.get('format_score', 'N/A')}")
                print(f"    - Tool Calls: {result.get('tool_call_count', 0)}")
            else:
                print(f"  Result: {result}")
                
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)
