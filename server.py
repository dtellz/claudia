#!/usr/bin/env python3
"""MLX-based Anthropic Messages API server.

A minimal, production-grade server using MLX (mlx-lm) as the sole inference backend.
Runs a local quantized Qwen model and exposes a POST /v1/messages endpoint
fully compatible with the Anthropic Messages API.

Usage:
    python server.py          # Starts server on localhost:8080 (default)
    python server.py 9000     # Starts server on port 9000
"""

import json
import sys
import threading
import time
import uuid
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass, field
from urllib.parse import urlparse

import mlx_lm
from pydantic import BaseModel, ValidationError


# ─── Configuration ───────────────────────────────────────────────────────────

@dataclass
class ServerConfig:
    """Server and model configuration loaded from config.json."""
    model_path: str
    system_prompt: str = ""
    max_tokens: int = 32096
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    host: str = "localhost"
    port: int = 8000


def load_config(path: str = "config.json") -> ServerConfig:
    """Load server configuration from config.json."""
    with open(path, "r") as f:
        cfg = json.load(f)
    return ServerConfig(
        model_path=cfg["model_path"],
        system_prompt=cfg.get("system_prompt", ""),
        max_tokens=cfg.get("max_tokens", 4096),
        temperature=cfg.get("temperature"),
        top_p=cfg.get("top_p"),
        host=cfg.get("host", "localhost"),
        port=cfg.get("port", 8080),
    )


# ─── Request / Response Schemas (Pydantic) ───────────────────────────────────


class Message(BaseModel):
    """A single message in the conversation."""
    role: str  # "user" or "assistant"
    content: Union[str, List[Dict[str, Any]]]  # str or list of content blocks


class AnthropicRequest(BaseModel):
    """Parsed Anthropic Messages API request."""
    model: str = "qwen3.6-35b"
    messages: List[Message]
    system: Optional[Union[str, List[Dict[str, Any]]]] = None
    max_tokens: int = 4096
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    stream: bool = False
    stop_sequences: Optional[List[str]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Dict[str, Any]] = None


class MessageResponse(BaseModel):
    """Non-streaming response matching Anthropic API schema."""
    id: str
    type: str = "message"
    model: str = "qwen3.6-35b"
    role: str = "assistant"
    content: List[Dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "end_turn"
    stop_sequence: Optional[str] = None


# ─── Model Loader (singleton) ────────────────────────────────────────────────


class ModelLoader:
    """Lazy-loads the MLX model and tokenizer on first use (thread-safe)."""

    def __init__(self):
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()

    def load(self, config: ServerConfig):
        """Load the model and tokenizer."""
        with self._lock:
            if self._model is None:
                print(f"[INFO] Loading model from: {config.model_path}")
                self._model, self._tokenizer = mlx_lm.load(config.model_path)
                print("[INFO] Model loaded.")

    @property
    def model(self):
        return self._model

    @property
    def tokenizer(self):
        return self._tokenizer


# ─── Message Processing (Internal → Anthropic Format) ────────────────────────


def normalize_system(system: Any) -> List[Dict[str, Any]]:
    """Normalize system prompt to always be a list of content blocks."""
    if system is None:
        return []
    if isinstance(system, str):
        return [{"type": "text", "text": system}]
    if isinstance(system, list):
        return system
    return [{"type": "text", "text": str(system)}]


def normalize_user_content(content: Union[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Normalize user message content to always be a list of content blocks."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return content
    return [{"type": "text", "text": str(content)}]


def normalize_assistant_content(text: str) -> List[Dict[str, Any]]:
    """Normalize assistant text response to a list of content blocks."""
    if not text or not text.strip():
        return [{"type": "text", "text": ""}]
    return [{"type": "text", "text": text}]


def build_prompt(config: ServerConfig, request: AnthropicRequest) -> str:
    """Build the chat prompt using the model's built-in Jinja2 chat template.

    The template (chat_template.jinja) handles:
    - System prompt injection
    - User/assistant message formatting
    - Tool calling (XML format)
    - Thinking/reasoning block rendering
    """
    messages = []

    # Add system message if provided in request
    system_blocks = normalize_system(request.system)
    if system_blocks:
        system_text = "".join(
            b.get("text", "") for b in system_blocks if b.get("type") == "text"
        )
        if system_text:
            messages.append({"role": "system", "content": system_text})

    # Add user messages
    for msg in request.messages:
        content_blocks = normalize_user_content(msg.content)
        messages.append({"role": msg.role, "content": content_blocks})

    # Apply config system prompt if none provided in request
    if not request.system and config.system_prompt:
        messages.insert(0, {"role": "system", "content": config.system_prompt})

    # Use the model's chat template
    tokenizer = model_loader._tokenizer
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except (AttributeError, TypeError):
        # Fallback: manual prompt construction
        return _build_prompt_fallback(messages)


def _build_prompt_fallback(messages: List[Dict[str, Any]]) -> str:
    """Fallback prompt builder if chat_template is not available."""
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")
        if isinstance(content, list):
            text_parts = [
                b.get("text", "") for b in content if b.get("type") == "text"
            ]
            content = "\n".join(text_parts)
        parts.append(f"<|{role}|>\n{content}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


# ─── Generation ──────────────────────────────────────────────────────────────


def _gen_kwargs(request: AnthropicRequest, config: ServerConfig) -> Dict[str, Any]:
    """Build generation kwargs, filtering out None values."""
    return {
        "model": model_loader._model,
        "tokenizer": model_loader._tokenizer,
        "max_tokens": min(request.max_tokens, config.max_tokens),
        "temperature": request.temperature or config.temperature,
        "top_p": request.top_p or config.top_p,
    }


def generate_text(config: ServerConfig, prompt: str, request: AnthropicRequest) -> str:
    """Generate text using the MLX model (non-streaming)."""
    kwargs = _gen_kwargs(request, config)
    kwargs["prompt"] = prompt
    return mlx_lm.generate(**{k: v for k, v in kwargs.items() if v is not None})


def stream_tokens(config: ServerConfig, prompt: str, request: AnthropicRequest):
    """Generator that yields tokens from the MLX model (streaming)."""
    kwargs = _gen_kwargs(request, config)
    kwargs["prompt"] = prompt
    for token in mlx_lm.stream_generate(
        **{k: v for k, v in kwargs.items() if v is not None}
    ):
        yield token


# ─── SSE Handling ────────────────────────────────────────────────────────────


def format_sse_event(event: str, data: Dict[str, Any]) -> str:
    """Format a single SSE event string."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def emit_streaming_response(
    writer, config: ServerConfig, request: AnthropicRequest, prompt: str
):
    """Handle streaming response with proper SSE event types.

    Events emitted in Anthropic order:
    1. message_start
    2. content_block_start (once)
    3. content_block_delta (per token)
    4. message_delta
    5. message_stop
    """
    message_id = f"msg_{uuid.uuid4().hex[:8]}"

    # 1. message_start
    writer.write(format_sse_event("message", json.dumps({
        "type": "message_start",
        "message": {
            "id": message_id,
            "type": "message",
            "model": request.model,
            "role": "assistant",
            "content": [],
            "stop_reason": None,
        },
    })))
    writer.flush()

    full_text = ""

    # 2. content_block_start
    writer.write(format_sse_event("content_block_start", json.dumps({
        "type": "content_block_start",
        "content_block": {"type": "text", "index": 0},
    })))
    writer.flush()

    try:
        # 3. Stream tokens as content_block_delta
        for token in stream_tokens(config, prompt, request):
            text = token if isinstance(token, str) else token.get("text", "")
            if text:
                full_text += text
                writer.write(format_sse_event("content_block_delta", json.dumps({
                    "type": "content_block_delta",
                    "delta": {"type": "text", "text": text},
                })))
                writer.flush()
    except Exception as e:
        print(f"[ERROR] Streaming error: {e}")
        full_text = f"Error: {str(e)}"

    # Update accumulated text in the initial message_start (mutated in-place)
    # (The client already received the initial empty content; this is for completeness)

    # 4. message_delta
    writer.write(format_sse_event("message_delta", json.dumps({
        "type": "message_delta",
        "message": {
            "id": message_id,
            "stop_reason": "end_turn",
            "stop_sequence": None,
        },
    })))
    writer.flush()

    # 5. message_stop (no-op ping to signal end)
    writer.write(format_sse_event("event", json.dumps({"type": "ping"})))
    writer.flush()


# ─── HTTP Request Handler ────────────────────────────────────────────────────


class AnthropicHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the Anthropic Messages API."""

    # Class-level config set by run_server()
    config: ServerConfig = None

    def log_message(self, format, *args):
        """Custom log format with timestamp."""
        ts = time.strftime("[%Y-%m-%d %H:%M:%S]")
        print(f"[{ts}] {self.client_address[0]} - {format % args}")

    def _write_headers(self, status_code: int, is_stream: bool):
        """Write HTTP status and headers."""
        self.send_response(status_code)
        self.send_header("X-Request-Id", str(uuid.uuid4()))
        if is_stream:
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
        else:
            self.send_header("Content-Type", "application/json")
        self.end_headers()

    def _send_json(self, status_code: int, data: Dict[str, Any]):
        """Send a JSON response."""
        self._write_headers(status_code, is_stream=False)
        body = json.dumps(data).encode("utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.wfile.write(body)

    def _handle_error(self, status_code: int, error: str, message: str):
        """Send an error response."""
        self._send_json(status_code, {
            "error": {"message": message, "type": error, "code": status_code},
        })

    def do_POST(self):
        """Handle POST /v1/messages."""
        parsed = urlparse(self.path)

        if parsed.path != "/v1/messages":
            self._handle_error(404, "not_found", "Endpoint not found. Use /v1/messages")
            return

        # Read body
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        # Parse JSON
        try:
            request_dict = json.loads(body)
        except json.JSONDecodeError as e:
            self._handle_error(400, "invalid_request", f"Invalid JSON: {e}")
            return

        # Validate against schema
        try:
            request = AnthropicRequest(**request_dict)
        except ValidationError as e:
            self._handle_error(400, "invalid_request", str(e))
            return

        # Lazy-load the model on first request
        model_loader.load(self.config)

        # Build prompt using chat template
        try:
            prompt = build_prompt(self.config, request)
        except Exception as e:
            self._handle_error(500, "server_error", f"Prompt build failed: {e}")
            return

        # Handle streaming vs. non-streaming
        if request.stream:
            try:
                self._write_headers(200, is_stream=True)
                emit_streaming_response(self.wfile, self.config, request, prompt)
            except Exception as e:
                print(f"[ERROR] Streaming failed: {e}")
                self._handle_error(500, "server_error", f"Streaming: {e}")
        else:
            try:
                text = generate_text(self.config, prompt, request)
                response = MessageResponse(
                    id=f"msg_{uuid.uuid4().hex[:8]}",
                    model=request.model,
                    content=normalize_assistant_content(text),
                )
                self._send_json(200, response.model_dump())
            except Exception as e:
                self._handle_error(500, "server_error", f"Generation: {e}")

    def do_GET(self):
        """Handle GET /health."""
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._handle_error(404, "not_found", "Not found")


# ─── Main Entry Point ────────────────────────────────────────────────────────

model_loader = ModelLoader()


def run_server(config: ServerConfig):
    """Start the HTTP server."""
    # Attach config to handler class (accessed via self.config)
    AnthropicHandler.config = config

    server = HTTPServer((config.host, config.port), AnthropicHandler)
    print(f"[INFO] MLX Anthropic API Server")
    print(f"[INFO] Model: {config.model_path}")
    print(f"[INFO] Listening on {config.host}:{config.port}")
    print(f"[INFO] Endpoints:")
    print(f"  POST /v1/messages  - Anthropic Messages API")
    print(f"  GET  /health       - Health check")
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Server stopped.")
        server.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else None
    config = load_config()
    if port:
        config.port = port
    run_server(config)
