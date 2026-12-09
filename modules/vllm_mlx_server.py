import atexit
import json
import pprint
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

from modules import shared
from modules.logging_colors import logger

# MacPorts versioned launcher name (preferred) with a generic fallback
VLLM_MLX_LAUNCHER_DEFAULT = "vllm-mlx-3.14"


class VLLMMLXServer:
    def __init__(self, model_path):
        """
        Initialize and start a vllm-mlx server for MLX models.

        model_path: local directory path or HuggingFace repo ID.
        """
        self.model_path = str(model_path)
        self.port = self._find_available_port()
        self.process = None
        self.session = requests.Session()
        self.model_name = None          # populated from /v1/models after startup
        self._tokenizer = None          # lazy-loaded HF tokenizer for encode/decode
        self.last_prompt_token_count = 0
        self.last_completion_token_count = 0
        # vllm-mlx uses --max-kv-size for context; default to 32768 (server default)
        self.n_ctx = shared.args.ctx_size if shared.args.ctx_size > 0 else 32768

        self._start_server()

    # -------------------------------------------------------------------------
    # Subprocess management
    # -------------------------------------------------------------------------

    def _get_launcher(self):
        """Resolve the vllm-mlx executable path."""
        override = getattr(shared.args, 'vllm_mlx_path', None)
        if override:
            return override

        for candidate in [VLLM_MLX_LAUNCHER_DEFAULT, "vllm-mlx"]:
            path = shutil.which(candidate)
            if path:
                return path

        raise RuntimeError(
            "vllm-mlx launcher not found. Install py-vllm-mlx via MacPorts "
            "(port install py314-vllm-mlx) or set --vllm-mlx-path to the "
            "launcher path."
        )

    def _find_available_port(self):
        """Find an available port, preferring api_port + 5."""
        preferred = shared.args.api_port + 5
        if self._is_port_available(preferred):
            return preferred

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('', 0))
            return s.getsockname()[1]

    def _is_port_available(self, port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(('', port))
                return True
            except OSError:
                return False

    def _start_server(self):
        """Build the vllm-mlx command and start the subprocess."""
        launcher = self._get_launcher()

        cmd = [
            launcher, "serve", self.model_path,
            "--port", str(self.port),
            "--host", "127.0.0.1",
        ]

        # --- Phase 1: core flags ---

        # Context size: --max-kv-size controls per-sequence KV budget
        if shared.args.ctx_size > 0:
            cmd += ["--max-kv-size", str(shared.args.ctx_size)]
            self.n_ctx = shared.args.ctx_size

        # Concurrency: --continuous-batching enables multi-user batching;
        # --max-num-seqs limits concurrent sequences
        if shared.args.parallel > 1:
            cmd += [
                "--continuous-batching",
                "--max-num-seqs", str(shared.args.parallel),
            ]

        # Trust remote code (shared with Transformers loader)
        if getattr(shared.args, 'trust_remote_code', False):
            cmd.append("--trust-remote-code")

        # KV cache quantization (map from llama.cpp-style cache_type)
        cache_type = getattr(shared.args, 'cache_type', 'fp16')
        if cache_type == 'q8_0':
            cmd += ["--kv-cache-quantization", "--kv-cache-quantization-bits", "8"]
        elif cache_type == 'q4_0':
            cmd += ["--kv-cache-quantization", "--kv-cache-quantization-bits", "4"]

        # --- Phase 2: Tier A — KV cache optimizations ---

        # Prefix cache (server default is on; only emit when disabled)
        vllm_prefix_cache = getattr(shared.args, 'vllm_prefix_cache', True)
        if not vllm_prefix_cache:
            cmd.append("--disable-prefix-cache")

        vllm_prefix_cache_size = getattr(shared.args, 'vllm_prefix_cache_size', 0)
        if vllm_prefix_cache_size and vllm_prefix_cache_size > 0:
            cmd += ["--prefix-cache-size", str(vllm_prefix_cache_size)]

        # Paged cache
        if getattr(shared.args, 'vllm_use_paged_cache', False):
            cmd.append("--use-paged-cache")
            block_size = getattr(shared.args, 'vllm_paged_cache_block_size', 64)
            if block_size and block_size != 64:
                cmd += ["--paged-cache-block-size", str(block_size)]

        # GPU memory utilization (default 0.9; only emit when changed)
        gpu_util = getattr(shared.args, 'vllm_gpu_memory_utilization', 0.9)
        if gpu_util is not None and abs(gpu_util - 0.9) > 1e-6:
            cmd += ["--gpu-memory-utilization", str(gpu_util)]

        # SSD tiered cache
        ssd_dir = getattr(shared.args, 'vllm_ssd_cache_dir', None)
        if ssd_dir and ssd_dir.strip():
            cmd += ["--ssd-cache-dir", ssd_dir.strip()]
            ssd_max = getattr(shared.args, 'vllm_ssd_cache_max_gb', 0)
            if ssd_max and ssd_max > 0:
                cmd += ["--ssd-cache-max-gb", str(ssd_max)]

        # KV cache quantization sub-options (only relevant when cache is quantized)
        is_quantized_cache = cache_type in ('q8_0', 'q4_0')
        kv_group = getattr(shared.args, 'vllm_kv_cache_group_size', 0)
        if kv_group and kv_group > 0 and is_quantized_cache:
            cmd += ["--kv-cache-quantization-group-size", str(kv_group)]

        kv_min = getattr(shared.args, 'vllm_kv_cache_min_quantize_tokens', 0)
        if kv_min and kv_min > 0 and is_quantized_cache:
            cmd += ["--kv-cache-min-quantize-tokens", str(kv_min)]

        # --- Phase 2: Tier B — Speculative / predictive decoding ---

        vllm_spec_type = getattr(shared.args, 'vllm_spec_type', 'none')
        if vllm_spec_type == 'mtp':
            cmd.append("--enable-mtp")
            mtp_tokens = getattr(shared.args, 'vllm_mtp_draft_tokens', 1)
            if mtp_tokens and mtp_tokens != 1:
                cmd += ["--mtp-num-draft-tokens", str(mtp_tokens)]
            if getattr(shared.args, 'vllm_mtp_optimistic', False):
                cmd.append("--mtp-optimistic")
        elif vllm_spec_type == 'specprefill':
            cmd.append("--specprefill")
            sp_model = getattr(shared.args, 'vllm_specprefill_draft_model', None)
            if sp_model and sp_model not in (None, 'None', ''):
                from modules.utils import resolve_model_path
                sp_path = resolve_model_path(sp_model)
                cmd += ["--specprefill-draft-model", str(sp_path)]
            keep_pct = getattr(shared.args, 'vllm_specprefill_keep_pct', 0.5)
            if keep_pct is not None and abs(keep_pct - 0.5) > 1e-6:
                cmd += ["--specprefill-keep-pct", str(keep_pct)]

        # --- Phase 2: Tier C — Multimodal / vision ---

        if getattr(shared.args, 'vllm_mllm', False):
            cmd.append("--mllm")

        # --- Phase 2: Tier D — Model serving / lifecycle ---

        served_name = getattr(shared.args, 'vllm_served_model_name', None)
        if served_name and served_name.strip():
            cmd += ["--served-model-name", served_name.strip()]

        if getattr(shared.args, 'vllm_lazy_load', False):
            cmd.append("--lazy-load-model")

        auto_unload = getattr(shared.args, 'vllm_auto_unload_idle', 0)
        if auto_unload and auto_unload > 0:
            cmd += ["--auto-unload-idle-seconds", str(auto_unload)]

        models_config = getattr(shared.args, 'vllm_models_config', None)
        if models_config and models_config.strip():
            cmd += ["--models-config", models_config.strip()]

        # --- Pass-through extra flags ---
        # (reuse the same parsing as llama_cpp_server.py)
        extra_flags = getattr(shared.args, 'extra_flags', None)
        if extra_flags:
            extra_flags = extra_flags.strip()
            if extra_flags.startswith('"') and extra_flags.endswith('"'):
                extra_flags = extra_flags[1:-1].strip()
            elif extra_flags.startswith("'") and extra_flags.endswith("'"):
                extra_flags = extra_flags[1:-1].strip()

            if extra_flags.startswith('-'):
                cmd += shlex.split(extra_flags)
            else:
                # Legacy comma-separated format: "flag1=val1,flag2,flag3=val3"
                for flag_item in extra_flags.split(','):
                    flag_item = flag_item.strip()
                    if '=' in flag_item:
                        flag, value = flag_item.split('=', 1)
                        flag, value = flag.strip(), value.strip()
                        cmd += [f"--{flag}", value]
                    else:
                        cmd.append(f"--{flag_item}")

        if shared.args.verbose:
            logger.info("vllm-mlx command-line flags:")
            print(' '.join(str(item) for item in cmd[1:]))
            print()

        logger.info(f"Starting vllm-mlx server on port {self.port}...")

        self.process = subprocess.Popen(
            cmd,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        atexit.register(self.stop)

        threading.Thread(
            target=self._pipe_stderr,
            args=(self.process.stderr,),
            daemon=True,
        ).start()

        # Poll /health until the server is ready
        health_url = f"http://127.0.0.1:{self.port}/health"
        while True:
            exit_code = self.process.poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"vllm-mlx server exited unexpectedly with code {exit_code}"
                )
            try:
                resp = self.session.get(health_url, timeout=2)
                if resp.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)

        self._read_model_info()
        logger.info(
            f"vllm-mlx server ready — port: {self.port}, model: {self.model_name}"
        )

    def _read_model_info(self):
        """Read model metadata from /v1/models."""
        try:
            resp = self.session.get(
                f"http://127.0.0.1:{self.port}/v1/models", timeout=5
            )
            data = resp.json()
            if data.get("data"):
                self.model_name = data["data"][0]["id"]
        except Exception:
            pass

        if not self.model_name:
            # Fall back to the last component of the model path / repo ID
            self.model_name = Path(self.model_path).name

    def _pipe_stderr(self, stderr):
        """Relay server stderr lines to our stderr."""
        try:
            for line in stderr:
                try:
                    text = line.decode('utf-8', errors='replace').rstrip('\r\n')
                    if text:
                        print(text, file=sys.stderr, flush=True)
                except Exception:
                    pass
        except (ValueError, IOError):
            pass
        finally:
            try:
                stderr.close()
            except Exception:
                pass

    def stop(self):
        """Terminate the vllm-mlx server process."""
        atexit.unregister(self.stop)
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
            self.process = None

    def __del__(self):
        self.stop()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    # -------------------------------------------------------------------------
    # Tokenization (local HF tokenizer — vllm-mlx has no /tokenize endpoint)
    # -------------------------------------------------------------------------

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            # Prefer the resolved local path; fall back to the original value
            # (which may be a HuggingFace repo ID that AutoTokenizer can fetch).
            path = Path(self.model_path)
            source = str(path) if path.exists() else self.model_path
            self._tokenizer = AutoTokenizer.from_pretrained(source)
        return self._tokenizer

    def encode(self, text, add_bos_token=False, **kwargs):
        tok = self._get_tokenizer()
        return tok.encode(text, add_special_tokens=add_bos_token)

    def decode(self, token_ids, **kwargs):
        tok = self._get_tokenizer()
        return tok.decode(token_ids, skip_special_tokens=True)

    # -------------------------------------------------------------------------
    # Generation
    # -------------------------------------------------------------------------

    def is_multimodal(self):
        """Return True when vllm_mllm (force-vision) is set."""
        return bool(getattr(shared.args, 'vllm_mllm', False))

    def _build_payload(self, state):
        """Map the py-textgen state dict to a vllm-mlx sampling payload."""
        payload = {
            "model": self.model_name,
            "temperature": state["temperature"],
            "top_p": state["top_p"],
            "presence_penalty": state["presence_penalty"],
        }

        # top_k: 0 means disabled in py-textgen → omit (server uses None = disabled)
        if state["top_k"] > 0:
            payload["top_k"] = state["top_k"]

        # min_p: 0.0 means disabled
        if state["min_p"] > 0.0:
            payload["min_p"] = state["min_p"]

        # repetition_penalty: 1.0 = no effect
        rep = state["repetition_penalty"]
        if rep != 1.0:
            payload["repetition_penalty"] = rep

        return payload

    def generate_with_streaming(self, prompt, state):
        """
        POST to /v1/completions (text-only) or /v1/chat/completions (vision)
        and yield the cumulative reply string token-by-token.
        """
        # Count prompt tokens locally (no server /tokenize endpoint)
        token_ids = self.encode(prompt, add_bos_token=state.get("add_bos_token", False))
        self.last_prompt_token_count = len(token_ids)

        # Compute max_tokens budget
        if state.get("auto_max_new_tokens"):
            max_new_tokens = state["truncation_length"] - self.last_prompt_token_count
        else:
            max_new_tokens = state["max_new_tokens"]

        # Collect images when multimodal mode is active
        pil_images = []
        if shared.is_multimodal:
            from modules.image_utils import (
                convert_image_attachments_to_pil,
                convert_openai_messages_to_images,
            )
            if 'image_attachments' in state and state['image_attachments']:
                pil_images = convert_image_attachments_to_pil(state['image_attachments'])
            elif 'history' in state and state.get('history', {}).get('messages'):
                pil_images = convert_openai_messages_to_images(state['history']['messages'])
            elif 'raw_images' in state and state['raw_images']:
                pil_images = list(state.get('raw_images', []))

        if pil_images:
            yield from self._generate_vision_streaming(prompt, state, pil_images, max_new_tokens)
        else:
            yield from self._generate_text_streaming(prompt, state, max_new_tokens)

    def _generate_text_streaming(self, prompt, state, max_new_tokens):
        """POST to /v1/completions and yield the cumulative reply string."""
        url = f"http://127.0.0.1:{self.port}/v1/completions"
        payload = self._build_payload(state)
        payload.update({
            "prompt": prompt,
            "max_tokens": max(1, max_new_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        })

        if shared.args.verbose:
            logger.info("GENERATE_PARAMS=")
            pprint.PrettyPrinter(indent=4, sort_dicts=False).pprint(
                {k: v for k, v in payload.items() if k != "prompt"}
            )
            print()

        self.last_completion_token_count = 0
        full_text = ""

        response = self.session.post(url, json=payload, stream=True)
        try:
            response.raise_for_status()
            stop_event = state.get("stop_event")
            for line in response.iter_lines():
                if shared.stop_everything or (stop_event and stop_event.is_set()):
                    break
                if not line:
                    continue
                try:
                    line = line.decode('utf-8')
                    if line == "data: [DONE]":
                        break
                    if not line.startswith("data: "):
                        continue
                    data = json.loads(line[6:])
                    choices = data.get("choices", [])
                    if choices:
                        delta = choices[0].get("text", "")
                        if delta:
                            full_text += delta
                            yield full_text
                    usage = data.get("usage")
                    if usage:
                        self.last_completion_token_count = usage.get(
                            "completion_tokens", self.last_completion_token_count
                        )
                        if usage.get("prompt_tokens"):
                            self.last_prompt_token_count = usage["prompt_tokens"]
                except json.JSONDecodeError as e:
                    logger.debug(f"vllm-mlx SSE JSON decode error: {e}")
                    continue
        finally:
            response.close()

    def _generate_vision_streaming(self, prompt, state, pil_images, max_new_tokens):
        """
        POST to /v1/chat/completions with OpenAI image_url content parts and
        yield the cumulative reply string.

        vllm-mlx only accepts images on the chat completions endpoint; the text
        completions endpoint (/v1/completions) has no image support.
        """
        from modules.image_utils import convert_pil_to_base64

        IMAGE_TOKEN_COST_ESTIMATE = 600  # conservative per-image estimate

        # Build the multimodal content list: text prompt first, then images
        content = [{"type": "text", "text": prompt}]
        for img in pil_images:
            b64 = convert_pil_to_base64(img)
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}
            })

        # Adjust token budget to account for image cost estimate
        image_token_overhead = len(pil_images) * IMAGE_TOKEN_COST_ESTIMATE
        self.last_prompt_token_count += image_token_overhead
        if state.get("auto_max_new_tokens"):
            max_tokens = max(1, state["truncation_length"] - self.last_prompt_token_count)
        else:
            max_tokens = max(1, max_new_tokens)

        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        payload = self._build_payload(state)
        payload.update({
            "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        })

        if shared.args.verbose:
            logger.info("GENERATE_PARAMS (vision / chat completions)=")
            pprint.PrettyPrinter(indent=4, sort_dicts=False).pprint(
                {k: v for k, v in payload.items() if k != "messages"}
            )
            print()

        self.last_completion_token_count = 0
        full_text = ""

        response = self.session.post(url, json=payload, stream=True)
        try:
            response.raise_for_status()
            stop_event = state.get("stop_event")
            for line in response.iter_lines():
                if shared.stop_everything or (stop_event and stop_event.is_set()):
                    break
                if not line:
                    continue
                try:
                    line = line.decode('utf-8')
                    if line == "data: [DONE]":
                        break
                    if not line.startswith("data: "):
                        continue
                    data = json.loads(line[6:])
                    choices = data.get("choices", [])
                    if choices:
                        # Chat completions carry text in delta.content (not text)
                        delta = choices[0].get("delta", {}).get("content") or ""
                        if delta:
                            full_text += delta
                            yield full_text
                    usage = data.get("usage")
                    if usage:
                        self.last_completion_token_count = usage.get(
                            "completion_tokens", self.last_completion_token_count
                        )
                        if usage.get("prompt_tokens"):
                            self.last_prompt_token_count = usage["prompt_tokens"]
                except json.JSONDecodeError as e:
                    logger.debug(f"vllm-mlx SSE JSON decode error (vision): {e}")
                    continue
        finally:
            response.close()

    def generate(self, prompt, state):
        output = ""
        for output in self.generate_with_streaming(prompt, state):
            pass
        return output
