"""가속(fast_qwen4)과 한글 교정 LoRA를 적용한 OpenAI 호환 서버. repo 루트에서 실행.

  source scripts/mac/env.sh
  python scripts/mac/fast_server.py [--port 8080] [--spec] [--no-guard] [--overlay FILE] [--no-load] [mlx_lm.server의 다른 옵션]

백그라운드 실행과 종료, 모델 load/unload는 scripts/mac/server.sh를 쓴다.

- 활성 요청이 1개면 가속 경로, 겹치면 mlx_lm의 원래 배치 경로를 자동으로 쓴다.
- 기본값은 한글 혼입 평가에 쓴 권장 설정이다: thinking off, temp 0.7, top_p 0.8, top_k 20,
  presence_penalty 1.5(답변 전체 기준). 요청 본문에 값을 넣으면 그 값이 우선한다.
- --spec: MTP 추측 디코딩(spec_qwen4). 단독 요청이 빨라지지만 겹친 요청은 묶지 않고 차례로 처리한다.
  시스템 프롬프트와 질문 끝의 캐시도 배치 경로처럼 따로 저장해, 같은 시스템 프롬프트의 새 대화가 이를 재사용한다.
  logprobs, 이미지, 반복/빈도 벌점, KV 양자화(--kv-bits)처럼 추측 경로가 지원하지 않는 요청은 추측 없이 처리한다.
- 한글 답변 중간의 한자 등 외국 문자를 디코딩에서 막는다(han_guard). --no-guard로 끈다.
- 교정 LoRA를 미리 합친 덧씌우기 파일(merge_lora.py)이 있으면 LoRA 대신 쓴다. LoRA 계산이 없어 더 빠르다.
  --overlay로 다른 파일을, --adapter-path로 LoRA를 붙이는 방식을 고를 수 있다.
- 요청의 model, adapters, draft_model 값은 무시하고 시작할 때 지정한 모델만 쓴다. 60GB 모델이 바뀌거나 내려받아지는 일을 막는다.
- 요청마다 시작과 완료를 한 줄씩 로그(stderr)에 남긴다. 완료 줄에 토큰 수, 재사용한 토큰 수, 대기/첫 토큰/전체 시간, 속도가 있다.
  질문과 답변 내용은 남기지 않는다. 단, JSON이 잘못된 요청과 --log-level DEBUG에서는 mlx_lm이 본문을 남긴다.
- GET /admin/status, POST /admin/load, POST /admin/unload: 모델 상태 확인과 메모리에 올리기/내리기. 서버와 같은 기기에서만 받는다.
  unload는 진행 중인 요청이 끝난 뒤 처리한다. 내려간 상태에서 요청이 오면 자동으로 다시 올린다. --no-load면 모델 없이 시작한다.
"""
import argparse
import copy
import gc
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import fast_qwen4  # mlx보다 먼저: 환경변수를 설정한다
import mlx.core as mx
from mlx_lm import server
from mlx_lm.generate import GenerationResponse, wired_limit

import han_guard
import spec_qwen4

DEFAULTS = {
    "--model": "work/models/qwen4-8bit",
    "--adapter-path": "work/adapters/langleak_lpfchan",
    "--temp": "0.7", "--top-p": "0.8", "--top-k": "20", "--max-tokens": "2048",
    "--chat-template-args": '{"enable_thinking": false}',
}
OVERLAY = "work/models/qwen4-8bit-fix.safetensors"
MTP = "work/models/qwen4-bf16-mtp.safetensors"
PRESENCE, PRESENCE_CONTEXT = 1.5, 100000
UNLOAD = object()  # 요청 본문의 model 값과 겹치지 않도록 문자열을 쓰지 않는다


class FastProvider(server.ModelProvider):
    spec = use_guard = no_load = False
    overlay = mtp = guard = None
    state = "loading"  # loading, loaded, unloaded

    def reset(self):
        super().reset()
        self.mtp = self.guard = None

    def _load(self, *key):
        self.state, start = "loading", time.perf_counter()
        logging.info("모델 load 시작")
        try:
            super()._load(*key)
            if self.overlay:
                self.model.load_weights(self.overlay, strict=False)
            fast_qwen4.to_fp16(self.model)
            fast_qwen4.apply(self.model)
            self.mtp = spec_qwen4.MTP(self.model, MTP) if self.spec else None
            self.guard = han_guard.HanGuard(self.tokenizer) if self.use_guard else None
        except BaseException:
            self.unload()  # 일부만 적용된 모델로 응답하지 않게 한다
            raise
        self.state = "loaded"
        logging.info(f"모델 load 완료 {time.perf_counter() - start:.1f}s memory={mx.get_active_memory() / 1e9:.1f}GB")

    def unload(self):
        self.reset()
        gc.collect()
        mx.clear_cache()
        self.state = "unloaded"
        logging.info(f"모델 unload 완료 memory={mx.get_active_memory() / 1e9:.1f}GB")

    def load_default(self):
        if self.no_load:
            self.state = "unloaded"
        else:
            super().load_default()

    def load(self, model=None, *_):
        if model is UNLOAD:
            return None, None  # 생성 루프의 지역 변수가 이전 모델을 붙들지 않게 한다
        return super().load("default_model", None, "default_model")


class Generator(server.ResponseGenerator):
    """요청별 정보를 기억해 추측 디코딩과 guard에 넘긴다. 생성은 모두 한 스레드에서 차례로 시작된다."""

    def __init__(self, *args):
        self.active = set()
        super().__init__(*args)
        self.plain, make = server.stream_generate, server._make_logits_processors
        server.stream_generate = self.stream_generate

        def processors(args):
            g = self.guard()
            return make(args) + ([g.processor()] if g else [])
        server._make_logits_processors = processors

    def _is_batchable(self, args):
        return not hasattr(args, "control") and not self.model_provider.spec and super()._is_batchable(args)

    def control(self, op):
        """모델 load/unload를 요청 대기열에 넣고 끝나기를 기다린다. 배치로 묶을 수 없는 요청이라, 생성 루프가 진행 중인 배치를 끝낸 뒤 처리한다."""
        if op == "load" and self.model_provider.state == "loaded":
            return
        q = Queue()
        model = server.ModelDescription(UNLOAD if op == "unload" else "default_model", None, None)
        self.requests.put((q, None, SimpleNamespace(control=op, model=model)))
        error = self._await_response(q)
        if error is not None:
            raise error

    def _serve_single(self, request, stream):
        q, r, args = request
        if not hasattr(args, "control"):
            r.stats.mode = "single"
            return super()._serve_single(request, stream)
        try:  # load는 생성 루프가 이미 끝냈다
            if args.control == "unload":
                self.prompt_cache.trim_to(n_sequences=0)
                self.model_provider.unload()
            q.put(None)
        except Exception as e:
            q.put(e)

    def generate(self, request, args, progress_callback=None):
        s = request.stats
        try:
            s.ctx, response = super().generate(request, args, progress_callback)
        except Exception as e:
            s.error = e
            raise
        s.started = time.perf_counter()

        def counted():
            for r in response:
                s.last = time.perf_counter()
                s.first = s.first or s.last
                s.tokens += 1
                s.finish = r.finish_reason
                yield r
        return s.ctx, counted()

    def _tokenize(self, tokenizer, request, args):
        out = super()._tokenize(tokenizer, request, args)
        self.request, self.args, self.prompt = request, args, out[0][:]
        self.segments = list(zip(out[1], out[2]))
        return out

    def guard(self):
        g, r = self.model_provider.guard, self.request
        messages = r.messages if r.request_type == "chat" else [{"role": "user", "content": r.prompt}]
        return g if g and g.wanted(messages) else None

    def stream_generate(self, *, model, tokenizer, prompt, max_tokens, sampler, prompt_cache, stream, **kw):
        l, mtp = self.args.logits, self.model_provider.mtp
        if (mtp is None or kw["input_embeddings"] is not None or kw.get("kv_bits") is not None or self.args.logprobs or self.args.top_logprobs > 0 or l.logit_bias
                or l.repetition_penalty not in (None, 0, 1) or l.frequency_penalty
                or (l.presence_penalty and l.presence_context_size < len(self.prompt) + max_tokens)):
            yield from self.plain(model=model, tokenizer=tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler,
                                  prompt_cache=prompt_cache, stream=stream, **kw)
            return
        self.request.stats.mode = "spec"
        # 배치 경로처럼 마지막 구간을 뺀 구간(시스템 프롬프트, 질문)의 끝마다 캐시를 저장한다
        done, ends, end = len(self.prompt) - len(prompt), {}, 0
        for seg, kind in self.segments[:-1]:
            end += len(seg)
            if done < end < len(self.prompt):
                ends[end - done] = kind

        def save(p):
            self.prompt_cache.insert_cache(self.model_provider.model_key, self.prompt[:done + p], copy.deepcopy(prompt_cache), cache_type=ends[p])

        detok, eos, start = tokenizer.detokenizer, set(tokenizer.eos_token_ids), time.perf_counter()
        with wired_limit(model, [stream]), mx.stream(stream):
            tokens = spec_qwen4.generate(
                model, prompt, mtp, max_tokens=max_tokens, sampler=sampler, presence=l.presence_penalty or 0.0, guard=self.guard(), eos=eos,
                cache=prompt_cache, history=self.prompt[:len(self.prompt) - len(prompt)], progress=kw["prompt_progress_callback"],
                stops=list(ends), on_stop=save)
            try:
                for n, t in enumerate(tokens, 1):
                    if n == 1:
                        first = time.perf_counter()
                    end = "stop" if t in eos else "length" if n == max_tokens else None
                    if end != "stop":
                        detok.add_token(t)
                    if end:
                        detok.finalize()
                    yield GenerationResponse(detok.last_segment, t, None, False, len(prompt), len(prompt) / (first - start), n,
                                             n / max(time.perf_counter() - first, 1e-9), mx.get_peak_memory() / 1e9, end)
            finally:
                tokens.close()  # 어디서 멈추든 prompt_cache를 내보낸 토큰까지로 맞춘다


class Handler(server.APIHandler):
    def validate_model_parameters(self):
        # mlx_lm 기본값은 presence 0, 최근 20토큰이라 평가 조건과 다르다.
        self.presence_penalty = self.body.get("presence_penalty", PRESENCE)
        self.presence_context_size = self.body.get("presence_context_size", PRESENCE_CONTEXT)
        super().validate_model_parameters()

    def log_message(self, format, *args):
        if self.path_is_admin():
            return  # 상태를 반복해서 확인해도 로그가 쌓이지 않게 한다. load/unload는 따로 남는다
        logging.info(f"{self.address_string()} {format % args}")

    def path_is_admin(self):
        return getattr(self, "path", "").startswith("/admin/")

    def handle_completion(self, request, stop_words):
        gen, rid, start = self.response_generator, self.request_id[-8:], time.perf_counter()
        s = request.stats = SimpleNamespace(ctx=None, mode="batch", error=None, started=None, first=None, last=None, tokens=0, finish=None)
        logging.info(f"요청 시작 id={rid} client={self.address_string()} type={request.request_type} messages={len(request.messages)} "
                     f"stream={self.stream} max_tokens={self.max_tokens} temp={self.temperature} active={len(gen.active)}")
        gen.active.add(rid)
        status = "ok"
        try:
            super().handle_completion(request, stop_words)
        except (BrokenPipeError, ConnectionResetError):
            status = "disconnected"
        except Exception as e:
            s.error = e
            raise
        finally:
            gen.active.discard(rid)
            now = time.perf_counter()
            line = f"요청 완료 id={rid} status={'error' if s.error else status} mode={s.mode} finish={s.finish}"
            if s.ctx:
                line += f" prompt={len(s.ctx.prompt)} cached={max(s.ctx.prompt_cache_count, 0)} tokens={s.tokens} wait={s.started - start:.2f}s"
            if s.first:
                line += f" ttft={s.first - start:.2f}s"
            line += f" total={now - start:.2f}s"
            if s.tokens > 1:
                line += f" tps={(s.tokens - 1) / max(s.last - s.first, 1e-9):.1f}"
            if s.error:
                logging.error(f"{line} error={s.error!r}")
            else:
                logging.info(line)

    def do_GET(self):
        if self.path == "/admin/status":
            self.admin()
        else:
            super().do_GET()

    def do_POST(self):
        if self.path in ("/admin/load", "/admin/unload"):
            self.admin(self.path.rsplit("/", 1)[1])
        else:
            super().do_POST()

    def admin(self, op=None):
        gen, code, error = self.response_generator, 200, None
        # 같은 기기의 접속은 양쪽 주소가 같다. Origin이 있으면 브라우저의 웹 페이지가 보낸 요청이다
        if self.client_address[0] != self.connection.getsockname()[0] or self.headers.get("Origin"):
            code, error = 403, "서버와 같은 기기에서만 쓸 수 있다"
        elif op:
            logging.info(f"모델 {op} 요청 active={len(gen.active)}")
            try:
                gen.control(op)
            except Exception as e:
                logging.exception(f"모델 {op} 실패")
                code, error = 500, str(e)
        body = {"error": error} if error else {
            "state": gen.model_provider.state if gen.is_healthy else "failed", "active": len(gen.active),
            "memory_gb": round(mx.get_active_memory() / 1e9, 1), "spec": gen.model_provider.spec, "pid": os.getpid()}
        data = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        try:
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # 기다리다 끊은 상태 확인


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--spec", action="store_true")
    p.add_argument("--no-guard", action="store_true")
    p.add_argument("--overlay")
    p.add_argument("--no-load", action="store_true")
    own, sys.argv[1:] = p.parse_known_args()
    FastProvider.spec, FastProvider.use_guard, FastProvider.overlay = own.spec, not own.no_guard, own.overlay
    FastProvider.no_load = own.no_load
    given = {x.split("=")[0] for x in sys.argv[1:]}
    if not own.overlay and not given & {"--model", "--adapter-path"} and Path(OVERLAY).exists():
        FastProvider.overlay = OVERLAY
    if FastProvider.overlay or "--model" in given and "--adapter-path" not in given:
        del DEFAULTS["--adapter-path"]  # 이미 합쳤거나 다른 모델이면 이 LoRA를 붙이지 않는다
    for k, v in DEFAULTS.items():
        if k not in given:
            sys.argv += [k, v]
    server.ModelProvider, server.ResponseGenerator = FastProvider, Generator
    http = server._run_http_server

    def run_http(host, port, gen):
        try:
            http(host, port, gen, handler_class=Handler)
        except BaseException:  # 포트를 열지 못했을 때 생성 스레드가 60GB 모델을 마저 올리고 남지 않게 바로 끝낸다
            logging.exception("서버를 시작하지 못했다")
            os._exit(1)
    server._run_http_server = run_http
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # kill도 Ctrl-C처럼 정리하고 끝낸다
    server.main()
    logging.info("서버 종료")


if __name__ == "__main__":
    main()
