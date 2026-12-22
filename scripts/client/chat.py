#!/usr/bin/env python3
"""fast_server.py(OpenAI 호환)용 CLI 클라이언트. 표준 라이브러리만 쓰므로 어느 기기에서나 python3로 실행한다.

  python3 scripts/client/chat.py "질문"                    # 한 번 묻기(스트리밍)
  python3 scripts/client/chat.py                           # 대화 모드(/help로 명령 확인)
  cat 문서.txt | python3 scripts/client/chat.py "요약해줘"   # 표준 입력을 질문 뒤에 붙인다
  python3 scripts/client/chat.py --file a.md --file b.md "비교해줘"
  python3 scripts/client/chat.py --temperature 0 --max-tokens 512 --stats "질문"
  python3 scripts/client/chat.py --models                  # 서버 상태와 모델 확인

- 서버 주소는 --url 또는 환경변수 LLM_URL(기본 http://127.0.0.1:8080). 다른 기기에서 쓰려면 서버를
  --host 0.0.0.0으로 띄우거나 ssh -L 8080:127.0.0.1:8080 <서버> 로 터널을 연다. 서버에는 인증이 없다.
- 샘플링 값은 지정한 것만 보낸다. 지정하지 않으면 서버 기본값(thinking off, temp 0.7, top_p 0.8, top_k 20,
  presence 1.5, max_tokens 2048)을 쓴다.
- --spec, --no-guard, --overlay처럼 서버를 시작할 때 정하는 옵션은 클라이언트에서 바꿀 수 없다.
- --spec 서버에서 logprobs, logit_bias, repetition_penalty(1 이외), frequency_penalty를 보내면 그 요청은
  추측 디코딩 없이 처리되어 느려진다.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

# (옵션 이름, 요청 본문 필드, 타입). 지정한 것만 본문에 넣는다.
SAMPLING = [
    ("--temperature", "temperature", float), ("--top-p", "top_p", float), ("--top-k", "top_k", int),
    ("--min-p", "min_p", float), ("--max-tokens", "max_tokens", int), ("--seed", "seed", int),
    ("--presence-penalty", "presence_penalty", float), ("--presence-context-size", "presence_context_size", int),
    ("--repetition-penalty", "repetition_penalty", float), ("--frequency-penalty", "frequency_penalty", float),
]
FIELDS = {field: kind for _, field, kind in SAMPLING}
SLOW_WITH_SPEC = ("logprobs", "top_logprobs", "logit_bias", "frequency_penalty")
DIM, RESET = ("\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "")

HELP = """명령:
  /reset              대화 기록 지우기(시스템 프롬프트는 유지)
  /system TEXT        시스템 프롬프트 바꾸기(대화 기록도 지운다). 빈 값이면 없앤다
  /set FIELD VALUE    요청 필드 지정. 예) /set temperature 0, /set think on, /set max_tokens 512
  /unset FIELD        지정한 필드를 지워 서버 기본값으로
  /show               현재 설정과 대화 길이
  /file PATH          파일 내용을 다음 질문 뒤에 붙인다
  /save PATH          대화 기록을 JSON으로 저장
  /exit               종료(Ctrl-D도 같음)
여러 줄 입력: 줄 끝에 \\ 를 붙이면 다음 줄로 이어진다. 생성 중 Ctrl-C는 그 질문을 취소한다."""


def parse_args():
    p = argparse.ArgumentParser(description="fast_server.py용 OpenAI 호환 CLI 클라이언트",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=HELP)
    p.add_argument("prompt", nargs="*", help="질문. 없으면 대화 모드")
    p.add_argument("--url", default=os.environ.get("LLM_URL", "http://127.0.0.1:8080"), help="서버 주소(기본: $LLM_URL)")
    p.add_argument("--system", help="시스템 프롬프트")
    p.add_argument("--system-file", help="시스템 프롬프트 파일")
    p.add_argument("--file", action="append", default=[], help="질문 뒤에 붙일 파일(여러 번 가능)")
    for flag, field, kind in SAMPLING:
        p.add_argument(flag, dest=field, type=kind)
    p.add_argument("--stop", action="append", help="멈출 문자열(여러 번 가능)")
    p.add_argument("--think", action="store_true",
                   help='thinking 켜기(chat_template_kwargs={"enable_thinking": true}). 서버의 mlx_lm이 이 필드를 지원해야 한다')
    p.add_argument("--extra", help='요청 본문에 합칠 JSON. 예) \'{"logprobs": true}\'')
    p.add_argument("--no-stream", action="store_true", help="스트리밍 없이 한 번에 받기")
    p.add_argument("--json", action="store_true", help="응답 JSON을 그대로 출력(--no-stream 포함)")
    p.add_argument("--stats", action="store_true", help="토큰 수, 첫 토큰 시간, 생성 속도를 stderr에 출력")
    p.add_argument("--timeout", type=float, default=600, help="응답 대기 시간(초, 기본 600)")
    p.add_argument("--models", action="store_true", help="서버 상태(/health)와 모델(/v1/models)을 보고 종료")
    return p.parse_args()


def read(path):
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        return f.read()


def attach(text, files):
    """질문 뒤에 파일 내용을 붙인다. RAG 문서처럼 질문마다 바뀌는 내용은 사용자 메시지에 넣는다."""
    parts = [text] if text else []
    parts += [f"[{name}]\n{body.rstrip()}" for name, body in files]
    return "\n\n".join(parts)


def convert(field, value):
    """/set으로 받은 문자열을 필드에 맞는 값으로 바꾼다."""
    if field == "think":
        return value.lower() in ("on", "true", "1", "yes")
    if field == "stop":
        return [value]
    if field in FIELDS:
        return FIELDS[field](value)
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


class Client:
    def __init__(self, a):
        self.url, self.timeout, self.stream, self.raw, self.stats = a.url.rstrip("/"), a.timeout, not (a.no_stream or a.json), a.json, a.stats
        self.options = {field: getattr(a, field) for _, field, _ in SAMPLING if getattr(a, field) is not None}
        if a.stop:
            self.options["stop"] = a.stop
        if a.think:
            self.options["think"] = True
        if a.extra:
            self.options.update(json.loads(a.extra))
        self.system = read(a.system_file) if a.system_file else a.system
        self.history = []
        self.warned = False

    def messages(self, user):
        head = [{"role": "system", "content": self.system}] if self.system else []
        return head + self.history + [{"role": "user", "content": user}]

    def body(self, user):
        body = {"messages": self.messages(user), "stream": self.stream}
        for k, v in self.options.items():
            if k == "think":
                body["chat_template_kwargs"] = {"enable_thinking": v}
            else:
                body[k] = v
        if self.stream:
            body["stream_options"] = {"include_usage": True}
        slow = [k for k in SLOW_WITH_SPEC if body.get(k)] + (["repetition_penalty"] if body.get("repetition_penalty") not in (None, 0, 1) else [])
        if slow and not self.warned:
            print(f"{DIM}참고: {', '.join(slow)}를 보내면 --spec 서버에서 추측 디코딩 없이 처리된다{RESET}", file=sys.stderr)
            self.warned = True
        return body

    def request(self, path, body=None):
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raise SystemExit(f"서버 오류 {e.code}: {e.read().decode(errors='replace')[:500]}")
        except urllib.error.URLError as e:
            raise SystemExit(f"{self.url}에 연결할 수 없다({e.reason}). 서버 실행 여부, --host 0.0.0.0 또는 ssh 터널을 확인한다")

    def ask(self, user):
        """답변을 출력하고 대화 기록에 남긴다. 반환값은 답변 본문."""
        start = time.perf_counter()
        with self.request("/v1/chat/completions", self.body(user)) as r:
            text, usage, first = self.read_stream(r) if self.stream else self.read_whole(r)
        if self.stats:
            self.report(usage, start, first)
        # 다음 요청에서 서버의 프롬프트 캐시를 재사용하도록 답변을 고치지 않고 그대로 보낸다
        self.history += [{"role": "user", "content": user}, {"role": "assistant", "content": text}]
        return text

    def read_whole(self, r):
        out = json.load(r)
        if self.raw:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        msg = out["choices"][0]["message"]
        if not self.raw:
            if msg.get("reasoning"):
                print(f"{DIM}{msg['reasoning'].strip()}{RESET}\n")
            print(msg.get("content", ""), flush=True)
        return msg.get("content", ""), out.get("usage"), None

    def read_stream(self, r):
        parts, usage, first, thinking = [], None, None, False
        for line in r:
            line = line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                reasoning, content = delta.get("reasoning"), delta.get("content")
                if (reasoning or content) and first is None:
                    first = time.perf_counter()
                if reasoning:
                    sys.stdout.write(DIM + reasoning)
                    thinking = True
                if content:
                    if thinking:
                        sys.stdout.write(RESET + "\n\n")
                        thinking = False
                    sys.stdout.write(content)
                    parts.append(content)
                sys.stdout.flush()
        sys.stdout.write(RESET + "\n")
        sys.stdout.flush()
        return "".join(parts), usage, first

    def report(self, usage, start, first):
        end = time.perf_counter()
        line = [f"전체 {end - start:.1f}초"]
        if first is not None:
            line.append(f"첫 토큰 {first - start:.2f}초")
        if usage:
            n = usage.get("completion_tokens", 0)
            line.insert(0, f"프롬프트 {usage.get('prompt_tokens', '?')}토큰, 생성 {n}토큰")
            if first is not None and n > 1 and end > first:
                line.append(f"생성 {(n - 1) / (end - first):.1f} tok/s")
        print(f"{DIM}[{', '.join(line)}]{RESET}", file=sys.stderr)

    def models(self):
        for path in ("/health", "/v1/models"):
            with self.request(path) as r:
                print(path, r.read().decode(errors="replace").strip())


def repl(c, files):
    print(f"{DIM}{c.url} 대화 모드. /help로 명령 확인, /exit 또는 Ctrl-D로 종료{RESET}", file=sys.stderr)
    while True:
        try:
            lines = [input("\n> ")]
            while lines[-1].endswith("\\"):
                lines[-1] = lines[-1][:-1]
                lines.append(input(". "))
        except EOFError:
            print()
            return
        except KeyboardInterrupt:
            print()
            continue
        text = "\n".join(lines).strip()
        if not text:
            continue
        if text.startswith("/"):
            cmd, _, arg = text.partition(" ")
            arg = arg.strip()
            try:
                if cmd in ("/exit", "/quit"):
                    return
                elif cmd == "/help":
                    print(HELP)
                elif cmd == "/reset":
                    c.history = []
                    print("대화 기록을 지웠다")
                elif cmd == "/system":
                    c.system, c.history = arg or None, []
                    print("시스템 프롬프트를 바꾸고 대화 기록을 지웠다")
                elif cmd == "/set":
                    field, _, value = arg.partition(" ")
                    field = field.replace("-", "_")
                    c.options[field] = convert(field, value.strip())
                    print(f"{field} = {c.options[field]!r}")
                elif cmd == "/unset":
                    c.options.pop(arg.replace("-", "_"), None)
                    print(f"{arg}: 서버 기본값")
                elif cmd == "/show":
                    print(f"url: {c.url}\nsystem: {c.system!r}\noptions: {json.dumps(c.options, ensure_ascii=False)}\n"
                          f"대화: {len(c.history) // 2}턴, 붙일 파일: {[n for n, _ in files]}")
                elif cmd == "/file":
                    files.append((arg, read(arg)))
                    print(f"{arg}를 다음 질문 뒤에 붙인다")
                elif cmd == "/save":
                    with open(os.path.expanduser(arg), "w", encoding="utf-8") as f:
                        json.dump(c.messages("")[:-1], f, ensure_ascii=False, indent=2)
                    print(f"{arg}에 저장했다")
                else:
                    print(f"알 수 없는 명령: {cmd}. /help 참고")
            except (OSError, ValueError) as e:
                print(f"오류: {e}")
            continue
        try:
            c.ask(attach(text, files))
            files.clear()
        except KeyboardInterrupt:
            print(f"\n{DIM}취소했다. 이 질문은 대화 기록에 남기지 않는다{RESET}")


def main():
    a = parse_args()
    c = Client(a)
    if a.models:
        c.models()
        return
    files = [(f, read(f)) for f in a.file]
    if not sys.stdin.isatty():
        piped = sys.stdin.read()
        if piped.strip():
            files.append(("stdin", piped))
    text = " ".join(a.prompt).strip()
    if text or files:
        try:
            c.ask(attach(text, files))
        except KeyboardInterrupt:
            sys.exit(130)
    else:
        repl(c, files)


if __name__ == "__main__":
    main()
