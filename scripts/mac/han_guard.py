"""한글 답변 중간에 섞이는 외국 문자(한자, 가나, 키릴 등)를 디코딩 단계에서 막는다. 학습이나 추가 모델이 필요 없다.

  guard = HanGuard(tokenizer)
  if guard.wanted(messages): logits_processors.append(guard.processor())   # 답변마다 새로 만든다

- 괄호와 낫표 안의 병기(황동(黃銅), 『論語』)는 허용한다. 단, 그 안에서도 한자와 한글이 맞붙는 것(衛기)은 막는다.
- 표, 제목, 인용 줄에서는 따로 떨어진 한자(| 법 | 法 |)를 허용하고 맞붙은 것만 막는다.
- 코드 블록과 인라인 코드 안은 건드리지 않는다.
- 사용자가 외국 문자를 쓰거나 한자, 번역 등을 요청하면 wanted()가 False라 아예 적용하지 않는다.
영문 혼입은 정상 용어와 구분할 수 없어 다루지 않는다. 상태를 GPU에서 갱신하므로 토큰을 기다리지 않는다.
"""
import re

import mlx.core as mx
import numpy as np

FOREIGN = re.compile("[\u2e80-\u2fdf\u3005-\u3007\u3040-\u30fa\u30fc-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
                     "\U00020000-\U0003ffff\u0400-\u052f\u0590-\u05ff\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f\u1ea0-\u1eff]")
HANGUL = re.compile("[가-힣]")
OPEN, CLOSE = set("(（「『《〈【"), set(")）」』》〉】\n")
ASK = re.compile("한자|한문|한시|중국어|일본어|러시아어|우크라이나어|베트남어|태국어|아랍어|히브리어|힌디어|몽골어|번역|원문|간체|번체|병음|가나 표기|히라가나|가타카나|사자성어|고사성어|어원")


def _byte_map():
    """GPT-2 방식 토크나이저의 글자 -> 바이트 표."""
    bs = [*range(33, 127), *range(161, 173), *range(174, 256)]
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _chars(raw):
    """토큰 바이트를 글자 종류 목록으로. h 한글, f 외국 문자, ( 열기, ) 닫기, ` 백틱, . 나머지.
    잘린 글자는 첫 바이트로 판단한다(E4~E9는 한자 영역, EA~ED는 한글 영역)."""
    out, i = [], 0
    while i < len(raw):
        b = raw[i]
        n = 1 if b < 0xC0 else 2 if b < 0xE0 else 3 if b < 0xF0 else 4
        part = raw[i:i + n]; i += n
        if 0x80 <= b < 0xC0:  # 앞 토큰에서 이어지는 바이트
            continue
        try:
            c = part.decode()
        except UnicodeDecodeError:
            out.append("f" if 0xE4 <= b <= 0xE9 or 0xD0 <= b <= 0xDB else "h" if 0xEA <= b <= 0xED else "."); continue
        out.append("f" if FOREIGN.match(c) else "h" if HANGUL.match(c) else "(" if c in OPEN else ")" if c in CLOSE else "`" if c == "`" else ".")
    return "".join(out)


class HanGuard:
    def __init__(self, tok, strength=100.0):
        hf, m, n = tok, _byte_map(), max(tok.get_vocab().values()) + 1
        out, mix, sh, sf, eff, last, fence, tick = (np.zeros(n, t) for t in (bool, bool, bool, bool, np.int32, np.int32, bool, bool))
        special = set(hf.all_special_ids)
        for i, t in enumerate(hf.convert_ids_to_tokens(list(range(n)))):
            if t is None or i in special or any(c not in m for c in t):
                continue
            c = _chars(bytes(m[x] for x in t)); depth = False
            if not c:
                last[i] = -1; continue  # 글자 조각: 상태를 바꾸지 않는다
            for x in c:
                if x == "(": depth = True; eff[i] = 1
                elif x == ")": depth = False; eff[i] = -1
                elif x == "f" and not depth and eff[i] != 1: out[i] = True
            mix[i] = "hf" in c or "fh" in c
            sh[i], sf[i] = c[0] == "h", c[0] == "f"
            last[i] = {"h": 1, "f": 2}.get(c[-1], 0)
            fence[i] = "```" in c; tick[i] = not fence[i] and c.count("`") % 2 == 1
        line = np.zeros(n, np.int32)  # 토큰 뒤의 줄 종류. -1 바꾸지 않음, 0 본문, 1 표/제목/인용, 2 줄 시작
        head = np.zeros(n, np.int32)  # 줄 시작에서 이 토큰을 만났을 때의 줄 종류
        kind = lambda x: 2 if not x.strip() else int(x.lstrip()[0] in "|#>")
        for i, t in enumerate(hf.convert_ids_to_tokens(list(range(n)))):
            x = "" if t is None or i in special or any(c not in m for c in t) else bytes(m[c] for c in t).decode(errors="replace")
            line[i], head[i] = kind(x.rpartition("\n")[2]) if "\n" in x else -1, kind(x)
        self.line, self.head = mx.array(line), mx.array(head)
        self.t = [mx.array(x) for x in (out, mix, sh, sf, eff, last, fence, tick)]
        self.newline = mx.array(np.array([bool(t) and "Ċ" in t for t in hf.convert_ids_to_tokens(list(range(n)))]))
        self.strength, self.n = strength, n
        mx.eval(self.t, self.newline, self.line, self.head)
        self.apply = mx.compile(lambda s, lg: lg - mx.pad(self.penalty(s), (0, lg.shape[-1] - self.n)).astype(lg.dtype))
        self.step = mx.compile(self._step)

    def wanted(self, messages):
        user = " ".join(m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str))
        return bool(HANGUL.search(user)) and not FOREIGN.search(user) and not ASK.search(user)

    def init(self):
        """상태: 괄호 안, 코드 블록 안, 인라인 코드 안, 마지막 글자 종류, 줄 종류."""
        return mx.array([0, 0, 0, 0, 2], mx.int32)

    def _step(self, s, token):
        _, _, _, _, eff, last, fence, tick = (x[token] for x in self.t)
        paren = mx.where(eff == 1, 1, mx.where(eff == -1, 0, s[0]))
        code = mx.where(fence, 1 - s[1], s[1])
        inline = mx.where(self.newline[token], 0, mx.where(tick, 1 - s[2], s[2]))
        line = mx.where(self.line[token] >= 0, self.line[token], mx.where(s[4] == 2, self.head[token], s[4]))
        return mx.stack([paren, code, inline, mx.where(last < 0, s[3], last), line]).astype(mx.int32)

    def penalty(self, s):
        out, mix, sh, sf = self.t[:4]
        bad = mix | (out & (s[0] == 0) & (s[4] != 1)) | (sh & (s[3] == 2)) | (sf & (s[3] == 1))
        return mx.where(bad & (s[1] + s[2] == 0), self.strength, 0.0)

    def processor(self):
        st = [None]

        def f(tokens, logits):
            st[0] = self.init() if st[0] is None else self.step(st[0], tokens[-1])
            return self.apply(st[0], logits)
        return f
