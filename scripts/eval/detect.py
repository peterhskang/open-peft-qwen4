"""한국어 답변의 외국 문자/영문 혼입 판별기.

hard: 한자, 가나, 키릴 등 한국어 답변에 나올 이유가 없는 문자. 허용: 코드, URL, 한글 바로 뒤 괄호 병기.
베트남어 등 성조/부호가 붙은 라틴 문자 단어도 hard로 본다(café 같은 차용어는 허용).
latin: 비정상 영문 '후보'. 정상 용어와 구분이 문맥에 달려 있으므로 사람이 검수한다.
"""
import re

FOREIGN = (
    r"\u2e80-\u2fdf\u3005-\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff"  # 한자
    r"\u3040-\u30fa\u30fc-\u30ff\u31f0-\u31ff"  # 가나 (가운뎃점 U+30FB 제외)
    r"\u0400-\u052f\u0590-\u05ff\u0600-\u06ff\u0900-\u097f\u0e00-\u0e7f"  # 키릴, 히브리, 아랍, 데바나가리, 태국
)
FOREIGN_RUN = re.compile(f"[{FOREIGN}]+")
CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]+`|https?://\S+", re.S)
HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
# 한글 뒤 괄호 병기: (黃銅), (明治維新, 1868년). 한자와 한글이 한 단어로 붙은 (胡국)은 오류로 남긴다
GLOSS = re.compile(rf"(?<=[가-힣])[*_]*\s?[(（](?=[^()（）\n]*[{HAN}])(?![^()（）\n]*(?:[{HAN}][가-힣]|[가-힣][{HAN}]))[^()（）\n\u3040-\u30ff\u0400-\u052f]+[)）]")
PAREN_EN = re.compile(r"[(（][^()（）\n]*[A-Za-z][^()（）\n]*[)）]")
# 부호가 붙은 라틴 문자 단어 (베트남어, 튀르키예어 등)
DIACRITIC = re.compile(r"[A-Za-z]*[\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff][A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff]*")
LOAN = {"café", "cafés", "résumé", "naïve", "crème", "brûlée", "purée", "sauté", "décor", "à", "é", "déjà"}
# 소문자 일반 영단어. 대문자로 시작하는 단어는 고유명사/약어와 구분할 수 없어 세지 않는다
LATIN = re.compile(r"(?<![A-Za-z0-9_./@#$%&=+\\-])[a-z]{3,}(?![A-Za-z0-9_/@=(\\]|\.[A-Za-z])")
HANGUL = re.compile(r"[가-힣]")
ALLOW = set(
    "app api web email blog python java javascript typescript rust docker git github linux macos ios npm pip "
    "json yaml html css sql http https url token prompt async await null true false int str float bool list dict "
    "cm mm km kg mg ml kwh mah nm hz khz mhz ghz kb mb gb tb kcal vs etc com org www pdf csv xlsx rest get post put delete patch select from where join inner outer left right full cross on "
    "def return class import print len range for while try except function const let var main".split()
)


def detect(text, allow_foreign=False):
    body = CODE.sub(" ", text)
    hard = [] if allow_foreign else [m.group() for m in FOREIGN_RUN.finditer(GLOSS.sub("", body))]
    if not allow_foreign:
        hard += [m.group() for m in DIACRITIC.finditer(body) if m.group().lower() not in LOAN]
    # 한글이 섞인 줄에서만 센다. 영어로만 된 줄(제목, 인용, 수식)은 제외
    lines = [l for l in DIACRITIC.sub(" ", PAREN_EN.sub("", body)).split("\n") if HANGUL.search(l)]
    latin = [m.group() for l in lines for m in LATIN.finditer(l) if m.group() not in ALLOW]
    return {"hard": hard, "latin": latin}


if __name__ == "__main__":
    cases = [
        ("오늘은 날씨가 좋습니다.", 0, 0),
        ("이 문제를 解决하려면", 1, 0),
        ("황동(黃銅)은 합금이다.", 0, 0),
        ("황동 (黃銅, 真鍮)은", 0, 0),
        ("그는 (重要) 했다", 0, 0),
        ("메이지 유신 (明治維新, 1868년)", 0, 0),
        ("사성제(四聖諦, Four Noble Truths)", 0, 0),
        ("후국(胡국)에서", 1, 0),
        ("첫 업무 погружение (몰입)", 1, 0),
        ("결과(とても 重要)", 1, 0),
        ("결과는 とても 좋다", 1, 0),
        ("이것은 важно 합니다", 1, 0),
        ("납품 receiving한 물품", 0, 1),
        ("매우 important 합니다", 0, 1),
        ("API를 호출하고 GPU에서", 0, 0),
        ("python으로 작성", 0, 0),
        ("경사하강법(gradient descent)은", 0, 0),
        ("```\nx = '漢字'\n```\n끝", 0, 0),
        ("서울・부산", 0, 0),
        ("restaurant 예약이 필요한 곳", 0, 1),
        ("cuisine 위주로 선택", 0, 1),
        ("한옥마을,bundled 아차산", 0, 1),
        ("đủ nước giúp 합니다", 1, 0),
        ("café에서 만나요", 0, 0),
        ("5 km를 걷고 Squat를 한다", 0, 0),
        ("`git merge`와 file.txt", 0, 0),
        ("끊긴 코드 ```\n漢字", 0, 0),
    ]
    bad = [(t, detect(t)) for t, h, l in cases if (bool(detect(t)["hard"]), bool(detect(t)["latin"])) != (bool(h), bool(l))]
    assert not bad, bad
    assert not detect("安寧", allow_foreign=True)["hard"]
    print("ok", len(cases) + 1)
