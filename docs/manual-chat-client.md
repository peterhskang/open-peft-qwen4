# 클라이언트 (scripts/client/chat.py)

- Python 표준 라이브러리만 써서 venv 없이 아무 기기에서나 python3로 실행됩니다.
- 사용 방식:
  - 질문을 인자로 주면 한 번 묻고 답을 스트리밍으로 받습니다.
  - 인자 없이 실행하면 대화 모드입니다. /set, /unset, /system, /file, /save, /reset, /show 명령을 쓸 수 있고, 줄 끝에 \를 붙이면 다음 줄로 이어 씁니다.
  - --file이나 파이프로 넘긴 내용은 질문 뒤에 붙습니다.
- 서버 주소: --url이나 환경변수 LLM_URL로 지정합니다.
- 보내는 값:
  - --temperature, --top-p, --top-k, --max-tokens 같은 샘플링 값은 지정한 것만 보내고, 나머지는 서버 기본값을 씁니다.
  - --think는 thinking을 켭니다.
  - --extra '{...}'로 그 밖의 요청 필드를 넣을 수 있습니다.
- 기타 옵션:
  - --stats는 토큰 수, 첫 토큰까지 걸린 시간, 생성 속도를 보여 줍니다.
  - --models는 서버 상태를 확인합니다.
  - --no-stream은 스트리밍 없이 한 번에 받고, --json은 응답 JSON을 그대로 출력합니다.
- --spec 서버에서 추측 디코딩을 끄게 되는 값(logprobs, repetition_penalty 등)을 보내면 처음 한 번 알려 줍니다.
- 대화 모드는 이전 답변을 고치지 않고 그대로 보내서, 서버의 프롬프트 캐시를 다시 씁니다. 생성 중 Ctrl-C로 취소한 질문은 대화 기록에 남기지 않습니다.

**확인한 것**
- 가짜 서버로 요청 본문, 스트리밍, 대화 이어 묻기, 명령, 저장, 연결 실패 메시지를 확인했습니다.
- 테스트 중 빈 입력이 파일로 붙는 문제와 통계 줄이 답변 뒤에 줄바꿈 없이 붙는 문제를 찾아 고쳤습니다.
- 확인하지 않은 것: Ctrl-C로 취소하는 동작은 테스트하지 않았습니다. 실제 서버의 응답 형식, thinking 출력, 그리고 서버의 mlx_lm이 chat_template_kwargs를 지원하는지도 아직 모릅니다. 지원하지 않으면 --think가 효과가 없을 수 있습니다.

**Usage**

```sh
python3 scripts/client/chat.py --models
python3 scripts/client/chat.py --stats "안녕하세요, 자기소개 해줘"
python3 scripts/client/chat.py --think --max-tokens 512 "1+1은?"   # thinking이 적용되는지 확인
```
