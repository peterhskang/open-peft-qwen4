#!/bin/bash
# fast_server.py를 백그라운드로 실행하고 관리한다. 서버를 돌리는 기기에서 실행한다.
#   server.sh start [옵션]   시작하고 모델이 올라올 때까지 기다린다. 옵션은 fast_server.py에 그대로 넘긴다
#                            예) start --spec, start --port 8081, start --no-load(모델 없이 시작)
#   server.sh stop           종료
#   server.sh load           모델을 메모리에 올린다
#   server.sh unload         서버는 둔 채 모델만 메모리에서 내린다. 진행 중인 요청이 끝난 뒤 처리하고, 새 요청이 오면 자동으로 다시 올린다
#   server.sh status         상태(loading, loaded, unloaded, failed), 처리 중인 요청 수, 메모리
#   server.sh logs           로그 이어 보기(work/logs/server.log). 요청만 보려면 grep 요청 work/logs/server.log
set -euo pipefail
cd "$(dirname "$0")/../.."; source scripts/mac/env.sh
RUN="$WORK/run"; PIDFILE="$RUN/server.pid"; URLFILE="$RUN/server.url"; LOG="$WORK/logs/server.log"

running() {  # 재사용된 PID를 서버로 착각하지 않도록 명령까지 확인한다
  PID="$(cat "$PIDFILE" 2>/dev/null)" && [ -n "$PID" ] && [[ "$(ps -p "$PID" -o command= 2>/dev/null)" == *fast_server.py* ]]
}
need_running() { running || { echo "서버가 실행 중이 아니다"; exit 1; }; URL="$(cat "$URLFILE")"; }
state() { curl -s --noproxy '*' --max-time 5 "$URL/admin/status" | sed -n 's/.*"state": "\([a-z]*\)".*/\1/p' || true; }

start() {
  running && { echo "이미 실행 중이다(PID $PID, $(cat "$URLFILE"))"; exit 1; }
  local py="$WORK/venv/bin/python" host=127.0.0.1 port=8080 prev= a
  [ -x "$py" ] || { echo "$py 가 없다. 모델과 venv가 있는 기기에서 실행한다"; exit 1; }
  for a in "$@"; do
    case "$prev" in --host) host="$a" ;; --port) port="$a" ;; esac
    case "$a" in --host=*) host="${a#*=}" ;; --port=*) port="${a#*=}" ;; esac
    prev="$a"
  done
  case "$host" in 0.0.0.0|::) host=127.0.0.1 ;; esac
  nc -z "$host" "$port" 2>/dev/null && { echo "$host:$port 를 다른 프로그램이 쓰고 있다"; exit 1; }
  case "$host" in *:*) host="[$host]" ;; esac
  mkdir -p "$RUN" "$WORK/logs" "$TMPDIR"
  URL="http://$host:$port"; echo "$URL" > "$URLFILE"
  # macOS의 nohup은 터미널 없는 ssh에서 실패하므로, 새 세션으로 떼어 내 터미널이 닫혀도 계속 실행되게 한다
  "$py" -c 'import os, sys; os.setsid(); os.execv(sys.executable, [sys.executable, "-u", *sys.argv[1:]])' \
    scripts/mac/fast_server.py "$@" < /dev/null >> "$LOG" 2>&1 &
  PID=$!; echo "$PID" > "$PIDFILE"
  echo "시작 중(PID $PID, $URL). 기다리는 동안 Ctrl-C를 눌러도 서버는 계속 실행된다"
  local s
  while :; do
    sleep 1
    kill -0 "$PID" 2>/dev/null || { echo "시작 실패. $LOG 의 끝부분:"; tail -n 20 "$LOG"; rm -f "$PIDFILE"; exit 1; }
    s="$(state)"
    case "$s" in
      loaded|unloaded) status; return ;;
      failed) echo "모델 load 실패. $LOG 의 끝부분:"; tail -n 20 "$LOG"; stop; exit 1 ;;
    esac
  done
}

stop() {
  running || { echo "서버가 실행 중이 아니다"; rm -f "$PIDFILE"; return; }
  kill "$PID"
  for _ in $(seq 60); do
    running || { rm -f "$PIDFILE"; echo "종료했다"; return; }
    sleep 1
  done
  kill -9 "$PID"; rm -f "$PIDFILE"; echo "60초 안에 끝나지 않아 강제 종료했다"
}

status() { echo "PID $PID, $URL"; curl -sS --noproxy '*' --max-time 5 "$URL/admin/status"; echo; }

model() {
  echo "모델 $1 중"
  curl -sS --noproxy '*' --fail-with-body -X POST "$URL/admin/$1" || { echo; echo "실패. $LOG 를 확인한다"; exit 1; }
  echo
}

cmd="${1:-}"; [ $# -gt 0 ] && shift
case "$cmd" in
  start) start "$@" ;;
  stop) stop ;;
  load|unload) need_running; model "$cmd" ;;
  status) need_running; status ;;
  logs) exec tail -n 50 -F "$LOG" ;;
  *) sed -n '2,/^set /{/^#/p;}' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
