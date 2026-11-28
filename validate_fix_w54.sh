#!/usr/bin/env bash
# Validação do fix raiz (w54): trindade exigida pela regra do dono.
# Uso: ./validate_fix_w54.sh [runs...]
# run1 = envenenado cache-ON (body big1125) — esperava: 0 mortes, 0 contained, tool_calls>0, SETTLE>0 no trace
# run2 = notools cache-ON — esperava: limpo
# run3 = flash-next-base (slot separado, extensão ausente) — esperava: byte-comparável ao baseline salvo
set -u
T0=$(date "+%Y-%m-%d %H:%M:%S")
echo "== kill backend build-gufo residente =="
for p in $(pgrep -f "serve llm"); do
  readlink /proc/$p/exe 2>/dev/null | grep -q "build-gufo/build/release/gufo" && { echo killing $p; kill $p; }
done
sleep 5
echo "== RUN1 poisoned cache-ON =="
timeout 870 curl -sS -N -m 860 http://127.0.0.1:8642/v1/chat/completions \
  -H 'Content-Type: application/json' --data @/tmp/replay_big1125.json \
  > /tmp/replay_w54_fix.out 2>&1
rc=$?
echo "EXIT=$rc nofinite=$(grep -c 'no finite' /tmp/replay_w54_fix.out) contained=$(grep -c contained /tmp/replay_w54_fix.out) err=$(grep -c '\"error\"' /tmp/replay_w54_fix.out) tools=$(grep -c tool_calls /tmp/replay_w54_fix.out) finish=$(grep -o 'finish_reason[^,]*' /tmp/replay_w54_fix.out | tail -1)"
journalctl --since "$T0" --no-pager 2>/dev/null | grep -E "\[gufo-page\]|GAMMA-GUARD" | grep -v systemd-run > /tmp/w54_trace.log || true
echo "SETTLE=$(grep -c SETTLE /tmp/w54_trace.log) BIRTH=$(grep -c BIRTH /tmp/w54_trace.log) STORE=$(grep -c HOME-STORE /tmp/w54_trace.log) DREL=$(grep -c DOUBLE-RELEASE /tmp/w54_trace.log)"
