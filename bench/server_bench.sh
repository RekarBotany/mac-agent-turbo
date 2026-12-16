#!/bin/bash
# Start a llama-server, measure decode speed on the bench_api.py prompts, stop the server.
# usage: server_bench.sh <llama-server> <model.gguf> [extra llama-server args...]
# example: server_bench.sh build/bin/llama-server model.gguf --spec-type draft-mtp,ngram-mod --spec-draft-n-max 4
# Only the first round of a fresh server is comparable: the n-gram drafter learns from earlier answers.
set -e
BIN=$1; MODEL=$2; shift 2
PORT=${PORT:-11702}
DIR=$(cd "$(dirname "$0")" && pwd)

$BIN -m "$MODEL" --port $PORT -c 32768 -np 1 -fa on --jinja -ub 2048 -b 4096 "$@" > /tmp/server_bench.log 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT

for i in $(seq 1 180); do
    curl -s localhost:$PORT/health | grep -q ok && break
    kill -0 $PID 2>/dev/null || { echo "server failed, see /tmp/server_bench.log"; exit 1; }
    sleep 1
done

python3 -I "$DIR/bench_api.py" http://127.0.0.1:$PORT model 1
