#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${QWEN4_MODELS_DIR:-$ROOT/models}"
BIN="$ROOT/target/release/qwen4-engine"
PROFILE="${QWEN4_PROFILE:-nvfp4_1gpu}"

MTP=""
MMPROJ=""
DEFAULT_GPUS=1
DEFAULT_MAX_SEQ=65536
DEFAULT_MTP_DRAFT=2
CUDA_DEV_PREFIX=""

case "$PROFILE" in
  unbound_moe_bf16_2gpu|unbound_bf16_2gpu|coder_bf16_2gpu)
    MODEL="$MODELS_DIR/unbound-v1.2-bf16/Qwen4-35B-A3B-Unbound-v1.2-MoE-from-BF16.nvfp4"
    MTP=""
    MMPROJ="$MODELS_DIR/unbound-v1.2-bf16/mmproj-BF16.gguf"
    DEFAULT_GPUS=2
    DEFAULT_MAX_SEQ=393216
    DEFAULT_MTP_DRAFT=3
    ;;
  unbound_nvfp4_1gpu|unbound_1gpu|unbound|coder|coder_1gpu)
    MODEL="$MODELS_DIR/unbound-v1.2-q8/Qwen4-35B-A3B-Unbound-v1.2.nvfp4"
    MTP=""
    MMPROJ="$MODELS_DIR/unbound-v1.2-q8/mmproj-BF16.gguf"
    DEFAULT_GPUS=1
    DEFAULT_MAX_SEQ=393216
    DEFAULT_MTP_DRAFT=2
    CUDA_DEV_PREFIX="CUDA_VISIBLE_DEVICES=0"
    ;;
  unbound_nvfp4_2gpu|unbound_2gpu|coder_2gpu)
    MODEL="$MODELS_DIR/unbound-v1.2-q8/Qwen4-35B-A3B-Unbound-v1.2.nvfp4"
    MTP=""
    MMPROJ="$MODELS_DIR/unbound-v1.2-q8/mmproj-BF16.gguf"
    DEFAULT_GPUS=2
    DEFAULT_MAX_SEQ=262144
    DEFAULT_MTP_DRAFT=3
    ;;
  unbound_q8_2gpu|coder_q8_2gpu)
    MODEL="$MODELS_DIR/unbound-v1.2-q8/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf"
    MTP=""
    MMPROJ="$MODELS_DIR/unbound-v1.2-q8/mmproj-BF16.gguf"
    DEFAULT_GPUS=2
    DEFAULT_MAX_SEQ=262144
    DEFAULT_MTP_DRAFT=2
    ;;
  unbound_q8_1gpu|coder_q8_1gpu)
    MODEL="$MODELS_DIR/unbound-v1.2-q8/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf"
    MTP=""
    MMPROJ="$MODELS_DIR/unbound-v1.2-q8/mmproj-BF16.gguf"
    DEFAULT_GPUS=1
    DEFAULT_MAX_SEQ=32768
    DEFAULT_MTP_DRAFT=0
    CUDA_DEV_PREFIX="CUDA_VISIBLE_DEVICES=0"
    ;;
  sc117_nvfp4_1gpu|sc117_1gpu|sc117)
    MODEL="$MODELS_DIR/sc117-ud-q8-k-xl/Qwen4-35B-A3B-SC117.nvfp4"
    MTP="$MODELS_DIR/sc117-ud-q8-k-xl/mtp-1207-from-BF16.nvfp4"
    MMPROJ="$MODELS_DIR/sc117-ud-q8-k-xl/mmproj-BF16.gguf"
    DEFAULT_GPUS=1
    DEFAULT_MAX_SEQ=262144
    DEFAULT_MTP_DRAFT=2
    CUDA_DEV_PREFIX="CUDA_VISIBLE_DEVICES=0"
    ;;
  sc117_nvfp4_2gpu|sc117_2gpu)
    MODEL="$MODELS_DIR/sc117-ud-q8-k-xl/Qwen4-35B-A3B-SC117.nvfp4"
    MTP="$MODELS_DIR/sc117-ud-q8-k-xl/mtp-1207-from-BF16.nvfp4"
    MMPROJ="$MODELS_DIR/sc117-ud-q8-k-xl/mmproj-BF16.gguf"
    DEFAULT_GPUS=2
    DEFAULT_MAX_SEQ=262144
    DEFAULT_MTP_DRAFT=3
    ;;
  sc117_ud_q8_2gpu|sc117_q8_2gpu)
    MODEL="$MODELS_DIR/sc117-ud-q8-k-xl/Qwen4-35B-A3B-abliterated-UD-Q8_K_XL-00001-of-00002.gguf"
    MTP=""
    MMPROJ="$MODELS_DIR/sc117-ud-q8-k-xl/mmproj-BF16.gguf"
    DEFAULT_GPUS=2
    DEFAULT_MAX_SEQ=262144
    DEFAULT_MTP_DRAFT=2
    ;;
  ud_iq4_xs_1gpu|iq4_1gpu|1gpu|q4_1gpu)
    MODEL="$MODELS_DIR/qwen4-35b-a3b-ud-iq4-xs/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    MTP=""
    MMPROJ="$MODELS_DIR/qwen4-35b-a3b-ud-iq4-xs/mmproj-BF16.gguf"
    DEFAULT_GPUS=1
    DEFAULT_MAX_SEQ=262144
    DEFAULT_MTP_DRAFT=2
    CUDA_DEV_PREFIX="CUDA_VISIBLE_DEVICES=0"
    ;;
  ud_iq4_xs_q8mtp_1gpu|iq4_q8_1gpu)
    MODEL="$MODELS_DIR/qwen4-35b-a3b-ud-iq4-xs/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    MTP="$MODELS_DIR/qwen4-35b-a3b-ud-iq4-xs/mtp-Qwen4-35B-A3B-Q8_0.gguf"
    MMPROJ="$MODELS_DIR/qwen4-35b-a3b-ud-iq4-xs/mmproj-BF16.gguf"
    DEFAULT_GPUS=1
    DEFAULT_MAX_SEQ=32768
    DEFAULT_MTP_DRAFT=2
    CUDA_DEV_PREFIX="CUDA_VISIBLE_DEVICES=0"
    ;;
  nvfp4_1gpu|uncensored_1gpu)
    MODEL="$MODELS_DIR/qwen4-35b-a3b-uncensored/nvfp4/Qwen4-35B-A3B-Uncensored-from-BF16.nvfp4"
    MTP="$MODELS_DIR/qwen4-35b-a3b-uncensored/nvfp4/mtp-MoE-from-BF16.nvfp4"
    MMPROJ="$MODELS_DIR/qwen4-35b-a3b-uncensored/q8_0/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf"
    DEFAULT_GPUS=1
    DEFAULT_MAX_SEQ=262144
    DEFAULT_MTP_DRAFT=2
    CUDA_DEV_PREFIX="CUDA_VISIBLE_DEVICES=0"
    ;;
  ud_q4_k_xl_1gpu|q4_xl_1gpu)
    MODEL="$MODELS_DIR/qwen4-35b-a3b-ud-q4-k-xl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    MTP=""
    MMPROJ="$MODELS_DIR/qwen4-35b-a3b-ud-q4-k-xl/mmproj-BF16.gguf"
    DEFAULT_GPUS=1
    DEFAULT_MAX_SEQ=32768
    DEFAULT_MTP_DRAFT=3
    CUDA_DEV_PREFIX="CUDA_VISIBLE_DEVICES=0"
    ;;
  ud_q4_k_xl|q4|unsloth)
    MODEL="$MODELS_DIR/qwen4-35b-a3b-ud-q4-k-xl/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    MTP="$MODELS_DIR/qwen4-35b-a3b-ud-q4-k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf"
    MMPROJ="$MODELS_DIR/qwen4-35b-a3b-ud-q4-k-xl/mmproj-BF16.gguf"
    DEFAULT_GPUS=2
    DEFAULT_MAX_SEQ=262144
    DEFAULT_MTP_DRAFT=3
    ;;
  nvfp4_uncensored|nvfp4|uncensored)
    MODEL="$MODELS_DIR/qwen4-35b-a3b-uncensored/nvfp4/Qwen4-35B-A3B-Uncensored-from-BF16.nvfp4"
    MTP="$MODELS_DIR/qwen4-35b-a3b-uncensored/nvfp4/mtp-MoE-from-BF16.nvfp4"
    MMPROJ="$MODELS_DIR/qwen4-35b-a3b-uncensored/q8_0/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf"
    DEFAULT_GPUS=2
    DEFAULT_MAX_SEQ=262144
    DEFAULT_MTP_DRAFT=3
    ;;
  *)
    echo "Unknown QWEN4_PROFILE='$PROFILE' (use unbound_moe_bf16_2gpu, unbound_nvfp4_1gpu, unbound_nvfp4_2gpu, unbound_q8_2gpu, unbound_q8_1gpu, sc117_nvfp4_1gpu, sc117_nvfp4_2gpu, sc117_ud_q8_2gpu, ud_iq4_xs_1gpu, ud_iq4_xs_q8mtp_1gpu, nvfp4_1gpu, ud_q4_k_xl_1gpu, ud_q4_k_xl, or nvfp4_uncensored)" >&2
    exit 1
    ;;
esac

BIND="${QWEN4_BIND:-0.0.0.0:8890}"
GPUS="${QWEN4_GPUS:-$DEFAULT_GPUS}"
MAX_SEQ="${QWEN4_MAX_SEQ:-$DEFAULT_MAX_SEQ}"
MTP_DRAFT="${QWEN4_MTP_DRAFT:-$DEFAULT_MTP_DRAFT}"
PIDFILE="$ROOT/server.pid"
LOGFILE="$ROOT/server.log"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  CUDA_DEV_PREFIX="CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
fi

cmd="${1:-status}"

is_running() {
  [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null
}

case "$cmd" in
  start)
    if is_running; then
      echo "qwen4-engine server already running (PID $(cat "$PIDFILE"))"
      exit 0
    fi
    rm -f "$PIDFILE"
    ARGS=(serve --model "$MODEL" --mtp-draft "$MTP_DRAFT" --gpus "$GPUS" --max-seq "$MAX_SEQ" --bind "$BIND")
    if [[ -n "$MTP" ]]; then
      ARGS+=(--mtp "$MTP")
    fi
    if [[ -n "$MMPROJ" ]]; then
      ARGS+=(--mmproj "$MMPROJ")
    fi
    CMD_STR=$(printf "%q " "$BIN" "${ARGS[@]}")
    setsid -f bash -c "exec ${CUDA_DEV_PREFIX:+env $CUDA_DEV_PREFIX} $CMD_STR >\"$LOGFILE\" 2>&1 < /dev/null"
    sleep 1
    pid=$(pgrep -n -f "qwen4-engine serve" || true)
    if [[ -n "$pid" ]]; then
      echo "$pid" > "$PIDFILE"
      echo "Started qwen4-engine server (PID $pid, profile=$PROFILE, gpus=$GPUS, max_seq=$MAX_SEQ) on $BIND"
    else
      echo "Failed to start server; check $LOGFILE" >&2
      exit 1
    fi
    ;;
  stop)
    if is_running; then
      pid="$(cat "$PIDFILE")"
      kill "$pid" 2>/dev/null || true
      sleep 1
      kill -9 "$pid" 2>/dev/null || true
      rm -f "$PIDFILE"
      echo "Stopped PID $pid"
    else
      pkill -f "qwen4-engine serve" 2>/dev/null || true
      rm -f "$PIDFILE"
      echo "Stopped"
    fi
    ;;
  restart)
    "$0" stop
    "$0" start
    ;;
  status)
    if is_running; then
      echo "RUNNING (PID $(cat "$PIDFILE"))"
    else
      echo "STOPPED"
    fi
    ;;
  logs)
    tail -n 60 "$LOGFILE"
    ;;
  *)
    echo "Usage: $0 {start|stop|restart|status|logs}"
    exit 1
    ;;
esac
