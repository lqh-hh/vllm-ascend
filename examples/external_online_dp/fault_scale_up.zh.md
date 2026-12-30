# MegaMoe 单机四卡故障缩容与扩容

从四卡推理开始，终止 DP0 的 worker，缩到三卡后验证推理，再补回 DP0。**DP1、DP2、DP3 全程保持运行，两次指令都只发给这三个端点。**

## 1. 启动四卡

在运行服务的机器上打开一个 Bash 终端，按顺序执行下文命令。把开头四项换成自己的模型路径、本机通信 IP、对应网卡和四个空闲卡号。卡号按 DP0 到 DP3 的顺序填写，API 端口依次为 18608 到 18611。

```bash
MODEL=/data/models/Qwen3-30B-A3B-W8A8/
DP_IP=192.168.1.10
NIC=eth0
CARDS=(0 1 2 3)

LOG=$(mktemp -d "$PWD/ft-run.XXXXXX")
echo "日志目录 $LOG"

start_rank() {
    local rank=$1 joining=$2 log=$3
    ASCEND_RT_VISIBLE_DEVICES="${CARDS[$rank]}" \
    VLLM_HOST_IP="$DP_IP" HCCL_IF_IP="$DP_IP" HCCL_BUFFSIZE=512 \
    HCCL_SOCKET_IFNAME="$NIC" GLOO_SOCKET_IFNAME="$NIC" TP_SOCKET_IFNAME="$NIC" \
    VLLM_ELASTIC_EP_SCALE_UP_LAUNCH="$joining" \
    vllm serve "$MODEL" \
        --host 127.0.0.1 --port "$((18608 + rank))" --api-server-count 1 \
        --data-parallel-size 4 --data-parallel-size-local 1 --data-parallel-rank "$rank" \
        --data-parallel-address "$DP_IP" --data-parallel-rpc-port 29880 \
        --tensor-parallel-size 1 --enable-expert-parallel --quantization ascend \
        --max-num-batched-tokens 128 --max-num-seqs 128 --gpu-memory-utilization 0.7 \
        --enable-eplb --eplb-config.use_async true --eplb-config.num_redundant_experts 128 \
        --enable-elastic-ep --enable-fault-tolerance \
        --fault-tolerance-config '{"engine_recovery_timeout_sec":300}' \
        --additional-config '{"npu_op_timeout_seconds":15,"enable_fused_mc2":2}' \
        --cpu-distributed-timeout-seconds 60 --shutdown-timeout 45 \
        > "$LOG/$log.log" 2>&1 < /dev/null &
    api_pid[$rank]=$!
}

for rank in 0 1 2 3; do start_rank "$rank" 0 "dp$rank"; done
```

定义状态查询和推理验证命令。等四个日志都出现 `Application startup complete` 后，检查四个端点是否均为 `healthy`，每路回答是否包含 `Paris`。

```bash
ft_status() {
    local rank
    for rank in "$@"; do
        printf 'DP%s ' "$rank"
        curl --noproxy '*' -sS --max-time 3 \
            "http://127.0.0.1:$((18608 + rank))/v1/fault_tolerance/status"
        echo
    done
}

probe() (
    for rank in "$@"; do
        curl --noproxy '*' -sS --max-time 15 \
            "http://127.0.0.1:$((18608 + rank))/v1/completions" \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"$MODEL\",\"prompt\":\"The capital of France is\",\"max_tokens\":12,\"temperature\":0}" \
            -w "\nDP$rank HTTP %{http_code}\n" > "$LOG/probe-$rank.txt" &
    done
    wait
    for rank in "$@"; do cat "$LOG/probe-$rank.txt"; done
)

grep -H 'Application startup complete' "$LOG"/dp*.log
ft_status 0 1 2 3
probe 0 1 2 3
```

## 2. 模拟 DP0 故障

只终止本轮 DP0 服务的 worker，保留 API 进程。向另外三路发请求，触发故障检测。

```bash
python - "${api_pid[0]}" "${CARDS[0]}" <<'PY'
import sys
import psutil

api = psutil.Process(int(sys.argv[1]))
workers = [p for p in api.children(recursive=True) if "Worker_DP0_EP0" in p.name()]
if api.environ().get("ASCEND_RT_VISIBLE_DEVICES") != sys.argv[2] or len(workers) != 1:
    raise SystemExit("未唯一定位本轮 DP0 worker，已取消故障注入")
print("终止", workers[0])
workers[0].kill()
PY

probe 1 2 3
ft_status 1 2 3
```

此时推理可能超时或返回 503。若仍有端点为 `healthy`，重复执行 `probe 1 2 3` 和 `ft_status 1 2 3`。部分 rank 需等待约 60 秒的 Gloo 超时。**三路均为 `unhealthy` 后再缩容。**

## 3. 缩容到三卡

每次调用 `ft_apply` 都生成一个新的 `request_id`，把同一份请求并发发给 DP1、DP2、DP3。移除 DP0 时，用本机 IP 和空闲端口 29884 建立恢复用的 Store。

```bash
ft_apply() (
    local id body rank
    id=$(cat /proc/sys/kernel/random/uuid)
    body=$(printf '{"instruction":"%s","request_id":"%s","params":%s}' "$1" "$id" "$2")
    echo "$body"
    for rank in 1 2 3; do
        curl --noproxy '*' -sS --max-time 25 \
            "http://127.0.0.1:$((18608 + rank))/v1/fault_tolerance/apply" \
            -H 'Content-Type: application/json' -d "$body" \
            -w "\nDP$rank HTTP %{http_code}\n" > "$LOG/$1-$rank.txt" &
    done
    wait
    cat "$LOG/$1-"*.txt
)

ft_apply scale_down "{\"removed_dp_ranks\":[0],\"dp_master_ip\":\"$DP_IP\",\"dp_store_port\":29884}"
ft_status 1 2 3
```

HTTP 202 表示已受理。**只重复执行 `ft_status 1 2 3`，不要重复提交指令。** 三路的 `last_ft_request_id` 都应与本次请求 ID 一致。等三路均为 `ft_state=completed`、`status=healthy`，再验证三卡推理。

```bash
probe 1 2 3
grep -H 'Worker scale_down complete' "$LOG"/dp{1,2,3}.log
```

确认三路都答对，且日志显示 `dp_group_size=3`、`dead_ep_ranks=[0]`。停止旧 DP0 的 API 服务以释放端口，退出可能需要约 45 秒。

```bash
stop_ranks() {
    local rank pid
    local -a stopping=()
    jobs -pr > "$LOG/running.pids"
    for rank in "$@"; do
        pid=${api_pid[$rank]}
        if grep -Fxq "$pid" "$LOG/running.pids"; then
            kill -TERM "$pid" && stopping+=("$pid")
        fi
    done
    for pid in "${stopping[@]}"; do wait "$pid" || true; done
}
stop_ranks 0
```

## 4. 补回 DP0，恢复四卡

先向三路存活服务提交目标规模。这里填恢复后的总卡数 `4`。

```bash
ft_apply scale_up '{"new_data_parallel_size":4}'
ft_status 1 2 3
```

**三路的 `last_ft_request_id` 都匹配本次扩容请求，且 `ft_state=recovering` 时，立即启动新 DP0。** 扩容需要新 DP0 加入才能完成。下面第二个参数 `1` 仅为新进程开启 `VLLM_ELASTIC_EP_SCALE_UP_LAUNCH`，仍使用原来的卡、API 端口和 DP RPC 端口 29880。

```bash
start_rank 0 1 new_dp0
```

新 DP0 接收权重、预热并捕图。重复执行下面的查询，等待 DP1–3 本轮均为 `completed`，四路均为 `healthy`。新 DP0 只检查健康状态。

```bash
ft_status 0 1 2 3
```

最后验证四路推理。四路都返回 HTTP 200 且回答包含 `Paris`，日志显示 `MegaMoe restore committed` 和 `ep_size=4`，即完成 4→3→4。

```bash
probe 0 1 2 3
grep -H 'MegaMoe restore committed' "$LOG"/dp{1,2,3}.log "$LOG/new_dp0.log"
```

## 5. 结束测试

```bash
stop_ranks 0 1 2 3
```
