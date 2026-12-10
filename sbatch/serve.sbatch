#!/usr/bin/env bash
#SBATCH --job-name=glm53-serve
#SBATCH --account=csstaff
#SBATCH --partition=normal
#SBATCH --ntasks-per-node=1
##SBATCH --cpus-per-task=288
##SBATCH --gres=gpu:4
#SBATCH --time=04:00:00
#SBATCH --exclusive
#SBATCH --output=logs/serve-%j.out
#SBATCH --error=logs/serve-%j.err

# Slurm copies this script into its spool. Never derive paths from $0 or BASH_SOURCE:
# SLURM_SUBMIT_DIR is the directory from which sbatch was invoked. Submit through
# scripts/submit-serve.py so the scenario determines the allocation before this
# script starts.
#
# SCENARIO selects config/scenarios/<name>.json; components compose with '+'.
set -euo pipefail

# No core dumps: a crashed GPU process writes several GB each into the working directory, the
# repository root under $HOME (job 5521353: 5 x 8 GB). Slurm passes this limit on to every srun task.
ulimit -c 0

# Emit one UTC timestamped orchestration line in the Slurm output.
status() {
  printf '[status %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

EXPECTED_NODES="${EXPECTED_NODES:?submit with scripts/submit-serve.py}"
case "${EXPECTED_NODES}" in
  0|*[!0-9]*) echo "invalid EXPECTED_NODES=${EXPECTED_NODES}" >&2; exit 2 ;;
esac
[[ "${SLURM_JOB_NUM_NODES:?missing Slurm allocation size}" == "${EXPECTED_NODES}" ]] || {
  echo "allocation has ${SLURM_JOB_NUM_NODES} nodes; scenario submission requested ${EXPECTED_NODES}" >&2
  exit 2
}

ROOT="$(realpath "${SLURM_SUBMIT_DIR:?submit this job from the repository root}")"
[[ -f "${ROOT}/config/platforms/cuda.env" && -f "${ROOT}/scripts/serve-worker.sh" ]] || {
  echo "SLURM_SUBMIT_DIR is not the repository root: ${ROOT}" >&2
  exit 2
}
cd "${ROOT}"

# All Python on the host (outside the container) runs through uv: the system
# python3 is 3.6 and cannot run these scripts. uv run --no-project resolves a
# managed interpreter (>= 3.12) without creating or requiring a venv.
command -v uv >/dev/null || {
  echo "uv is missing; install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 2
}
PY=(uv run --no-project --python 3.12 -- python)
"${PY[@]}" --version >/dev/null

PLATFORM="${PLATFORM:-cuda}"
PROFILE="${ROOT}/config/platforms/${PLATFORM}.env"
[[ -f "${PROFILE}" ]] || { echo "unsupported PLATFORM=${PLATFORM}" >&2; exit 2; }
# shellcheck source=/dev/null
source "${PROFILE}"

# The model profile comes after the platform profile, so it can pin its own image.
MODEL_PROFILE="${MODEL_PROFILE:-glm-5.3}"
MODEL_PROFILE_ENV="${ROOT}/config/models/${MODEL_PROFILE}.env"
[[ -f "${MODEL_PROFILE_ENV}" ]] || { echo "unknown MODEL_PROFILE=${MODEL_PROFILE}" >&2; exit 2; }
# shellcheck source=/dev/null
source "${MODEL_PROFILE_ENV}"
[[ "${MODEL_API}" == chat || "${MODEL_API}" == completions ]] || {
  echo "model profile ${MODEL_PROFILE} sets MODEL_API=${MODEL_API}; expected chat or completions" >&2
  exit 2
}
[[ "${MODEL_DIR}" = /* ]] || MODEL_DIR="${ROOT}/${MODEL_DIR}"

RUNTIME_BACKEND="${RUNTIME_BACKEND:-container}"
# Slurm's --uenv-passthrough=ignore strips reserved UENV_* variables from the submission
# environment, so the wrapper transports the selection under STACK_UENV_* names.
UENV_REF="${STACK_UENV_REF:-}"
UENV_VIEW="${STACK_UENV_VIEW:-}"
UENV_DIGEST=""

MODEL_SOURCE="${MODEL:-${MODEL_DIR}}"
[[ -d "${MODEL_SOURCE}" ]] || { echo "model directory is missing: ${MODEL_SOURCE}" >&2; exit 2; }
MODEL_SOURCE="$(realpath "${MODEL_SOURCE}")"
case "${MODEL_SOURCE}" in
  *[,:]*) echo "MODEL cannot contain ':' or ',': ${MODEL_SOURCE}" >&2; exit 2 ;;
esac

EDF="${EDF:-${ROOT}/${EDF_REL}}"
[[ -f "${EDF}" ]] || { echo "missing EDF environment source: ${EDF}" >&2; exit 2; }

case "${RUNTIME_BACKEND}" in
  container)
    IMAGE_DIGEST="$("${PY[@]}" "${ROOT}/scripts/resolve-image-digest.py" "${IMAGE_REF}")"
    MODEL_CONTAINER="${MODEL_CONTAINER:?model profile ${MODEL_PROFILE} did not set MODEL_CONTAINER}"
    [[ "${MODEL_CONTAINER}" = /* && "${MODEL_CONTAINER}" != "/" ]] || {
      echo "MODEL_CONTAINER must be an absolute non-root path: ${MODEL_CONTAINER}" >&2
      exit 2
    }
    case "${MODEL_CONTAINER}" in
      *[,:]*) echo "MODEL_CONTAINER cannot contain ':' or ',': ${MODEL_CONTAINER}" >&2; exit 2 ;;
    esac
    MODEL="${MODEL_CONTAINER}"
    ;;
  uenv)
    [[ "${PLATFORM}" == "cuda" ]] || {
      echo "uenv runtime currently supports only PLATFORM=cuda" >&2
      exit 2
    }
    [[ -n "${UENV_REF}" ]] || { echo "UENV_REF is required for the uenv runtime" >&2; exit 2; }
    [[ -n "${UENV_VIEW}" ]] || { echo "UENV_VIEW is required for the uenv runtime" >&2; exit 2; }
    UENV_DIGEST="$("${PY[@]}" "${ROOT}/scripts/resolve-uenv-digest.py" "${UENV_REF}")"
    IMAGE_REF="uenv:${UENV_REF}"
    IMAGE_DIGEST="sha256:${UENV_DIGEST}"
    MODEL_CONTAINER=""
    MODEL="${MODEL_SOURCE}"
    JIT_CACHE_SEED_IMAGE_REFS=""
    ;;
  *)
    echo "invalid RUNTIME_BACKEND=${RUNTIME_BACKEND}; expected container or uenv" >&2
    exit 2
    ;;
esac

# The UCCL-EP overlay is built by hand against one container image (tools/build-uccl-overlay.sh).
# Its name carries the UCCL commit and the image digest, so after an image or commit change a
# missing build stops the job here instead of loading an overlay built for something else.
UCCL_OVERLAY=""
if [[ -n "${UCCL_OVERLAY_COMMIT:-}" && "${RUNTIME_BACKEND}" == "uenv" ]]; then
  status "UCCL overlay ${UCCL_OVERLAY_COMMIT:0:12} not used: it targets the container image, not the uenv"
elif [[ -n "${UCCL_OVERLAY_COMMIT:-}" ]]; then
  digest="${IMAGE_DIGEST#sha256:}"
  UCCL_OVERLAY="${UCCL_OVERLAY_ROOT:?UCCL_OVERLAY_ROOT is required with UCCL_OVERLAY_COMMIT}/uccl-${UCCL_OVERLAY_COMMIT:0:12}-${digest:0:12}"
  [[ -f "${UCCL_OVERLAY}/overlay.json" ]] || {
    echo "no UCCL overlay for commit ${UCCL_OVERLAY_COMMIT:0:12} and image ${digest:0:12}: ${UCCL_OVERLAY}" >&2
    echo "build it with tools/build-uccl-overlay.sh, or set UCCL_OVERLAY_COMMIT= to use the image UCCL" >&2
    exit 2
  }
  UCCL_OVERLAY="$(realpath "${UCCL_OVERLAY}")"
  case "${UCCL_OVERLAY}" in
    *[,:]*) echo "UCCL overlay path cannot contain ':' or ',': ${UCCL_OVERLAY}" >&2; exit 2 ;;
  esac
fi

# A vLLM build as a Python overlay (a model profile's VLLM_OVERLAY: a folder with vllm/ and its
# dist-info, built against IMAGE_REF), ahead of the image's vLLM. The runtime patches target the
# image's vLLM, so a profile with an overlay sets RUNTIME_PATCHES= (empty).
VLLM_OVERLAY="${VLLM_OVERLAY:-}"
if [[ -n "${VLLM_OVERLAY}" ]]; then
  [[ "${RUNTIME_BACKEND}" == "container" ]] || { echo "VLLM_OVERLAY needs the container runtime" >&2; exit 2; }
  [[ -f "${VLLM_OVERLAY}/vllm/__init__.py" ]] || { echo "no vLLM overlay at ${VLLM_OVERLAY}" >&2; exit 2; }
  VLLM_OVERLAY="$(realpath "${VLLM_OVERLAY}")"
  case "${VLLM_OVERLAY}" in
    *[,:]*) echo "vLLM overlay path cannot contain ':' or ',': ${VLLM_OVERLAY}" >&2; exit 2 ;;
  esac
fi

SCENARIO="${SCENARIO:-baseline}"
BENCHER_PROJECT="${BENCHER_PROJECT:-glm-5-3-inference}"
case "${PLATFORM}" in
  cuda) BENCHER_TESTBED="${BENCHER_TESTBED:-alps-gh200}" ;;
  rocm) BENCHER_TESTBED="${BENCHER_TESTBED:-alps-mi300a}" ;;
esac

LOGROOT="${LOGROOT:-${ROOT}/logs}"
RESULTS_ROOT="${RESULTS_ROOT:-${ROOT}/results}"
# Persistent cache for benchmark clients installed at run time (uv packages, AgentX traces).
# The EDF mounts the user's Ritom scratch, so the container sees the same path.
CLIENT_CACHE="${CLIENT_CACHE:-/ritom/scratch/cscs/${USER}/alps-vllm-benchmarks/client-cache}"
# Profiler traces (scripts/profiling.py): the torch profiler is armed in every server and records
# TORCH_PROFILE_STEPS steps per window after the measured passes. Traces are large, so they go to
# Ritom scratch; the run record stores their path relative to PROFILE_ROOT. TORCH_PROFILE=0 skips it.
PROFILE_ROOT="${PROFILE_ROOT:-/ritom/scratch/cscs/${USER}/alps-vllm-benchmarks/profiles}"
TORCH_PROFILE="${TORCH_PROFILE:-1}"
TORCH_PROFILE_STEPS="${TORCH_PROFILE_STEPS:-50}"
# The windows also record call stacks and input shapes (TORCH_PROFILE_STACKS), and vLLM profiles CUDA
# graph capture with each graph's eager warm-up (TORCH_PROFILE_CAPTURE; runtime patches vllm/0006 and
# 0007). With both, TraceLens (scripts/tracelens_report.py, after the suite) maps every kernel a graph
# replays to its op and shapes. Startup takes about 7 min longer (both capture passes are profiled) and
# the gzipped traces of a node and run grow from tens of MB to about 1 GB. 0 turns either off.
TORCH_PROFILE_STACKS="${TORCH_PROFILE_STACKS:-1}"
TORCH_PROFILE_CAPTURE="${TORCH_PROFILE_CAPTURE:-1}"
TRACELENS_CACHE="${TRACELENS_CACHE:-/ritom/scratch/cscs/${USER}/alps-vllm-benchmarks/tracelens}"
export PROFILE_ROOT TORCH_PROFILE TORCH_PROFILE_STEPS TORCH_PROFILE_STACKS TORCH_PROFILE_CAPTURE
# Step log (tools/vllm-step-log, scripts/steps.py): one JSON line per engine step for the whole
# run, beside the traces; benchmark.py cuts it into each pass and profile replay. STEP_LOG=0 skips it.
STEP_LOG="${STEP_LOG:-1}"
STEP_LOG_DIR="${PROFILE_ROOT}/run-${SLURM_JOB_ID}/steps"
export STEP_LOG STEP_LOG_DIR
LOGDIR="${LOGROOT}/run-${SLURM_JOB_ID}"
mkdir -p "${LOGDIR}" "${RESULTS_ROOT}"
SLURM_BATCH_SCRIPT="${LOGDIR}/submitted-batch-script.sbatch"
# BASH_SOURCE points at Slurm's immutable spool copy while this job is running.
# Archive those executed bytes; never use the spool path to locate the repository.
cp -- "${BASH_SOURCE[0]}" "${SLURM_BATCH_SCRIPT}"
status "job ${SLURM_JOB_ID} starting; submit_dir=${ROOT} logdir=${LOGDIR}"
# Stage timestamps for the run record (benchmark.py, job-event.py).
JOB_STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
export JOB_STARTED_AT
JOB_STAGE=setup
# On every exit, stop the serving steps (cleanup, once defined) and write
# ${LOGDIR}/job-event.json: the stage reached, its timestamps and, after a failure, the failure
# class and the log line that shows it. A job that fails before the benchmark has no other record.
finish() {
  local code=$?
  trap - EXIT
  if declare -F cleanup >/dev/null; then cleanup; fi
  "${PY[@]}" "${ROOT}/scripts/job-event.py" --logdir "${LOGDIR}" --log-root "${ROOT}/logs" \
    --stage "${JOB_STAGE}" --exit-code "${code}" || echo "job-event.py failed" >&2
  exit "${code}"
}
trap finish EXIT
SCENARIO_DIR="${LOGDIR}/scenario"
mkdir -p "${SCENARIO_DIR}"
EDF_ENV_FILE="${SCENARIO_DIR}/edf-environment.env"
"${PY[@]}" "${ROOT}/scripts/edf-environment.py" \
  --edf "${EDF}" \
  --output "${EDF_ENV_FILE}"
# shellcheck source=/dev/null
source "${EDF_ENV_FILE}"
JIT_CACHE_MODE="${JIT_CACHE_MODE:-readwrite}"
case "${JIT_CACHE_MODE}" in
  off|read|readwrite) ;;
  *) echo "invalid JIT_CACHE_MODE=${JIT_CACHE_MODE}; expected off, read, or readwrite" >&2; exit 2 ;;
esac
JIT_CACHE_ROOT="${JIT_CACHE_ROOT:-${ROOT}/.cache/jit}"
[[ "${JIT_CACHE_ROOT}" = /* ]] || JIT_CACHE_ROOT="${ROOT}/${JIT_CACHE_ROOT}"
JIT_CACHE_STAGING="${JIT_CACHE_ROOT}/staging/${SLURM_JOB_ID}"
JIT_CACHE_TRIGGER="${LOGDIR}/jit-cache.publish.trigger"
JIT_CACHE_LOCK_SECONDS="${JIT_CACHE_LOCK_SECONDS:-300}"
JIT_CACHE_BUNDLE_SECONDS="${JIT_CACHE_BUNDLE_SECONDS:-1800}"
JIT_CACHE_KEEP_GENERATIONS="${JIT_CACHE_KEEP_GENERATIONS:-3}"
mkdir -p "${JIT_CACHE_STAGING}"
rm -f "${JIT_CACHE_TRIGGER}"


mapfile -t NODES < <(scontrol show hostnames "${SLURM_JOB_NODELIST}" | sort)
HEAD_NODE="${NODES[0]}"
# benchmark.py records the node list in the run topology.
SLURM_NODELIST_EXPANDED="$(IFS=,; echo "${NODES[*]}")"
export SLURM_NODELIST_EXPANDED
HEAD_IP="$(getent hosts "${HEAD_NODE}" | awk 'NR == 1 {print $1}')"
JOB_STAGE=scenario
status "materializing scenario=${SCENARIO} platform=${PLATFORM}"
HEAD_IP="${HEAD_IP:-${HEAD_NODE}}"
# Addresses of all nodes in launch order; disaggregated roles coordinate from their own first node.
NODE_IPS=()
for node in "${NODES[@]}"; do
  node_ip="$(getent hosts "${node}" | awk 'NR == 1 {print $1}')"
  NODE_IPS+=("${node_ip:-${node}}")
done

GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
API_PORT="${API_PORT:-8000}"
DP_RPC_PORT="${DP_RPC_PORT:-13345}"

"${PY[@]}" "${ROOT}/scripts/scenario.py" \
  --scenario "${SCENARIO}" \
  --model-profile "${MODEL_PROFILE}" \
  --platform "${PLATFORM}" \
  --nodes "${SLURM_JOB_NUM_NODES}" \
  --gpus-per-node "${GPUS_PER_NODE}" \
  --model "${MODEL}" \
  --load-format "${LOAD_FORMAT}" \
  --head-ip "${HEAD_IP}" \
  --node-ips "$(IFS=,; echo "${NODE_IPS[*]}")" \
  --api-port "${API_PORT}" \
  --dp-rpc-port "${DP_RPC_PORT}" \
  --output-dir "${SCENARIO_DIR}"
status "scenario materialized; config=${SCENARIO_DIR}/scenario.json"

# shellcheck source=/dev/null
source "${SCENARIO_DIR}/scenario.env"

if [[ "${SERVING_MODE}" == "single" ]]; then
  BASE_URL="http://${HEAD_IP}:${API_PORT}"
else
  BASE_URL="http://${HEAD_IP}:${PROXY_PORT}"
fi

export ROOT MODEL MODEL_SOURCE MODEL_CONTAINER EDF PLATFORM IMAGE_REF IMAGE_DIGEST LOGDIR HEAD_IP API_PORT DP_RPC_PORT SCENARIO_ID
export RUNTIME_BACKEND UENV_REF UENV_VIEW UENV_DIGEST EDF_ENV_NAMES UCCL_OVERLAY VLLM_OVERLAY RUNTIME_PATCHES
export SCENARIO_ENV="${SCENARIO_DIR}/scenario.env"
export SCENARIO_RESOLVED="${SCENARIO_DIR}/scenario.json"
export SCENARIO_VLLM_CONFIG_DIR SCENARIO_ENV_NAMES
export MODEL_REPO="${MODEL_REPO:?model profile ${MODEL_PROFILE} did not set MODEL_REPO}"
export MODEL_PROFILE MODEL_API
export MODEL_REVISION="${MODEL_REVISION:-}"
export GPUS_PER_NODE
export HF_HUB_OFFLINE=1
export JIT_CACHE_MODE JIT_CACHE_ROOT JIT_CACHE_STAGING JIT_CACHE_TRIGGER
export JIT_CACHE_LOCK_SECONDS JIT_CACHE_BUNDLE_SECONDS JIT_CACHE_KEEP_GENERATIONS
export JIT_CACHE_SEED_IMAGE_REFS="${JIT_CACHE_SEED_IMAGE_REFS:-}"

ENVVARS="ROOT,MODEL,MODEL_REPO,MODEL_REVISION,PLATFORM,IMAGE_REF,IMAGE_DIGEST,RUNTIME_BACKEND,UENV_REF,UENV_VIEW,UENV_DIGEST,UCCL_OVERLAY,VLLM_OVERLAY,RUNTIME_PATCHES,LOAD_FORMAT,LOGDIR,HEAD_IP,API_PORT,DP_RPC_PORT,SCENARIO_ID,SCENARIO_ENV,SCENARIO_RESOLVED,SCENARIO_VLLM_CONFIG_DIR,SCENARIO_ENV_NAMES,GPUS_PER_NODE,HF_HUB_OFFLINE,JIT_CACHE_MODE,JIT_CACHE_ROOT,JIT_CACHE_STAGING,JIT_CACHE_TRIGGER,JIT_CACHE_LOCK_SECONDS,JIT_CACHE_BUNDLE_SECONDS,JIT_CACHE_KEEP_GENERATIONS,JIT_CACHE_SEED_IMAGE_REFS,${EDF_ENV_NAMES},${SCENARIO_ENV_NAMES}"

echo "platform=${PLATFORM} runtime=${RUNTIME_BACKEND} stack=${IMAGE_REF} digest=${IMAGE_DIGEST}"
if [[ "${RUNTIME_BACKEND}" == "container" ]]; then
  echo "nodes=${NODES[*]} head=${HEAD_NODE} (${HEAD_IP}) model=${MODEL_SOURCE}:${MODEL_CONTAINER}:ro"
else
  echo "nodes=${NODES[*]} head=${HEAD_NODE} (${HEAD_IP}) model=${MODEL_SOURCE} view=${UENV_VIEW}"
fi
echo "model=${MODEL_PROFILE} api=${MODEL_API} scenario=${SCENARIO_ID} mode=${SERVING_MODE} TP=${TP_SIZE} all2all=${ALL2ALL}"
echo "uccl=${UCCL_OVERLAY:-image} vllm=${VLLM_OVERLAY:-image}"

WORKER_ARGS=(
  --distribution=block:cyclic
  --cpu-bind=none
  --export="ALL,${ENVVARS}"
  --network=disable_rdzv_get
  --mpi=pmix
)
if [[ "${RUNTIME_BACKEND}" == "container" ]]; then
  WORKER_ARGS+=(--container-env="${ENVVARS}" --environment="${EDF}")
  OVERLAY_MOUNTS=()
  for overlay in "${UCCL_OVERLAY}" "${VLLM_OVERLAY}"; do
    [[ -z "${overlay}" ]] || OVERLAY_MOUNTS+=("${overlay}:${overlay}:ro")
  done
  [[ ${#OVERLAY_MOUNTS[@]} -eq 0 ]] || WORKER_ARGS+=(--container-mounts="$(IFS=,; echo "${OVERLAY_MOUNTS[*]}")")
else
  WORKER_ARGS+=(--uenv="${UENV_REF}" --view="${UENV_VIEW}")
fi

JOB_STAGE=serving
SERVE_PIDS=()

# Launch the serving tasks, one per node.
if [[ "${SERVING_MODE}" == "single" ]]; then
  srun --overlap \
    "${WORKER_ARGS[@]}" \
    -u /usr/bin/env DEPLOYMENT_ROLE=single /bin/bash "${ROOT}/scripts/serve-worker.sh" &
  SERVE_PIDS+=("$!")
  status "serving launched; role=single nodes=all step_pid=$!"
else
  # Prefill and decode run in one srun step, so they share the step's Slingshot VNI and their
  # CXI KV transfers reach each other. Separate steps get separate VNIs (VNI_NOT_FOUND), this
  # system offers no job VNI (job_vni=none), and heterogeneous steps (srun A : B) crash srun
  # together with --environment. --multi-prog gives the first PREFILL_NODES tasks the prefill
  # role and the rest decode; with one task per node, task i runs on the i-th allocated node,
  # the order the scenario used for each role's coordinator address. Task ranks are global, so
  # ROLE_TASK_OFFSET turns them into role-local node ranks.
  PREFILL_COUNT="${PREFILL_NODES:?}"
  TOTAL_COUNT=$((PREFILL_COUNT + ${DECODE_NODES:?}))
  (( TOTAL_COUNT == ${#NODES[@]} )) || {
    echo "PD roles need ${TOTAL_COUNT} nodes, allocation has ${#NODES[@]}" >&2
    exit 2
  }
  ROLES_CONF="${SCENARIO_DIR}/srun-roles.conf"
  WORKER="/bin/bash ${ROOT}/scripts/serve-worker.sh"
  printf '%s\n' \
    "0-$((PREFILL_COUNT - 1)) /usr/bin/env DEPLOYMENT_ROLE=prefill ROLE_TASK_OFFSET=0 ${WORKER}" \
    "${PREFILL_COUNT}-$((TOTAL_COUNT - 1)) /usr/bin/env DEPLOYMENT_ROLE=decode ROLE_TASK_OFFSET=${PREFILL_COUNT} ${WORKER}" \
    > "${ROLES_CONF}"
  srun --overlap "${WORKER_ARGS[@]}" \
    --nodes="${TOTAL_COUNT}" --ntasks="${TOTAL_COUNT}" --ntasks-per-node=1 \
    -u --multi-prog "${ROLES_CONF}" &
  SERVE_PIDS+=("$!")
  status "serving launched; prefill=${NODES[*]:0:${PREFILL_COUNT}} decode=${NODES[*]:${PREFILL_COUNT}} step_pid=$!"
fi

(( ${#SERVE_PIDS[@]} > 0 )) || { echo "no serving steps were launched" >&2; exit 2; }

PROXY_PID=""
if [[ "${SERVING_MODE}" == "disaggregated" ]]; then
  srun --overlap --nodes=1 --ntasks=1 --nodelist="${HEAD_NODE}" --cpus-per-task=8 \
    "${WORKER_ARGS[@]}" \
    -u /bin/bash "${ROOT}/scripts/proxy-worker.sh" &
  PROXY_PID=$!
  status "proxy launched; node=${HEAD_NODE} step_pid=${PROXY_PID}"
fi

# Terminate every serving step and the optional proxy.
cleanup() {
  if [[ -n "${PROXY_PID}" ]]; then
    kill "${PROXY_PID}" 2>/dev/null || true
    wait "${PROXY_PID}" 2>/dev/null || true
  fi
  kill "${SERVE_PIDS[@]}" 2>/dev/null || true
  wait "${SERVE_PIDS[@]}" 2>/dev/null || true
}
# finish (the EXIT trap) also calls cleanup.
trap cleanup TERM INT

# Check that all serving and proxy processes are still running.
serving_processes_alive() {
  local pid
  for pid in "${SERVE_PIDS[@]}"; do
    kill -0 "${pid}" 2>/dev/null || return 1
  done
  [[ -z "${PROXY_PID}" ]] || kill -0 "${PROXY_PID}" 2>/dev/null
}

# Wait for one serving endpoint to become healthy.
wait_for_health() {
  local url="$1" label="$2" ready=0
  status "readiness wait starting; label=${label} url=${url}"
  for attempt in $(seq 1 "${READY_ATTEMPTS:-480}"); do
    if ! serving_processes_alive; then
      echo "a serving or proxy step exited before ${label} readiness" >&2
      return 1
    fi
    if curl --silent --fail --max-time 5 "${url}/health" >/dev/null; then
      ready=1
      break
    fi
    sleep "${READY_INTERVAL_SECONDS:-15}"
    (( attempt % 4 != 0 )) || status \
      "readiness pending; label=${label} url=${url} attempts=${attempt}"
  done
  (( ready == 1 )) || { echo "${label} did not become ready; inspect ${LOGDIR}" >&2; return 1; }
}

JOB_STAGE=readiness
if [[ "${SERVING_MODE}" == "disaggregated" ]]; then
  wait_for_health "http://${PREFILL_HEAD_IP}:${PREFILL_API_PORT}" "prefill instance" || exit 1
  wait_for_health "http://${DECODE_HEAD_IP}:${DECODE_API_PORT}" "decode instance" || exit 1
  wait_for_health "${BASE_URL}" "proxy" || exit 1
else
  wait_for_health "${BASE_URL}" "server" || exit 1
fi

status "server ready; url=${BASE_URL}"
SERVER_READY_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
export SERVER_READY_AT
SMOKE_ARGS=(
  --base-url "${BASE_URL}"
  --model "${SERVED_MODEL_NAME:?scenario did not define served-model-name}"
  --api "${MODEL_API}"
  --output "${LOGDIR}/completion.json"
)
if [[ -n "${SMOKE_INPUT_TOKENS:-}" ]]; then
  SMOKE_ARGS+=(--input-tokens "${SMOKE_INPUT_TOKENS}")
  SMOKE_ARGS+=(--max-tokens "${SMOKE_MAX_TOKENS:-16}")
fi
JOB_STAGE=smoke
status "smoke request starting"
"${PY[@]}" "${ROOT}/scripts/smoke-request.py" "${SMOKE_ARGS[@]}"
status "smoke request complete; output=${LOGDIR}/completion.json"
if [[ "${JIT_CACHE_MODE}" == "readwrite" && -z "${BENCHMARK_SUITE:-}" ]]; then
  # Benchmark jobs publish after their full-suite warmup. Jobs without a suite
  # have no later warmup boundary, so capture the smoke-initialized cache now.
  JOB_STAGE=jit-cache
  status "JIT cache publication starting after smoke"
  touch "${JIT_CACHE_TRIGGER}"
  JIT_CACHE_EXPECTED_BUNDLES="${SLURM_NNODES}"
  "${PY[@]}" "${ROOT}/scripts/jit-cache.py" publish \
    --staging "${JIT_CACHE_STAGING}" \
    --output "${LOGDIR}/jit-cache-publication.json" \
    --expected-bundles "${JIT_CACHE_EXPECTED_BUNDLES}" \
    --strict
  status "JIT cache publication complete; output=${LOGDIR}/jit-cache-publication.json"
fi

if [[ -n "${BENCHMARK_SUITE:-}" ]]; then
  SUITE="${BENCHMARK_SUITE}"
  [[ "${SUITE}" = /* ]] || SUITE="${ROOT}/${SUITE}"
  [[ -f "${SUITE}" ]] || { echo "benchmark suite not found: ${SUITE}" >&2; exit 2; }
  JOB_STAGE=benchmark
  status "benchmark suite starting; suite=${SUITE}"
  srun --overlap --nodes=1 --ntasks=1 --nodelist="${HEAD_NODE}" --cpus-per-task=72 \
    "${WORKER_ARGS[@]}" \
    -u /usr/bin/env python3 "${ROOT}/scripts/benchmark.py" \
      --suite "${SUITE}" \
      --dataset-dir "${ROOT}/${DATASET_DIR:-datasets}" \
      --base-url "${BASE_URL}" \
      --model "${MODEL}" \
      --served-model-name "${SERVED_MODEL_NAME:?scenario did not define served-model-name}" \
      --model-profile "${MODEL_PROFILE}" \
      --api "${MODEL_API}" \
      --output-root "${RESULTS_ROOT}" \
      --platform "${PLATFORM}" \
      --image-ref "${IMAGE_REF}" \
      --image-digest "${IMAGE_DIGEST}" \
      --runtime-backend "${RUNTIME_BACKEND}" \
      --scenario-config "${SCENARIO_RESOLVED}" \
      --edf "${EDF}" \
      --logdir "${LOGDIR}" \
      --batch-script "${SLURM_BATCH_SCRIPT}" \
      --bencher-project "${BENCHER_PROJECT}" \
      --bencher-testbed "${BENCHER_TESTBED}" \
      --client-cache "${CLIENT_CACHE}"
  status "benchmark suite complete"
  PROFILE_RUN_DIR="${PROFILE_ROOT}/run-${SLURM_JOB_ID}"
  if [[ -d "${PROFILE_RUN_DIR}" ]]; then
    # Where each GPU's time went, per window (scripts/trace_summary.py): summary.json, with every
    # collective and labelled step in collectives.jsonl and steps.jsonl. A failed summary does not fail the job.
    srun --overlap --nodes=1 --ntasks=1 --nodelist="${HEAD_NODE}" --cpus-per-task=72 \
      "${WORKER_ARGS[@]}" -u /usr/bin/env python3 "${ROOT}/scripts/trace_summary.py" \
      "${PROFILE_RUN_DIR}" --output "${PROFILE_RUN_DIR}/summary.json" || status "trace summary failed"
    # Nsight Systems reports (nsys layer): export each to SQLite next to it, then the achieved
    # bandwidth and SM / tensor-core activity per GPU and kernel class (scripts/nsys_summary.py).
    if find "${PROFILE_RUN_DIR}" -name '*.nsys-rep' -print -quit | grep -q .; then
      srun --overlap --nodes=1 --ntasks=1 --nodelist="${HEAD_NODE}" --cpus-per-task=72 \
        "${WORKER_ARGS[@]}" -u /usr/bin/env python3 "${ROOT}/scripts/nsys_summary.py" \
        "${PROFILE_RUN_DIR}" --output "${PROFILE_RUN_DIR}/nsys-summary.json" || status "nsys summary failed"
    fi
    # TraceLens reports for every window (scripts/tracelens_report.py): per op and shape, with the
    # CUDA graphs resolved where capture traces exist, and per collective across the ranks, in
    # tracelens/. A failed report does not fail the job.
    "${ROOT}/scripts/tracelens_report.py" "${PROFILE_RUN_DIR}" --cache "${TRACELENS_CACHE}" \
      ${TRACELENS_GPU:+--gpu "${TRACELENS_GPU}"} \
      || status "TraceLens reports failed"
    # The windows write plain JSON, which flushes in about 0.4 s instead of 5 s; compress it now, and
    # the whole-run step log too (benchmark.py has cut its passes and replays into the run's raw/).
    # Files only: gzip refuses symlinks, and an error here would fail the job.
    find "${PROFILE_RUN_DIR}" -type f \( -name '*.pt.trace.json' -o -name 'steps-*.jsonl' \) -exec gzip -q {} +
  fi
  echo "benchmark complete"
elif [[ "${SMOKE_ONLY:-0}" == "1" ]]; then
  echo "smoke-only run complete"
else
  echo "server remains active until the job is cancelled"
  wait "${SERVE_PIDS[@]}"
fi
