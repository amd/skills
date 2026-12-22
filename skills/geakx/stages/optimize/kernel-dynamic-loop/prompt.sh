#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
: "${PROMPT_OUT:?}" "${TASK_DIR:?}" "${RUN_DIR:?}" "${EVAL_DIR:?}" "${WORK_ROOT:?}"
: "${K:?}" "${ATTEMPT:?}" "${ATTEMPT_CAP:?}" "${GPU_IDS:?}" "${KERNEL_SRC_ALL:?}"
: "${MIN_IMPROVE:?}" "${MEASURE_TIMEOUT:?}" "${BEST_SPEEDUP:?}" "${KEEP_THRESHOLD:?}"
METHOD_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEAK_ROOT="${GEAK_ROOT:-$(cd "$METHOD_ROOT/../../../.." && pwd)}"
handoff_note=
if [[ $ATTEMPT_CAP =~ ^[0-9]{1,9}$ ]]; then
    window_seconds=$((10#$ATTEMPT_CAP))
    credit_file="$WORK_ROOT/state/$K.credit"
    if [[ ${TARGET:-} =~ ^[0-9]{1,9}$ && -r $credit_file ]] &&
       read -r credited < "$credit_file" && [[ $credited =~ ^[0-9]{1,9}$ ]]; then
        remaining=$((10#$TARGET - 10#$credited))
        if (( remaining < window_seconds )); then
            window_seconds=$((remaining > 0 ? remaining : 0))
        fi
    fi
    printf -v prompt_epoch '%(%s)T' -1
    TZ=UTC0 printf -v handoff_note '\nThis call ends at about %(%Y-%m-%d %H:%M:%S UTC)T. Check date -u before starting a long probe and finish it before handoff.' "$((prompt_epoch + window_seconds))"
fi
cat > "$PROMPT_OUT" <<EOF
Use $METHOD_ROOT/SKILL.md to optimize the declared kernel sources in this session.
Use these supplied values when invoking tools; do not assume they are shell exports.

TASK_DIR: $TASK_DIR
KERNEL_SRC_ALL: $KERNEL_SRC_ALL
RUN_DIR: $RUN_DIR
EVAL_DIR: $EVAL_DIR
WORK_ROOT: $WORK_ROOT
Source / native-entry tools: $GEAK_ROOT/geakx/engine/campaign
Worker status: $WORK_ROOT/state/$K.status.json
Prior handoff: $RUN_DIR/HANDOFF.md
ATTEMPT: $ATTEMPT
ATTEMPT_CAP (this method-call window, seconds): $ATTEMPT_CAP$handoff_note
MEASURE_TIMEOUT (outer measurement hard timeout, seconds): $MEASURE_TIMEOUT
GPU_IDS (complete assigned logical set): $GPU_IDS
BUDGET (maximum directions this attempt): ${BUDGET:-choose as many as you can test before handoff}
MIN_IMPROVE (relative inner-incumbent gain): $MIN_IMPROVE
BEST_SPEEDUP (worker-accepted, using its measurement hook and reference): $BEST_SPEEDUP
KEEP_THRESHOLD (outer baseline-relative gate): $KEEP_THRESHOLD

The parent owns KEEP, cumulative credit and cold verification. Read its current
acceptance rule; do not infer an incremental KEEP rule from the baseline-relative gate.
Judge the caller's target with its declared scoring rule and matching reference
receipt. Once focused native checks support a complete candidate, place its exact source in
$TASK_DIR/kernel_src. Try further variants on scratch copies. A timed-out call also hands
the editable tree to the worker for its full native test. If a supported input breaks the
caller's numerical tolerance, restore the fallback and check the repair on that input.
Use an inner full run when debugging a specific native failure
or when the caller explicitly asks. Resume from the worker's acceptance receipt.

${EXTRA_STEER:-}
EOF

# A caller can render feedback after the worker has selected the source for this attempt.
if [[ -n ${KERNEL_FEEDBACK_COMMAND:-} ]]; then
  if report=$("$KERNEL_FEEDBACK_COMMAND"); then
    printf '\n%s\n' "$report" >> "$PROMPT_OUT"
  else
    printf '\nRead the last worker decision and its measurement in %s/logs/%s/worker.log.\n' "$WORK_ROOT" "$K" >> "$PROMPT_OUT"
  fi
elif [[ -n ${KERNEL_FEEDBACK_FILE:-} && -s "$KERNEL_FEEDBACK_FILE" ]]; then
  {
    printf '\nCurrent-run score report\n'
    cat -- "$KERNEL_FEEDBACK_FILE"
  } >> "$PROMPT_OUT"
fi
