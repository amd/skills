#!/usr/bin/env bash
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
measure=(bash "$(dirname "${BASH_SOURCE[0]}")/../measure.sh")
if [[ -n ${KERNEL_NATIVE_MEASUREMENT:-} ]]; then
  measure=("$KERNEL_NATIVE_MEASUREMENT")
fi
if [[ -z ${KERNEL_NATIVE_SCORE_ADAPTER:-} ]]; then
  exec "${measure[@]}"
fi

# The native gate owns correctness. A caller may score its successful receipt.
summary="$("${measure[@]}")" || exit $?
if [[ $summary == 'STATUS=1 SPEEDUP='* ]]; then
  printf '%s\n' "$summary" | "$KERNEL_NATIVE_SCORE_ADAPTER"
else
  printf '%s\n' "$summary"
fi
