#!/usr/bin/env bash
# Check the resolved graph, including transitive edges through bitnet-crossval.
set -euo pipefail
cd "$(dirname "$0")/../.."

check_spm() {
    local features="$1" expected="$2" tree actual=absent
    local -a args=(--locked -p xtask --no-default-features --prefix none --format '{p}')
    if [[ -n "$features" ]]; then
        args+=(--features "$features")
    fi
    tree=$(cargo tree "${args[@]}")
    if grep -q '^sentencepiece-sys ' <<<"$tree"; then
        actual=present
    fi
    printf 'xtask %s: sentencepiece-sys %s (expected %s)\n' "${features:-no features}" "$actual" "$expected"
    [[ "$actual" == "$expected" ]]
}

check_spm "" absent
check_spm inference absent
check_spm spm present
check_spm inference,spm present
check_spm crossval present
check_spm ffi present
