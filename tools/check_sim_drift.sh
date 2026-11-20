#!/usr/bin/env bash
# Fails when sim/drive/ differs from the reference simulator sources named in sim/REFERENCE_COMMIT.
#
#   tools/check_sim_drift.sh [reference_checkout]     (default: ../PufferDrive next to this repo)
#
# Compares every listed file byte for byte against the file at the recorded commit (git show <commit>:<path>),
# then against the checkout's working tree, and fails on any extra or missing file in sim/drive/.
# Read-only: never writes into the reference checkout.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
reference_root="${1:-${repo_root}/../PufferDrive}"
manifest="${repo_root}/sim/REFERENCE_COMMIT"

commit="$(awk '$1 == "commit" { print $2 }' "${manifest}")"
source_dir="$(awk '$1 == "source_dir" { print $2 }' "${manifest}")"
mapfile -t files < <(awk '$1 == "file" { print $2 }' "${manifest}")
if [[ -z "${commit}" || -z "${source_dir}" || ${#files[@]} -eq 0 ]]; then
    echo "check_sim_drift: malformed manifest ${manifest}" >&2
    exit 2
fi
if ! git -C "${reference_root}" cat-file -e "${commit}^{commit}" 2>/dev/null; then
    echo "check_sim_drift: ${reference_root} does not contain commit ${commit}" >&2
    exit 2
fi

drift_count=0
for file in "${files[@]}"; do
    local_path="${repo_root}/sim/drive/${file}"
    if [[ ! -f "${local_path}" ]]; then
        echo "MISSING  sim/drive/${file}"
        drift_count=$((drift_count + 1))
        continue
    fi
    if ! git -C "${reference_root}" show "${commit}:${source_dir}/${file}" | cmp -s - "${local_path}"; then
        echo "DIFFERS  sim/drive/${file} from ${commit}:${source_dir}/${file}"
        drift_count=$((drift_count + 1))
    fi
    if ! cmp -s "${reference_root}/${source_dir}/${file}" "${local_path}"; then
        echo "DIFFERS  sim/drive/${file} from the working tree ${reference_root}/${source_dir}/${file}"
        drift_count=$((drift_count + 1))
    fi
done
for local_path in "${repo_root}"/sim/drive/*; do
    name="$(basename "${local_path}")"
    if ! printf '%s\n' "${files[@]}" | grep -qx "${name}"; then
        echo "EXTRA    sim/drive/${name} is not listed in sim/REFERENCE_COMMIT"
        drift_count=$((drift_count + 1))
    fi
done

if [[ ${drift_count} -ne 0 ]]; then
    echo "check_sim_drift: ${drift_count} difference(s) against ${reference_root} at ${commit}" >&2
    exit 1
fi
echo "check_sim_drift: sim/drive matches ${commit} (${#files[@]} files)"
