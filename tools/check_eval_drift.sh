#!/usr/bin/env bash
# Fails when eval/ is not what its inventory eval/REFERENCE_COMMIT says it is.
#
#   tools/check_eval_drift.sh [reference_checkout]     (default: ../PufferDrive next to this repo)
#
# Checks, in this order:
#   1. the inventory's commit is the commit of sim/REFERENCE_COMMIT, and the simulator headers of eval/ are byte
#      for byte the ones in sim/drive/ (training and evaluation must run the same simulator);
#   2. every file under eval/ is listed, every listed file exists, and nothing under eval/ is a symbolic link
#      (build products and run outputs excepted, see IGNORED below);
#   3. against the reference checkout at that commit (git show <commit>:<path>, read-only):
#        file     is byte-identical to the reference's file
#        adapted  has a counterpart there and differs from it
#        replaced has a counterpart there and differs from it (written anew here under the same path)
#        added    has no counterpart there
# Steps 1 and 2 need no reference checkout. Without one (or without the commit in it) the script stops after
# step 2 with exit code 2, like tools/check_sim_drift.sh.
set -euo pipefail
# git only reads the reference checkout (cat-file, show); no optional lock either (CLAUDE.md: every git call there)
export GIT_OPTIONAL_LOCKS=0

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
reference_root="${1:-${repo_root}/../PufferDrive}"
eval_root="${repo_root}/eval"
manifest="${eval_root}/REFERENCE_COMMIT"
SIM_HEADER_DIR="opengigaflow/ocean/drive"

commit="$(awk '$1 == "commit" { print $2 }' "${manifest}")"
sim_commit="$(awk '$1 == "commit" { print $2 }' "${repo_root}/sim/REFERENCE_COMMIT")"
mapfile -t verbatim_files < <(awk '$1 == "file" { print $2 }' "${manifest}")
mapfile -t adapted_files < <(awk '$1 == "adapted" || $1 == "replaced" { print $2 }' "${manifest}")
mapfile -t added_files < <(awk '$1 == "added" { print $2 }' "${manifest}")
if [[ -z "${commit}" || ${#verbatim_files[@]} -eq 0 ]]; then
    echo "check_eval_drift: malformed inventory ${manifest}" >&2
    exit 2
fi
unknown_lines="$(grep -vE '^(#|commit |file |adapted |replaced |added |$)' "${manifest}" || true)"
if [[ -n "${unknown_lines}" ]]; then
    echo "check_eval_drift: lines of ${manifest} that are none of commit, file, adapted, replaced, added:" >&2
    echo "${unknown_lines}" >&2
    exit 2
fi

drift_count=0
report() {
    echo "$1"
    drift_count=$((drift_count + 1))
}

# ---- 1. the same simulator as the trainer
if [[ "${commit}" != "${sim_commit}" ]]; then
    report "COMMIT   eval/REFERENCE_COMMIT names ${commit}, sim/REFERENCE_COMMIT names ${sim_commit}"
fi
mapfile -t sim_headers < <(awk '$1 == "file" { print $2 }' "${repo_root}/sim/REFERENCE_COMMIT")
for header in "${sim_headers[@]}"; do
    if ! cmp -s "${repo_root}/sim/drive/${header}" "${eval_root}/${SIM_HEADER_DIR}/${header}"; then
        report "DIFFERS  eval/${SIM_HEADER_DIR}/${header} from sim/drive/${header}"
    fi
    if ! printf '%s\n' "${verbatim_files[@]}" | grep -qxF "${SIM_HEADER_DIR}/${header}"; then
        report "STATUS   eval/${SIM_HEADER_DIR}/${header} must be listed as file (verbatim), like sim/drive/${header}"
    fi
done

# ---- 2. the inventory is complete
# IGNORED: what building and running the evaluation leaves behind (also in .gitignore).
IGNORED=(-name __pycache__ -o -name .pytest_cache -o -name '*.egg-info' -o -path ./build -o -path ./experiments
         -o -path ./.cache -o -path ./.venv)
mapfile -t present_files < <(cd "${eval_root}" && find . \( "${IGNORED[@]}" \) -prune -o \
    -type f ! -name '*.so' ! -name '*.pyc' -print | sed 's|^\./||' | LC_ALL=C sort)
# A link is no file of the inventory, and what it leads to is not checked: the copy must hold its files itself.
while read -r path; do
    [[ -z "${path}" ]] || report "LINK     eval/${path} is a symbolic link (to $(readlink "${eval_root}/${path}")); copy the file instead"
done < <(cd "${eval_root}" && find . \( "${IGNORED[@]}" \) -prune -o -type l -print | sed 's|^\./||' | LC_ALL=C sort)
listed_files="$(printf '%s\n' "${verbatim_files[@]}" "${adapted_files[@]}" "${added_files[@]}" | LC_ALL=C sort)"
duplicate_entries="$(echo "${listed_files}" | uniq -d)"
if [[ -n "${duplicate_entries}" ]]; then
    while read -r path; do report "TWICE    eval/${path} is listed more than once"; done <<< "${duplicate_entries}"
fi
while read -r path; do
    [[ -z "${path}" ]] || report "EXTRA    eval/${path} is not listed in eval/REFERENCE_COMMIT"
done < <(LC_ALL=C comm -23 <(printf '%s\n' "${present_files[@]}") <(echo "${listed_files}" | uniq))
while read -r path; do
    [[ -z "${path}" ]] || report "MISSING  eval/${path} is listed in eval/REFERENCE_COMMIT"
done < <(LC_ALL=C comm -13 <(printf '%s\n' "${present_files[@]}") <(echo "${listed_files}" | uniq))

# ---- 3. against the reference at the commit
if ! git -C "${reference_root}" cat-file -e "${commit}^{commit}" 2>/dev/null; then
    echo "check_eval_drift: ${reference_root} does not contain commit ${commit}; ${drift_count} difference(s) in the" \
         "checks that need no reference" >&2
    exit 2
fi
in_reference() { git -C "${reference_root}" cat-file -e "${commit}:$1" 2>/dev/null; }
for path in "${verbatim_files[@]}"; do
    [[ -f "${eval_root}/${path}" ]] || continue  # reported as MISSING above
    if ! in_reference "${path}"; then
        report "ORIGIN   eval/${path} is listed as file, but ${commit}:${path} does not exist"
    elif ! git -C "${reference_root}" show "${commit}:${path}" | cmp -s - "${eval_root}/${path}"; then
        report "DIFFERS  eval/${path} from ${commit}:${path} (list it as adapted and describe the change in eval/README.md)"
    fi
done
for path in "${adapted_files[@]}"; do
    [[ -f "${eval_root}/${path}" ]] || continue
    if ! in_reference "${path}"; then
        report "ORIGIN   eval/${path} is listed as adapted or replaced, but ${commit}:${path} does not exist (list it as added)"
    elif git -C "${reference_root}" show "${commit}:${path}" | cmp -s - "${eval_root}/${path}"; then
        report "STATUS   eval/${path} is listed as adapted or replaced, but is identical to ${commit}:${path} (list it as file)"
    fi
done
for path in "${added_files[@]}"; do
    if in_reference "${path}"; then
        report "STATUS   eval/${path} is listed as added, but ${commit}:${path} exists (list it as file, adapted or replaced)"
    fi
done

if [[ ${drift_count} -ne 0 ]]; then
    echo "check_eval_drift: ${drift_count} difference(s) against ${reference_root} at ${commit}" >&2
    exit 1
fi
echo "check_eval_drift: eval/ matches its inventory at ${commit}" \
     "(${#verbatim_files[@]} verbatim, ${#adapted_files[@]} adapted or replaced, ${#added_files[@]} added)"
