#!/usr/bin/env python3
"""Where is a process that hangs? Prints the code addresses on its main thread's stack.

For a rank of a training that makes no progress on a node without a debugger for host code (the cluster's nodes have
no gdb, and `perf record` on a process of another job step was refused there; AGENTS.md section 6.12). Reads the stack of the process's main thread from
/proc/<pid>/mem: no ptrace attach, the process keeps running. That needs the same user and
/proc/sys/kernel/yama/ptrace_scope 0.

Every stack word that points into executable code is printed, deepest first, as

    <mark> <stack address>: <value>  <module>+<offset>

The words are not all return addresses of the calls in progress: what earlier, deeper calls left below the stack
pointer is printed too (the stack pointer of a running thread cannot be read this way). Read the output from the
bottom: `main`, then the frames it called, each at a lower stack address than its caller; the chain ends where the
addresses stop making a call chain. Two snapshots 50 ms apart mark with `*` the words that changed in between.

The trainer is not position independent, so a value in `spc_train` is the address addr2line wants:

    srun --jobid=<job> --overlap -N1 -n1 -w <node> python3 -I -B - <pid> < tools/proc_stack_scan.py > scan.txt
    addr2line -f -C -i -e <run>/programs/spc_train $(grep ' spc_train+' scan.txt | awk '{print $2}')

(`srun` hands its standard input to the step: in a script, give every other `srun` `< /dev/null`.)
A rank that waits for the GPU shows a CUDA call at the end of its chain (cudaStreamSynchronize, cudaLaunchKernel,
cublasLtMatmul). Which kernel its GPU runs is a question for cuda-gdb (AGENTS.md section 6.12).
"""
import struct
import sys
import time

MAX_LINES = 6000


def read_maps(pid):
    """The process's mappings as (begin, end, permissions, file offset, name)."""
    mappings = []
    with open(f"/proc/{pid}/maps") as maps:
        for line in maps:
            parts = line.split()
            begin, end = (int(text, 16) for text in parts[0].split("-"))
            mappings.append((begin, end, parts[1], int(parts[2], 16), parts[5] if len(parts) > 5 else ""))
    return mappings


def snapshot(pid, begin, end):
    """The readable pages of [begin, end) by address."""
    pages = {}
    with open(f"/proc/{pid}/mem", "rb", buffering=0) as memory:
        for address in range(begin, end, 4096):
            try:
                memory.seek(address)
                pages[address] = memory.read(4096)
            except OSError:
                pass  # not mapped in yet: the stack grows on demand
    return pages


def main():
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <pid>")
    pid = int(sys.argv[1])
    mappings = read_maps(pid)
    stack = next(mapping for mapping in mappings if mapping[4] == "[stack]")
    code = [mapping for mapping in mappings if "x" in mapping[2] and mapping[4] and not mapping[4].startswith("[")]

    def module_of(address):
        for begin, end, _, offset, name in code:
            if begin <= address < end:
                return name.rsplit("/", 1)[-1], address - begin + offset
        return None

    first = snapshot(pid, stack[0], stack[1])
    time.sleep(0.05)
    second = snapshot(pid, stack[0], stack[1])
    changed = set()
    for address, page in first.items():
        other = second.get(address)
        if other is None or other == page:
            continue
        changed.update(address + index for index in range(0, 4096, 8) if page[index:index + 8] != other[index:index + 8])
    print(f"pid {pid}: stack {stack[0]:#x}-{stack[1]:#x}, {len(second)} pages readable, "
          f"{len(changed)} words changed between the snapshots")
    lines = 0
    for address in sorted(second):
        page = second[address]
        for index in range(0, 4096, 8):
            value = struct.unpack_from("<Q", page, index)[0]
            hit = module_of(value)
            if hit is None:
                continue
            mark = "*" if address + index in changed else " "
            print(f"{mark} {address + index:#x}: {value:#x}  {hit[0]}+{hit[1]:#x}")
            lines += 1
            if lines >= MAX_LINES:
                return


if __name__ == "__main__":
    main()
