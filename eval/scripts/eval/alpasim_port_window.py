"""The ports AlpaSim's wizard starts from in scripts/slurm/eval_alpasim.sh (`wizard.baseport`): the first of the 40
windows of 100 ports from 6000 on, beginning with the job's own (6000 + (job id % 40) * 100), on whose every port a
server can bind all interfaces. Prints the window's first port (exit 0); exit 1 when every window has a port in use;
2: usage.

The wizard hands out its ports in order from the base, the runtime's last: the 8-GPU topology takes 86 (jobs 12713 and
12545: 6650 to 6735 and 8250 to 8335), the 1-GPU one 13 (job 13026: 7300 to 7312). So a window of 100 holds a job's
ports, and windows 100 apart keep evaluations that share a node apart. (Until 2026-12-04 the windows were 50 wide and 50 apart, and the 8-GPU topology ran 36 ports into
the next one.)

The bind test keeps the wizard off ports that another program holds. The wizard takes the ports from its base that its
own test calls free, and that test is a connect to localhost (alpasim_wizard/context.py, `_is_port_open`), which misses
a port held on another address: job 13016 (rtx-01, 2026-12-04, AlpaSim b04a6ad of the fork's branch
damiano/e2e-corridor-fix) gave port 6803 to the wizard's host process exporter, whose bind of 0.0.0.0:6803 failed with
"Address already in use", and the wizard ended before its runtime was up. The node's Ceph daemons listen on 6800 to
6831 of its storage address (192.168.100.32; Ceph binds from 6800 on). The fork's commit b52dbf2 tests with a bind as
this script does; that branch does not have it. When every port of the window binds here, the wizard's test finds each
free too and hands them out in order from the base (unless another program takes one in the seconds between).

The test is the services' own bind: 0.0.0.0 with SO_REUSEADDR, which gRPC's servers and Python's HTTPServer set.
Reads and writes nothing. Run with any Python 3:

    python -B scripts/eval/alpasim_port_window.py <job id>
"""

import socket
import sys

FIRST_PORT = 6000
PORTS_PER_WINDOW = 100  # the 8-GPU topology takes 86
WINDOWS = 40  # up to port 9999


def bindable(port):
    """Whether a server could bind the port on all interfaces now, as AlpaSim's services will."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("0.0.0.0", port))
        except OSError:
            return False
    return True


def main(argv):
    if len(argv) != 2 or not argv[1].isdigit():
        print("usage: alpasim_port_window.py <job id>", file=sys.stderr)
        return 2
    job_id = int(argv[1])
    for offset in range(WINDOWS):
        base = FIRST_PORT + ((job_id + offset) % WINDOWS) * PORTS_PER_WINDOW
        in_use = [port for port in range(base, base + PORTS_PER_WINDOW) if not bindable(port)]
        if not in_use:
            print(base)
            return 0
        print(f"alpasim_port_window.py: ports {base}-{base + PORTS_PER_WINDOW - 1} passed over, in use: "
              f"{' '.join(map(str, in_use))}", file=sys.stderr)
    print(f"alpasim_port_window.py: every window of {PORTS_PER_WINDOW} ports from {FIRST_PORT} to "
          f"{FIRST_PORT + WINDOWS * PORTS_PER_WINDOW - 1} has a port in use", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
