# AlpaSim's gRPC protocol (vendored)

`alpasim_grpc/v0/{common,controller,sensorsim,egodriver,runtime}.proto` are byte-identical copies of
`src/grpc/alpasim_grpc/v0/` in the AlpaSim checkout the evaluation uses (the fork in `~/alpasim`, the same on the
cluster: commit b52dbf2 of its branch `damiano/direct-actions` until 2026-12-04, since then b04a6ad of
`damiano/e2e-corridor-fix`; the five files are the same in both), the closure of `egodriver.proto` and `runtime.proto`. They are NVIDIA's, under the
Apache License 2.0 (`LICENSE`, a copy of the checkout's; each file carries its SPDX header). Nothing here is changed.

`spc_alpasim` (src/cosim/alpasim_grpc.hpp) compiles them with the toolchain's gRPC (`tools/setup_toolchain.sh grpc`)
and serves `egodriver.EgodriverService` to AlpaSim's runtime and calls `RuntimeService`. The fork adds to NVIDIA's
protocol what the teacher needs: `DriveRequest.actor_states` (the actors around the ego, posed at `time_now_us`) and
the `direct_control` decision (a steering angle and an acceleration applied without the MPC).

When AlpaSim's checkout moves to another commit, copy the five files again and check `git diff` here: a changed field
number or type changes the wire format.
