// AlpaSim's gRPC side: the egodriver service AlpaSim's runtime calls (alpasim_service.hpp behind it) and the client
// that submits the scenes to the runtime (the port of alpasim-training's driver_server.py EgodriverServer and
// closed_loop_evaluation.py open_runtime, run_scene_batch, run_closed_loop_evaluation). Built only with the toolchain's
// gRPC (tools/setup_toolchain.sh grpc); the protocol is AlpaSim's (third_party/alpasim_grpc).
//
// The evaluation: connect to the runtime and read its scenes (in its order, which run_closed_loop_evaluation keeps),
// refuse scenes it does not have and more parallel scenes than its capacity, then run the scenes in batches of
// `parallel`, one after another: each batch is one simulate request naming this process's driver (localhost and the
// driver server's port) with one rollout per scene and a fresh session id per rollout; a failed rollout is recorded
// and its session discarded, a batch of only failures or any transport error ends the evaluation. evaluation.yaml is
// rewritten after every scene; at the end AlpaSim's aggregation scores the rollouts (failed_rollouts.json scores the
// failures 0) and the official score and results.txt are written.
#pragma once
#include "cosim/alpasim_eval.hpp"
#include "cosim/alpasim_service.hpp"

#include <cstdint>
#include <expected>
#include <memory>
#include <string>
#include <vector>

namespace spc {

// The egodriver gRPC server in this process (EgodriverServer): listens on localhost, a free port.
class AlpasimDriverServer {
  public:
    // max_concurrent_rollouts: the sessions served at once (the batch size); the server gets 2 x that + 2 threads.
    static std::expected<std::unique_ptr<AlpasimDriverServer>, std::string> start(AlpasimService &service,
                                                                                int max_concurrent_rollouts);
    ~AlpasimDriverServer();
    AlpasimDriverServer(const AlpasimDriverServer &) = delete;
    AlpasimDriverServer &operator=(const AlpasimDriverServer &) = delete;
    int port() const;
    // Stops accepting calls and waits up to grace_s for running ones.
    void stop(double grace_s);

  private:
    struct Impl;
    explicit AlpasimDriverServer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

struct AlpasimEvaluationSettings {
    std::string runtime_target;             // host:port of AlpaSim's runtime
    std::vector<std::string> scene_ids;     // empty: every scene the runtime has
    int parallel = 1;                       // scenes per simulate request
    double startup_timeout_s = 1200.0;      // the channel and get_runtime_info
    double simulation_timeout_s = 600.0;    // one simulate request
    std::string run_dir;                    // evaluation.yaml
    std::string wizard_dir;                 // AlpaSim's log dir: failed_rollouts.json, eval-config.yaml, aggregate/
    std::string aggregation_python;         // AlpaSim's Python: python -m eval.aggregation.main (empty: no scoring)
    std::string results_path;               // results.txt (empty: none)
};

// The whole evaluation (run_closed_loop_evaluation). Returns the evaluation as written; an error when it could not
// finish (evaluation.yaml then holds what finished, complete: false).
std::expected<AlpasimEvaluation, std::string> alpasim_run_evaluation(AlpasimService &service, AlpasimDriverServer &server,
                                                                     const AlpasimEvaluationSettings &settings);

// RuntimeService.shut_down: the runtime exits and the wizard ends every service it started.
std::expected<void, std::string> alpasim_shut_down_runtime(const std::string &runtime_target, double timeout_s);

}  // namespace spc
