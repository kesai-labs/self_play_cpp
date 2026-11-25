// Parity of src/io/tensorboard_writer with the official serializer: tests/golden/io/tensorboard_scalars.tfevents
// was written with tensorboard's protobuf classes and RecordWriter (tools/make_io_golden.py, removed 2026-11-25; git
// history). Writing the same events through our writer must give the same bytes; the file is fixed data.
#include "io/tensorboard_writer.hpp"
#include "tests/harness/test_harness.hpp"
#include "tests/io/io_test_util.hpp"

#include <cmath>
#include <limits>

namespace {

const std::string golden_path = std::string(SPC_REPO_ROOT) + "/tests/golden/io/tensorboard_scalars.tfevents";
constexpr double golden_file_version_wall_time = 1700000000.5;

struct GoldenScalar {
    std::string tag;
    double value;
    int64_t step;
    double wall_time;
};

const std::vector<GoldenScalar> golden_scalars = {
    {"SPS", 12345.5, 0, 1700000001.25},
    {"losses/policy_loss", -0.0125, 1, 1700000002.0},
    {"environment/score", std::numeric_limits<double>::quiet_NaN(), int64_t(1) << 40, 1700000003.125},
    {"learning_rate", std::numeric_limits<double>::infinity(), -3, 1700000004.0},
    {"environment/gr\xc3\xb6\xc3\x9f" "e", -std::numeric_limits<double>::infinity(), 7, 0.0},
    {"zero", 0.0, 0, 1700000005.0},
};

}  // namespace

TEST_CASE(encoder_matches_official_serializer) {
    std::string golden = io_test::read_file(golden_path);
    REQUIRE(!golden.empty());
    std::string records;
    spc::tfrecord_append(records, spc::tensorboard_encode_file_version_event(golden_file_version_wall_time));
    for (const GoldenScalar &scalar : golden_scalars) {
        spc::tfrecord_append(records, spc::tensorboard_encode_scalar_event(scalar.tag, (float) scalar.value,
                                                                           scalar.step, scalar.wall_time));
    }
    CHECK_EQ(records.size(), golden.size());
    CHECK(records == golden);
}

TEST_CASE(writer_file_matches_official_serializer) {
    std::string directory = io_test::fresh_directory("golden_writer");
    std::expected<spc::TensorboardWriter, std::string> writer =
        spc::tensorboard_open(directory, golden_file_version_wall_time);
    REQUIRE(writer.has_value());
    for (const GoldenScalar &scalar : golden_scalars) {
        spc::tensorboard_add_scalar(*writer, scalar.tag, scalar.value, scalar.step, scalar.wall_time);
    }
    REQUIRE(spc::tensorboard_close(*writer).has_value());
    CHECK(io_test::read_file(writer->file_path) == io_test::read_file(golden_path));
}
