// The packer of the scenario store (src/replay/replay_pack.hpp), on folders laid out as the converters write them:
//   - nuPlan-like scenarios (crops of the Pittsburgh city map with source lane ids and a metadata.jsonl) and the four
//     recorded NuRec scenes pack into a store directory whose tables, map files and report are what the folders
//     hold, with every file that cannot be packed counted by its reason;
//   - the packed tapes are the reference's replay of the same scenarios;
//   - the store does not depend on the number of threads, and a limit takes the first files by name;
//   - folders that cannot be packed are refused, and the check of a store directory finds a changed map file, a
//     missing one and a damaged tape;
//   - with SPC_REPLAY_NUPLAN_DATA set to a folder of real converted scenarios (train_sample/, city/,
//     city_source_ids/), every one of them is packed and compared with the reference.
#include "io/json.hpp"
#include "replay/replay_pack.hpp"
#include "tests/replay/replay_store_test_util.hpp"

#include <algorithm>
#include <cstdlib>
#include <limits>

namespace {

using replay_test::contains;
using replay_test::file_bytes;
using replay_test::Store;
using replay_test::write_bytes;
using spc::ReplayDrop;
using spc::ScenarioBin;

const char *const kCityFile = "nuplan__us-pa-pittsburgh-hazelwood.bin";
const std::array<double, 2> kCityCentroid = {588256.1498798388, 4475280.170847303};

// One line of the converter's metadata.jsonl.
std::string metadata_line(const std::string &file, std::array<double, 2> centroid) {
    return std::format("{{\"bin_path\": \"{}\", \"scenario_id\": \"x\", \"dataset\": \"nuplan\", \"scenario_length\": "
                       "201, \"dt\": 0.099996, \"centroid\": [{}, {}, 196.5]}}\n",
                       file, centroid[0], centroid[1]);
}

// The folders of a conversion, in a scratch directory.
struct Inputs {
    std::string root;
    ScenarioBin city;
    std::vector<replay_test::NuplanLike> scenarios;  // the three that pack: files nuplan__a, _b, _c
    std::vector<std::string> nurec_names;            // the four scenes' file names, sorted

    std::string nuplan_dir() const { return root + "/nuplan"; }
    std::string city_dir() const { return root + "/city"; }
    std::string source_ids_dir() const { return root + "/city_source_ids"; }
    std::string nurec_dir() const { return root + "/nurec"; }

    spc::ReplayPackOptions options(const std::string &output_name, int threads) const {
        spc::ReplayPackOptions options;
        options.output_dir = root + "/" + output_name;
        options.nuplan_dir = nuplan_dir();
        options.nuplan_city_dir = city_dir();
        options.nuplan_city_source_ids_dir = source_ids_dir();
        options.nurec_dir = nurec_dir();
        options.threads = threads;
        return options;
    }
};

// nuPlan: three scenarios that pack (the third without an id in its file), a truncated file, a line without a
// file, a scenario whose metadata puts it five metres off, one of 150 frames, and a file that no line names. Two
// cities, of which the scenarios use one. NuRec: the four scenes, a file of noise, and what is no scene file.
Inputs make_inputs(const std::string &name) {
    Inputs inputs;
    inputs.root = replay_test::fresh_directory(name);
    for (const std::string &folder : {inputs.nuplan_dir(), inputs.city_dir(), inputs.source_ids_dir(),
                                      inputs.nurec_dir(), inputs.nurec_dir() + "/folder.bin"}) {
        std::filesystem::create_directories(folder);
    }
    inputs.city = replay_test::read_bin(replay_test::pittsburgh_map_path());
    const ScenarioBin with_source_ids = replay_test::nuplan_city_with_source_ids(inputs.city);
    replay_test::write_bin(inputs.city_dir() + "/" + kCityFile, inputs.city);
    replay_test::write_bin(inputs.source_ids_dir() + "/" + kCityFile, with_source_ids);
    // a second city that no scenario lies in: the same roads under other lane ids
    ScenarioBin other = with_source_ids;
    for (spc::BinRoad &road : other.roads) road.id += spc::scenario_bin_is_lane_type(road.type) ? 1 : 0;
    replay_test::write_bin(inputs.city_dir() + "/nuplan__zz-other.bin", inputs.city);
    replay_test::write_bin(inputs.source_ids_dir() + "/nuplan__zz-other.bin", other);
    const std::string city_lines = metadata_line("nuplan__zz-other.bin", {1000.0, 2000.0})
                                   + metadata_line(kCityFile, kCityCentroid);
    write_bytes(inputs.city_dir() + "/metadata.jsonl", city_lines);
    write_bytes(inputs.source_ids_dir() + "/metadata.jsonl", city_lines);

    const char *const ids[3] = {"scenario-a", "scenario-b", ""};
    const char *const files[3] = {"nuplan__a.bin", "nuplan__b.bin", "nuplan__c.bin"};
    std::string lines;
    for (int variant = 0; variant < 3; ++variant) {
        inputs.scenarios.push_back(replay_test::make_nuplan_like(inputs.city, kCityCentroid, variant, ids[variant]));
        replay_test::write_bin(inputs.nuplan_dir() + "/" + files[variant], inputs.scenarios.back().crop);
    }
    const replay_test::NuplanLike &first = inputs.scenarios[0];
    write_bytes(inputs.nuplan_dir() + "/nuplan__d_broken.bin",
                std::string_view(file_bytes(inputs.nuplan_dir() + "/nuplan__a.bin")).substr(0, 1000));
    replay_test::write_bin(inputs.nuplan_dir() + "/nuplan__f_elsewhere.bin", first.crop);
    ScenarioBin shorter = inputs.scenarios[1].crop;
    for (spc::BinAgent &agent : shorter.agents) {
        for (std::vector<float> *column : {&agent.x, &agent.y, &agent.z, &agent.heading, &agent.vx, &agent.vy,
                                           &agent.length, &agent.width, &agent.height}) {
            column->resize(150);
        }
        agent.valid.resize(150);
    }
    shorter.traffic[0].states.resize(150);
    shorter.log_length = 150;
    replay_test::write_bin(inputs.nuplan_dir() + "/nuplan__g_short.bin", shorter);
    replay_test::write_bin(inputs.nuplan_dir() + "/unlisted.bin", first.crop);
    // the lines in another order than the files' names, with an empty line
    lines += metadata_line("nuplan__g_short.bin", inputs.scenarios[1].centroid);
    lines += metadata_line("nuplan__c.bin", inputs.scenarios[2].centroid);
    lines += metadata_line("nuplan__e_missing.bin", first.centroid);
    lines += "\n";
    lines += metadata_line("nuplan__a.bin", first.centroid);
    lines += metadata_line("nuplan__f_elsewhere.bin", {first.centroid[0] + 5.0, first.centroid[1]});
    lines += metadata_line("nuplan__d_broken.bin", first.centroid);
    lines += metadata_line("nuplan__b.bin", inputs.scenarios[1].centroid);
    write_bytes(inputs.nuplan_dir() + "/metadata.jsonl", lines);

    for (const std::string &path : replay_test::nurec_scene_paths()) {
        inputs.nurec_names.push_back(std::filesystem::path(path).filename().string());
        std::filesystem::copy_file(path, inputs.nurec_dir() + "/" + inputs.nurec_names.back());
    }
    REQUIRE(inputs.nurec_names.size() == 4u);
    write_bytes(inputs.nurec_dir() + "/nurec__zz_noise.bin", std::string(5000, '\x7f'));
    write_bytes(inputs.nurec_dir() + "/notes.txt", "no scene");
    return inputs;
}

spc::ReplayPackReport pack(const spc::ReplayPackOptions &options) {
    std::expected<spc::ReplayPackReport, std::string> report = spc::replay_pack(options);
    if (!report) test::note(report.error());
    REQUIRE(report.has_value());
    return std::move(*report);
}

std::string pack_error(const spc::ReplayPackOptions &options) {
    std::expected<spc::ReplayPackReport, std::string> report = spc::replay_pack(options);
    CHECK(!report.has_value());
    // a pack that fails leaves no store
    CHECK(!std::filesystem::exists(options.output_dir + "/" + spc::kReplayStoreFile));
    return report ? "" : report.error();
}

std::string check_error(const std::string &store_dir) {
    std::expected<spc::ReplayStoreCheck, std::string> check = spc::replay_store_check(store_dir, 3);
    return check ? "" : check.error();
}

int64_t dropped(const spc::ReplayPackDataset &dataset, ReplayDrop reason) {
    return dataset.dropped[static_cast<size_t>(reason)];
}

// The file the reference's replay loads for a nuPlan scenario: the city's roads under the scenario laid over it.
ScenarioBin nuplan_oracle(const Inputs &inputs, const replay_test::NuplanLike &scenario) {
    std::expected<spc::ReplayCityMap, std::string> city = spc::replay_load_city(
        inputs.city_dir() + "/" + kCityFile, inputs.source_ids_dir() + "/" + kCityFile, kCityCentroid);
    REQUIRE(city.has_value());
    int index = -1;
    const std::span<const spc::ReplayCityMap> cities(&*city, 1);
    std::expected<ScenarioBin, spc::ReplayDropped> joined
        = spc::replay_join_city(scenario.crop, scenario.centroid, cities, &index);
    REQUIRE(joined.has_value());
    return spc::replay_compose_oracle(inputs.city, replay_test::subsampled(*joined));
}

}  // namespace

TEST_CASE(folders_pack_into_a_store_directory) {
    const Inputs inputs = make_inputs("pack");
    const spc::ReplayPackOptions options = inputs.options("store", 3);
    const spc::ReplayPackReport report = pack(options);

    // the report: what was packed, and every other file by its reason
    REQUIRE(report.datasets.size() == 2u);
    const spc::ReplayPackDataset &nuplan = report.datasets[0];
    CHECK_EQ(nuplan.name, "nuplan");
    CHECK_EQ(nuplan.listed, 7);
    CHECK_EQ(nuplan.unlisted, 1);
    CHECK_EQ(nuplan.packed, 3);
    CHECK_EQ(dropped(nuplan, ReplayDrop::unreadable), 2);  // the truncated file and the line without a file
    CHECK_EQ(dropped(nuplan, ReplayDrop::city_not_found), 1);
    CHECK_EQ(dropped(nuplan, ReplayDrop::too_short), 1);
    int64_t all_dropped = 0;
    for (const int64_t count : nuplan.dropped) all_dropped += count;
    CHECK_EQ(all_dropped, 4);
    const std::vector<spc::ReplayPackExample> &unreadable
        = nuplan.examples[static_cast<size_t>(ReplayDrop::unreadable)];
    REQUIRE(unreadable.size() == 2u);
    CHECK_EQ(unreadable[0].file, "nuplan__d_broken.bin");
    CHECK_EQ(unreadable[1].file, "nuplan__e_missing.bin");
    CHECK(contains(unreadable[1].detail, "nuplan__e_missing.bin"));
    CHECK_EQ(nuplan.examples[static_cast<size_t>(ReplayDrop::city_not_found)][0].file, "nuplan__f_elsewhere.bin");
    CHECK_EQ(nuplan.examples[static_cast<size_t>(ReplayDrop::too_short)][0].file, "nuplan__g_short.bin");
    CHECK_EQ(nuplan.map_count, 1);  // the second city is not in the store
    CHECK_EQ(nuplan.tracks, 12u);
    CHECK_EQ(nuplan.max_tracks, 4u);
    CHECK_EQ(nuplan.max_partners, 3u);
    CHECK_EQ(nuplan.frames, 3u * 67u);
    CHECK_EQ(nuplan.traffic_controls, 3u);
    CHECK_EQ(nuplan.route_lanes, 9u);
    const spc::ReplayPackDataset &nurec = report.datasets[1];
    CHECK_EQ(nurec.name, "nurec");
    CHECK_EQ(nurec.listed, 5);  // the four scenes and the file of noise; not the text file, not the folder
    CHECK_EQ(nurec.packed, 4);
    CHECK_EQ(dropped(nurec, ReplayDrop::unreadable), 1);
    CHECK_EQ(nurec.map_count, 4);
    REQUIRE(report.maps.size() == 1u);
    CHECK_EQ(report.maps[0].file, kCityFile);
    CHECK_EQ(report.maps[0].scenario_count, 3u);
    CHECK_EQ(report.maps[0].road_count, static_cast<uint32_t>(inputs.city.roads.size()));
    CHECK_EQ(report.threads, 3);
    CHECK_EQ(report.trig_fingerprint, sim_replay_trig_fingerprint());

    // the store's tables
    const std::string store_path = options.output_dir + "/" + spc::kReplayStoreFile;
    const Store store(store_path);
    const SimReplayStoreHeader *header = sim_replay_store_header(store.handle);
    CHECK_EQ(header->scenario_count, 7u);
    CHECK_EQ(header->dataset_count, 2u);
    CHECK_EQ(header->map_count, 5u);
    CHECK_EQ(header->frame_stride, 3u);
    CHECK_EQ(header->file_bytes, report.store_bytes);
    CHECK_EQ(header->partner_frame_count, nuplan.partner_frames + nurec.partner_frames);
    const SimReplayStoreDataset *first = sim_replay_store_dataset(store.handle, 0);
    const SimReplayStoreDataset *second = sim_replay_store_dataset(store.handle, 1);
    CHECK_EQ(std::string(first->name), "nuplan");
    CHECK_EQ(first->first_scenario, 0u);
    CHECK_EQ(first->scenario_count, 3u);
    CHECK_EQ(std::string(second->name), "nurec");
    CHECK_EQ(second->first_scenario, 3u);
    CHECK_EQ(second->scenario_count, 4u);
    // scenarios in the order of their files' names; a file without an id goes by its name
    CHECK_EQ(std::string(sim_replay_store_scenario_id(store.handle, 0)), "scenario-a");
    CHECK_EQ(std::string(sim_replay_store_scenario_id(store.handle, 1)), "scenario-b");
    CHECK_EQ(std::string(sim_replay_store_scenario_id(store.handle, 2)), "nuplan__c");
    uint64_t tape_bytes = 0;
    for (int scenario = 0; scenario < 7; ++scenario) {
        const SimReplayStoreScenario *entry = sim_replay_store_scenario(store.handle, scenario);
        CHECK_EQ(entry->dataset, scenario < 3 ? 0u : 1u);
        CHECK_EQ(entry->map, scenario < 3 ? 0u : static_cast<uint32_t>(scenario - 2));
        replay_test::check_tape(store.handle, scenario);
        tape_bytes += entry->tape_bytes;
    }
    CHECK_EQ(tape_bytes, nuplan.tape_bytes + nurec.tape_bytes);

    // the map files: the city's bytes, and each scene's map under the scene's name
    const std::string map_dir = options.output_dir + "/" + spc::kReplayMapFolder;
    CHECK_EQ(std::string(sim_replay_store_map(store.handle, 0)->file), kCityFile);
    CHECK(file_bytes(map_dir + "/" + kCityFile) == file_bytes(inputs.city_dir() + "/" + kCityFile));
    CHECK(!std::filesystem::exists(map_dir + "/nuplan__zz-other.bin"));
    uint64_t map_bytes = 0;
    for (int scene = 0; scene < 4; ++scene) {
        const std::string &name = inputs.nurec_names[static_cast<size_t>(scene)];
        const ScenarioBin source = replay_test::read_bin(inputs.nurec_dir() + "/" + name);
        const SimReplayStoreMap *map = sim_replay_store_map(store.handle, scene + 1);
        CHECK_EQ(std::string(map->file), name);
        CHECK_EQ(map->scenario_count, 1u);
        CHECK_EQ(std::string(sim_replay_store_scenario_id(store.handle, scene + 3)), spc::scenario_bin_id(source));
        const ScenarioBin written = replay_test::read_bin(map_dir + "/" + name);
        CHECK(written == spc::replay_map_only(source));
        map_bytes += std::filesystem::file_size(map_dir + "/" + name);
    }
    CHECK_EQ(nurec.map_bytes, map_bytes);
    CHECK(!std::filesystem::exists(map_dir + "/nurec__zz_noise.bin"));

    // report.json is the report, and JSON
    const std::string json = file_bytes(options.output_dir + "/" + spc::kReplayReportFile);
    CHECK(json == spc::replay_pack_report_json(report) + "\n");
    const std::expected<spc::JsonValue, spc::JsonParseError> parsed = spc::json_parse(json);
    REQUIRE(parsed.has_value());
    const spc::JsonValue *datasets = spc::json_find(*parsed, "datasets");
    REQUIRE(datasets != nullptr && datasets->array_items.size() == 2u);
    const spc::JsonValue *reasons = spc::json_find(datasets->array_items[0], "dropped_by_reason");
    REQUIRE(reasons != nullptr && reasons->object_members.size() == 3u);
    CHECK_EQ(spc::json_find(*reasons, "unreadable")->integer_value, 2);
    CHECK_EQ(spc::json_find(datasets->array_items[0], "files_not_in_metadata")->integer_value, 1);
    CHECK_EQ(spc::json_find(datasets->array_items[1], "packed")->integer_value, 4);

    // the check of the directory, and its tables as text
    const std::expected<spc::ReplayStoreCheck, std::string> check = spc::replay_store_check(options.output_dir, 3);
    if (!check) test::note(check.error());
    REQUIRE(check.has_value());
    CHECK_EQ(check->scenario_count, 7u);
    CHECK_EQ(check->map_count, 5u);
    CHECK_EQ(check->store_bytes, report.store_bytes);
    const std::expected<std::string, std::string> info = spc::replay_store_info(options.output_dir, 2);
    REQUIRE(info.has_value());
    CHECK(contains(*info, "7 in 2 datasets on 5 maps"));
    CHECK(contains(*info, "nuplan: 3 scenarios from 0"));
    CHECK(contains(*info, "nurec: 4 scenarios from 3"));
    CHECK(contains(*info, std::string("map 0      ") + kCityFile));
    CHECK(contains(*info, "and 3 more maps"));
    CHECK(contains(*info, "this machine's"));
}

TEST_CASE(packed_tapes_are_the_reference_s_replay) {
    const Inputs inputs = make_inputs("pack_reference");
    const spc::ReplayPackOptions options = inputs.options("store", 2);
    pack(options);
    const Store store(options.output_dir + "/" + spc::kReplayStoreFile);
    int unknown_with_motion = 0;
    for (int scenario = 0; scenario < 3; ++scenario) {
        const std::string path = std::format("{}/oracle_{}.bin", inputs.root, scenario);
        replay_test::write_bin(path, nuplan_oracle(inputs, inputs.scenarios[static_cast<size_t>(scenario)]));
        unknown_with_motion += replay_test::check_tape_against_reference(store.handle, scenario, path);
    }
    for (int scene = 0; scene < 4; ++scene) {
        const ScenarioBin source
            = replay_test::read_bin(inputs.nurec_dir() + "/" + inputs.nurec_names[static_cast<size_t>(scene)]);
        const std::string path = std::format("{}/oracle_{}.bin", inputs.root, scene + 3);
        replay_test::write_bin(path, replay_test::subsampled(source));
        unknown_with_motion += replay_test::check_tape_against_reference(store.handle, scene + 3, path);
    }
    test::note(std::format("agents of type unknown that the reference shows with motion at frame 0: {}",
                           unknown_with_motion));
}

TEST_CASE(the_store_does_not_depend_on_the_threads_and_a_limit_takes_the_first_files) {
    const Inputs inputs = make_inputs("pack_threads");
    const spc::ReplayPackReport one = pack(inputs.options("one", 1));
    const spc::ReplayPackReport many = pack(inputs.options("many", 7));
    CHECK(file_bytes(inputs.root + "/one/store.bin") == file_bytes(inputs.root + "/many/store.bin"));
    for (const auto &entry : std::filesystem::directory_iterator(inputs.root + "/one/maps")) {
        const std::string name = entry.path().filename().string();
        CHECK(file_bytes(entry.path().string()) == file_bytes(inputs.root + "/many/maps/" + name));
    }
    CHECK_EQ(one.store_bytes, many.store_bytes);
    CHECK_EQ(one.datasets[0].packed, many.datasets[0].packed);

    spc::ReplayPackOptions limited = inputs.options("limited", 2);
    limited.limit = 2;
    const spc::ReplayPackReport report = pack(limited);
    CHECK_EQ(report.datasets[0].listed, 2);
    CHECK_EQ(report.datasets[0].packed, 2);
    CHECK_EQ(report.datasets[0].unlisted, 1);  // counted on the whole folder
    CHECK_EQ(report.datasets[1].listed, 2);
    CHECK_EQ(report.datasets[1].packed, 2);
    const Store store(inputs.root + "/limited/store.bin");
    CHECK_EQ(sim_replay_store_header(store.handle)->scenario_count, 4u);
    CHECK_EQ(std::string(sim_replay_store_scenario_id(store.handle, 1)), "scenario-b");

    // one dataset alone
    spc::ReplayPackOptions only_nurec = inputs.options("only_nurec", 2);
    only_nurec.nuplan_dir.clear();
    const spc::ReplayPackReport nurec = pack(only_nurec);
    REQUIRE(nurec.datasets.size() == 1u);
    CHECK_EQ(nurec.datasets[0].name, "nurec");
    CHECK(nurec.maps.empty());
    spc::ReplayPackOptions only_nuplan = inputs.options("only_nuplan", 2);
    only_nuplan.nurec_dir.clear();
    const spc::ReplayPackReport nuplan = pack(only_nuplan);
    REQUIRE(nuplan.datasets.size() == 1u);
    CHECK_EQ(nuplan.datasets[0].name, "nuplan");
    CHECK_EQ(nuplan.datasets[0].packed, 3);
}

TEST_CASE(folders_that_cannot_be_packed_are_refused) {
    const Inputs inputs = make_inputs("pack_refused");
    pack(inputs.options("store", 2));
    // a folder that holds a store already
    spc::ReplayPackOptions again = inputs.options("store", 2);
    std::expected<spc::ReplayPackReport, std::string> second = spc::replay_pack(again);
    REQUIRE(!second.has_value());
    CHECK(contains(second.error(), "exists: pack into a new folder"));
    CHECK(std::filesystem::exists(inputs.root + "/store/store.bin"));  // the first one stays

    spc::ReplayPackOptions bad = inputs.options("bad", 2);
    bad.output_dir.clear();
    CHECK(contains(spc::replay_pack(bad).error(), "needs an output folder"));
    bad = inputs.options("bad", 2);
    bad.nuplan_dir.clear();
    bad.nurec_dir.clear();
    CHECK(contains(pack_error(bad), "needs a nuPlan or a NuRec folder"));
    bad = inputs.options("bad", 2);
    bad.nuplan_city_source_ids_dir.clear();
    CHECK(contains(pack_error(bad), "need the city maps"));
    bad = inputs.options("bad", 0);
    CHECK(contains(pack_error(bad), "must be >= 1"));
    bad = inputs.options("bad", 2);
    bad.tape.frame_count = 1;
    CHECK(contains(pack_error(bad), "must be >= 1"));
    bad = inputs.options("bad", 2);
    bad.nurec_dir = inputs.root + "/none";
    CHECK(contains(pack_error(bad), "listing"));
    bad = inputs.options("bad", 2);
    bad.nurec_dir = inputs.root + "/empty";
    std::filesystem::create_directories(bad.nurec_dir);
    CHECK(contains(pack_error(bad), "holds no .bin file"));

    // the metadata
    const auto with_metadata = [&](const std::string &folder_name, const std::string &text) {
        const std::string folder = inputs.root + "/" + folder_name;
        std::filesystem::remove_all(folder);
        std::filesystem::copy(inputs.nuplan_dir(), folder);
        write_bytes(folder + "/metadata.jsonl", text);
        spc::ReplayPackOptions options = inputs.options("bad", 2);
        options.nuplan_dir = folder;
        return pack_error(options);
    };
    const std::string good = metadata_line("nuplan__a.bin", inputs.scenarios[0].centroid);
    CHECK(contains(with_metadata("m1", good + "{\"bin_path\": 5}\n"), "metadata.jsonl line 2: expected"));
    CHECK(contains(with_metadata("m2", good + "not json\n"), "metadata.jsonl line 2: byte "));
    CHECK(contains(with_metadata("m3", good + good), "names nuplan__a.bin twice"));
    CHECK(contains(with_metadata("m4", "{\"bin_path\": \"../x.bin\", \"centroid\": [1.0, 2.0]}\n"),
                   "line 1: expected"));
    CHECK(contains(with_metadata("m5", "{\"bin_path\": \"x.bin\", \"centroid\": [1.0, \"2\"]}\n"),
                   "the centroid is not numbers"));
    CHECK(contains(with_metadata("m6", "\n"), "names no scenario file"));
    // nothing of a dataset packs: the first file of each reason is named
    const std::string none = with_metadata(
        "m7", metadata_line("nuplan__d_broken.bin", inputs.scenarios[0].centroid)
                  + metadata_line("nuplan__g_short.bin", inputs.scenarios[1].centroid));
    CHECK(contains(none, "none of the 2 files of nuplan could be packed"));
    CHECK(contains(none, "1 x unreadable, as nuplan__d_broken.bin"));
    CHECK(contains(none, "1 x too_short, as nuplan__g_short.bin"));
    bad = inputs.options("bad", 2);
    bad.nuplan_dir = inputs.root + "/none";
    CHECK(contains(pack_error(bad), "metadata.jsonl"));

    // the city maps: twice the reindexed ones (no scenario's lanes are found), twice the ones with source ids (the
    // simulator could not load them), a pair that differs, a file missing
    bad = inputs.options("bad", 2);
    bad.nuplan_city_source_ids_dir = inputs.city_dir();
    const std::string no_city = pack_error(bad);
    CHECK(contains(no_city, "none of the 7 files of nuplan could be packed"));
    CHECK(contains(no_city, "5 x city_not_found"));
    bad = inputs.options("bad", 2);
    bad.nuplan_city_dir = inputs.source_ids_dir();
    CHECK(contains(pack_error(bad), "id is not its index"));
    const std::string moved_dir = inputs.root + "/city_moved";
    std::filesystem::copy(inputs.source_ids_dir(), moved_dir);
    ScenarioBin moved = replay_test::read_bin(moved_dir + "/" + kCityFile);
    moved.roads[5].x[0] += 1.0f;
    replay_test::write_bin(moved_dir + "/" + kCityFile, moved);
    bad = inputs.options("bad", 2);
    bad.nuplan_city_source_ids_dir = moved_dir;
    CHECK(contains(pack_error(bad), std::string("city map ") + kCityFile));
    std::filesystem::remove(moved_dir + "/nuplan__zz-other.bin");
    std::filesystem::copy_file(inputs.source_ids_dir() + "/" + kCityFile, moved_dir + "/" + kCityFile,
                               std::filesystem::copy_options::overwrite_existing);
    CHECK(contains(pack_error(bad), "city map nuplan__zz-other.bin"));
}

TEST_CASE(a_check_finds_what_changed_in_a_store_directory) {
    const Inputs inputs = make_inputs("pack_check");
    const spc::ReplayPackOptions options = inputs.options("store", 2);
    pack(options);
    CHECK_EQ(check_error(options.output_dir), "");
    CHECK(contains(check_error(inputs.root + "/none"), "opening the scenario store"));
    CHECK(contains(spc::replay_store_check(options.output_dir, 0).error(), "needs a thread"));
    CHECK(!spc::replay_store_info(inputs.root + "/none", 4).has_value());

    const auto copy_of_store = [&](const std::string &name) {
        const std::string folder = inputs.root + "/" + name;
        std::filesystem::copy(options.output_dir, folder, std::filesystem::copy_options::recursive);
        return folder;
    };
    // a map file with one byte changed, one cut short, one gone
    std::string folder = copy_of_store("changed_map");
    const std::string scene_map = folder + "/maps/" + inputs.nurec_names[1];
    std::string bytes = file_bytes(scene_map);
    bytes[bytes.size() / 2] = static_cast<char>(bytes[bytes.size() / 2] ^ 1);
    write_bytes(scene_map, bytes);
    CHECK(contains(check_error(folder), inputs.nurec_names[1] + " is not the map file the store was packed with"));
    write_bytes(scene_map, std::string_view(bytes).substr(0, bytes.size() - 4));
    CHECK(contains(check_error(folder), "is not the map file the store was packed with"));
    std::filesystem::remove(scene_map);
    CHECK(contains(check_error(folder), "reading " + scene_map));
    // two map files wrong: the message names the first, whatever the threads do
    std::filesystem::remove(folder + "/maps/" + kCityFile);
    CHECK(contains(check_error(folder), std::string("maps/") + kCityFile));

    // a tape with a number that is no number
    folder = copy_of_store("changed_tape");
    bytes = file_bytes(folder + "/store.bin");
    SimReplayStoreHeader header;
    std::memcpy(&header, bytes.data(), sizeof header);
    SimReplayStoreScenario scenario;
    std::memcpy(&scenario, bytes.data() + header.scenarios_offset + 5 * sizeof scenario, sizeof scenario);
    SimReplayTapeHeader tape;
    std::memcpy(&tape, bytes.data() + scenario.tape_offset, sizeof tape);
    const float not_a_number = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(bytes.data() + scenario.tape_offset + tape.ego_log_offset + 3 * sizeof(float), &not_a_number,
                sizeof not_a_number);
    write_bytes(folder + "/store.bin", bytes);
    CHECK(contains(check_error(folder), "scenario 5"));
    CHECK(contains(check_error(folder), "not finite in frame 3"));

    // a store of another machine's cosf and sinf
    folder = copy_of_store("other_trig");
    bytes = file_bytes(folder + "/store.bin");
    header.trig_fingerprint ^= 1;
    std::memcpy(bytes.data(), &header, sizeof header);
    write_bytes(folder + "/store.bin", bytes);
    CHECK(contains(check_error(folder), "cosf and sinf give other bits than here"));
    const std::expected<std::string, std::string> info = spc::replay_store_info(folder, 0);
    REQUIRE(info.has_value());
    CHECK(contains(*info, "NOT this machine's"));
}

// Real converted nuPlan scenarios, when the machine has them (SPC_REPLAY_NUPLAN_DATA, replay_store_test_util.hpp;
// the cluster's experiments/log_replay_data/nuplan). Every scenario is packed, and every tape compared with the
// reference's replay of the scenario on its city map.
//
// The reference builds a city's geometry once: every scenario of a city is written, in turn, to one path that the map
// cache holds (the cache's key is the path; on a hit init takes the cached roads and grid and the file's own agents
// and traffic controls, and a city's roads are the same in each of these files). Without that a big city costs
// seconds per scenario: the cluster's 200 scenarios did not end in ten minutes (job 13144).
TEST_CASE(real_nuplan_scenarios_pack_and_match_the_reference) {
    const std::string data = replay_test::real_nuplan_data();
    if (data.empty()) {
        test::note("SPC_REPLAY_NUPLAN_DATA is not set: no real nuPlan scenarios on this machine, nothing checked");
        return;
    }
    const std::string root = replay_test::fresh_directory("pack_real");
    const spc::ReplayPackOptions options = replay_test::real_nuplan_options(data, root + "/store");
    const spc::ReplayPackReport report = pack(options);
    test::note(spc::replay_pack_report_json(report));
    CHECK_EQ(check_error(options.output_dir), "");

    const Store store(options.output_dir + "/" + spc::kReplayStoreFile);
    const int stored = static_cast<int>(sim_replay_store_header(store.handle)->scenario_count);
    int unknown_with_motion = 0, removed = 0;
    const SimEnvConfig cache_config = replay_test::undisturbed_config(1, 0.3, 66);
    std::vector<std::string> city_paths;  // by city: the file of the city's scenario that is being compared
    char error[SIM_ERROR_CAPACITY] = {};
    const int scenarios = replay_test::for_each_real_nuplan_scenario(
        options, [&](int scenario, int city, const ScenarioBin &city_map, const ScenarioBin &frames) {
            REQUIRE(scenario < stored);
            if (static_cast<size_t>(city) >= city_paths.size()) city_paths.resize(static_cast<size_t>(city) + 1);
            std::string &path = city_paths[static_cast<size_t>(city)];
            const bool first_of_city = path.empty();
            if (first_of_city) path = std::format("{}/oracle_city_{}.bin", root, city);
            replay_test::write_bin(path, spc::replay_compose_oracle(city_map, frames));
            if (first_of_city) {
                const char *paths[1] = {path.c_str()};
                const int cached = sim_map_cache_preload(&cache_config, paths, 1, error, sizeof error);
                if (cached < 0) test::note(error);
                REQUIRE(cached >= 0);
            }
            unknown_with_motion += replay_test::check_tape_against_reference(store.handle, scenario, path);
            removed += sim_replay_store_tape(store.handle, scenario)->removed_track != SIM_REPLAY_NO_TRACK;
        });
    for (const std::string &path : city_paths) {
        if (path.empty()) continue;
        const char *paths[1] = {path.c_str()};
        CHECK_EQ(sim_map_cache_release(&cache_config, paths, 1, error, sizeof error), 0);
    }
    CHECK_EQ(scenarios, static_cast<int>(report.datasets[0].packed));
    CHECK_EQ(scenarios, stored);
    test::note(std::format("{} scenarios compared with the reference; {} agents of type unknown with motion at frame "
                           "0; {} scenarios with an agent taken out of frame 0",
                           scenarios, unknown_with_motion, removed));
}
