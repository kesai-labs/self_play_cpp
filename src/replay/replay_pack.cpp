#include "replay/replay_pack.hpp"

#include "io/json.hpp"
#include "sim/sim_api.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>
#include <mutex>
#include <print>
#include <thread>

namespace spc {

namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// One scenario file of a dataset's folder.
struct Listed {
    std::string file;
    std::array<double, 2> centroid{};  // nuPlan: the point of the source's world frame that is the file's origin
};

// What the work on one scenario file gave.
struct Work {
    std::expected<ReplayTape, ReplayDropped> tape{std::unexpect, ReplayDropped{}};
    int city = -1;          // nuPlan: the city the scenario was laid over
    std::string map_bytes;  // NuRec: the scene's map file
    uint32_t road_count = 0;
};

Work dropped_work(ReplayDrop reason, std::string detail) {
    Work work;
    work.tape = std::unexpected(ReplayDropped{reason, std::move(detail)});
    return work;
}

bool is_plain_name(std::string_view name) {
    return !name.empty() && name != "." && name != ".." && name.find('/') == std::string_view::npos;
}

std::expected<void, std::string> write_file(const std::string &path, std::string_view bytes) {
    std::expected<AtomicFileWriter, std::string> file = atomic_file_begin(path);
    if (!file) return std::unexpected(file.error());
    if (std::expected<void, std::string> written = write_all(file->file_descriptor, bytes.data(), bytes.size(), path);
        !written) {
        return written;
    }
    return atomic_file_commit(*file);
}

// The .bin files of a folder, by name.
std::expected<std::vector<std::string>, std::string> list_bins(const std::string &directory) {
    std::error_code error;
    std::filesystem::directory_iterator entry(directory, error);
    if (error) return std::unexpected(std::format("listing {} failed: {}", directory, error.message()));
    std::vector<std::string> names;
    for (; entry != std::filesystem::directory_iterator(); entry.increment(error)) {
        std::string name = entry->path().filename().string();
        std::error_code no_type;  // a link to nothing is listed; reading it fails later, with the file's name
        if (name.ends_with(".bin") && !entry->is_directory(no_type)) names.push_back(std::move(name));
    }
    if (error) return std::unexpected(std::format("listing {} failed: {}", directory, error.message()));
    std::sort(names.begin(), names.end());
    return names;
}

// The converter's metadata.jsonl: a JSON object per line with "bin_path", the file's name in the same folder, and
// "centroid" [x, y, z]. By file name; a name listed twice is an error.
std::expected<std::vector<Listed>, std::string> read_metadata(const std::string &directory) {
    const std::string path = directory + "/metadata.jsonl";
    std::expected<std::string, std::string> text = read_file(path);
    if (!text) return std::unexpected(text.error());
    std::vector<Listed> listed;
    size_t line_number = 0;
    for (size_t begin = 0; begin < text->size();) {
        const size_t newline = text->find('\n', begin);
        const size_t end = newline == std::string::npos ? text->size() : newline;
        const std::string_view line(text->data() + begin, end - begin);
        begin = end + 1;
        ++line_number;
        if (line.find_first_not_of(" \t\r") == std::string_view::npos) continue;
        std::expected<JsonValue, JsonParseError> value = json_parse(line);
        if (!value) {
            return std::unexpected(
                std::format("{} line {}: {}", path, line_number, json_format_parse_error(value.error())));
        }
        const JsonValue *bin_path = json_find(*value, "bin_path");
        const JsonValue *centroid = json_find(*value, "centroid");
        if (bin_path == nullptr || bin_path->kind != JsonKind::string || !is_plain_name(bin_path->string_value)
            || centroid == nullptr || centroid->kind != JsonKind::array || centroid->array_items.size() < 2) {
            return std::unexpected(std::format("{} line {}: expected \"bin_path\" (a file name) and \"centroid\" "
                                               "(two numbers or more)",
                                               path, line_number));
        }
        Listed entry;
        entry.file = bin_path->string_value;
        for (size_t axis = 0; axis < 2; ++axis) {
            const JsonValue &number = centroid->array_items[axis];
            if (number.kind == JsonKind::number) {
                entry.centroid[axis] = number.number_value;
            } else if (number.kind == JsonKind::integer) {
                entry.centroid[axis] = static_cast<double>(number.integer_value);
            } else {
                return std::unexpected(std::format("{} line {}: the centroid is not numbers", path, line_number));
            }
        }
        listed.push_back(std::move(entry));
    }
    std::sort(listed.begin(), listed.end(), [](const Listed &left, const Listed &right) {
        return left.file < right.file;
    });
    for (size_t index = 1; index < listed.size(); ++index) {
        if (listed[index].file == listed[index - 1].file) {
            return std::unexpected(std::format("{} names {} twice", path, listed[index].file));
        }
    }
    return listed;
}

// A nuPlan scenario file to its tape: laid over its city, every stride-th frame.
Work pack_nuplan_file(const std::string &path, std::array<double, 2> centroid, std::span<const ReplayCityMap> cities,
                      std::span<const std::vector<unsigned char>> road_is_lane, const ReplayTapeOptions &options) {
    std::expected<ScenarioBin, std::string> scenario = scenario_bin_read(path);
    if (!scenario) return dropped_work(ReplayDrop::unreadable, scenario.error());
    Work work;
    std::expected<ScenarioBin, ReplayDropped> joined = replay_join_city(*scenario, centroid, cities, &work.city);
    if (!joined) {
        work.tape = std::unexpected(joined.error());
        return work;
    }
    std::expected<ScenarioBin, ReplayDropped> frames = replay_subsample(*joined, options);
    if (!frames) {
        work.tape = std::unexpected(frames.error());
        return work;
    }
    work.tape = replay_make_tape(*frames, road_is_lane[static_cast<size_t>(work.city)]);
    return work;
}

// A NuRec scene file to its tape and its map file.
Work pack_nurec_file(const std::string &path, const ReplayTapeOptions &options) {
    std::expected<ScenarioBin, std::string> scene = scenario_bin_read(path);
    if (!scene) return dropped_work(ReplayDrop::unreadable, scene.error());
    if (!scenario_bin_is_reindexed(*scene)) {
        return dropped_work(ReplayDrop::not_reindexed, "an agent's, road's or traffic control's id is not its index");
    }
    Work work;
    std::expected<ScenarioBin, ReplayDropped> frames = replay_subsample(*scene, options);
    if (!frames) {
        work.tape = std::unexpected(frames.error());
        return work;
    }
    const ScenarioBin map = replay_map_only(*scene);
    work.tape = replay_make_tape(*frames, replay_road_is_lane(map));
    if (!work.tape) return work;
    std::expected<std::string, std::string> map_bytes = scenario_bin_serialize(map);
    if (!map_bytes) return dropped_work(ReplayDrop::unreadable, "the scene's map: " + map_bytes.error());
    work.map_bytes = std::move(*map_bytes);
    work.road_count = static_cast<uint32_t>(map.roads.size());
    return work;
}

// function(index) for every index below count, on `threads` threads (this one included).
template <class Function>
void run_parallel(size_t count, int threads, const Function &function) {
    std::atomic<size_t> next{0};
    const auto body = [&] {
        for (size_t index = next.fetch_add(1); index < count; index = next.fetch_add(1)) function(index);
    };
    std::vector<std::jthread> pool;
    for (int thread = 1; thread < threads && static_cast<size_t>(thread) < count; ++thread) pool.emplace_back(body);
    body();
}

void count_drop(ReplayPackDataset &dataset, const std::string &file, const ReplayDropped &drop) {
    const size_t reason = static_cast<size_t>(drop.reason);
    dataset.dropped[reason] += 1;
    if (dataset.examples[reason].size() < kReplayPackExamples) {
        dataset.examples[reason].push_back(ReplayPackExample{file, drop.detail});
    }
}

void count_tape(ReplayPackDataset &dataset, const ReplayTape &tape) {
    dataset.packed += 1;
    dataset.tape_bytes += tape.bytes.size();
    dataset.max_tape_bytes = std::max<uint64_t>(dataset.max_tape_bytes, tape.bytes.size());
    dataset.frames += tape.frame_count;
    dataset.partner_frames += tape.partner_frame_count;
    dataset.max_partners = std::max(dataset.max_partners, tape.max_partner_count);
    dataset.tracks += tape.track_count;
    dataset.max_tracks = std::max(dataset.max_tracks, tape.track_count);
    dataset.traffic_controls += tape.traffic_count;
    dataset.route_lanes += tape.route_length;
    dataset.removed_tracks += tape.removed_track >= 0;
}

// The id a scenario has in the store: the file's, or the file's name when it has none.
void settle_id(ReplayTape &tape, const std::string &file) {
    if (tape.id.empty()) tape.id = std::filesystem::path(file).stem().string();
    if (tape.id.size() >= SIM_REPLAY_ID_BYTES) tape.id.resize(SIM_REPLAY_ID_BYTES - 1);
}

int64_t dropped_total(const ReplayPackDataset &dataset) {
    int64_t total = 0;
    for (const int64_t count : dataset.dropped) total += count;
    return total;
}

void print_progress(const ReplayPackDataset &dataset, int64_t done, double seconds) {
    std::println("{}: {} of {} files, {} packed, {} dropped, {:.2f} GB of tapes, {:.0f} s", dataset.name, done,
                 dataset.listed, dataset.packed, dropped_total(dataset),
                 static_cast<double>(dataset.tape_bytes) / 1e9, seconds);
    std::fflush(stdout);
}

std::string no_tape_message(const ReplayPackDataset &dataset) {
    std::string message = std::format("none of the {} files of {} could be packed", dataset.listed, dataset.name);
    for (size_t reason = 0; reason < kReplayDropCount; ++reason) {
        if (dataset.examples[reason].empty()) continue;
        const ReplayPackExample &example = dataset.examples[reason][0];
        message += std::format(" ({} x {}, as {}: {})", dataset.dropped[reason],
                               replay_drop_name(static_cast<ReplayDrop>(reason)), example.file, example.detail);
    }
    return message;
}

}  // namespace

std::expected<ReplayPackReport, std::string> replay_pack(const ReplayPackOptions &options) {
    const Clock::time_point start = Clock::now();
    const bool with_nuplan = !options.nuplan_dir.empty();
    const bool with_nurec = !options.nurec_dir.empty();
    if (options.output_dir.empty()) return std::unexpected("packing needs an output folder");
    if (!with_nuplan && !with_nurec) return std::unexpected("packing needs a nuPlan or a NuRec folder");
    if (with_nuplan && (options.nuplan_city_dir.empty() || options.nuplan_city_source_ids_dir.empty())) {
        return std::unexpected("nuPlan scenarios need the city maps, with and without the source's lane ids");
    }
    if (options.threads < 1 || options.limit < 0 || options.tape.stride < 1 || options.tape.frame_count < 2) {
        return std::unexpected(std::format("threads {}, limit {}, stride {} and frames {} must be >= 1, 0, 1 and 2",
                                           options.threads, options.limit, options.tape.stride,
                                           options.tape.frame_count));
    }
    const std::string store_path = options.output_dir + "/" + kReplayStoreFile;
    const std::string map_dir = options.output_dir + "/" + kReplayMapFolder;
    std::error_code no_error;
    if (std::filesystem::exists(store_path, no_error)) {
        return std::unexpected(store_path + " exists: pack into a new folder");
    }

    ReplayPackReport report;
    report.tape = options.tape;
    report.threads = options.threads;
    report.trig_fingerprint = sim_replay_trig_fingerprint();

    // The folders' listings, before anything is written.
    std::vector<ReplayCityMap> cities;
    std::vector<std::vector<unsigned char>> city_lanes;
    std::vector<Listed> nuplan_files, nurec_files;
    int64_t nuplan_unlisted = 0;
    if (with_nuplan) {
        std::expected<std::vector<Listed>, std::string> city_list = read_metadata(options.nuplan_city_dir);
        if (!city_list) return std::unexpected(city_list.error());
        if (city_list->empty()) return std::unexpected(options.nuplan_city_dir + "/metadata.jsonl names no city map");
        for (const Listed &entry : *city_list) {
            std::expected<ReplayCityMap, std::string> city
                = replay_load_city(options.nuplan_city_dir + "/" + entry.file,
                                   options.nuplan_city_source_ids_dir + "/" + entry.file, entry.centroid);
            if (!city) return std::unexpected("city map " + entry.file + ": " + city.error());
            city_lanes.push_back(replay_road_is_lane(city->map));
            cities.push_back(std::move(*city));
        }
        std::expected<std::vector<Listed>, std::string> listed = read_metadata(options.nuplan_dir);
        if (!listed) return std::unexpected(listed.error());
        std::expected<std::vector<std::string>, std::string> present = list_bins(options.nuplan_dir);
        if (!present) return std::unexpected(present.error());
        for (const std::string &name : *present) {
            const auto at = std::lower_bound(listed->begin(), listed->end(), name,
                                             [](const Listed &entry, const std::string &file) {
                                                 return entry.file < file;
                                             });
            nuplan_unlisted += at == listed->end() || at->file != name;
        }
        nuplan_files = std::move(*listed);
        if (options.limit > 0 && nuplan_files.size() > static_cast<size_t>(options.limit)) {
            nuplan_files.resize(static_cast<size_t>(options.limit));
        }
    }
    if (with_nurec) {
        std::expected<std::vector<std::string>, std::string> present = list_bins(options.nurec_dir);
        if (!present) return std::unexpected(present.error());
        for (std::string &name : *present) nurec_files.push_back(Listed{std::move(name), {}});
        if (options.limit > 0 && nurec_files.size() > static_cast<size_t>(options.limit)) {
            nurec_files.resize(static_cast<size_t>(options.limit));
        }
    }
    if (with_nuplan && nuplan_files.empty()) {
        return std::unexpected(options.nuplan_dir + "/metadata.jsonl names no scenario file");
    }
    if (with_nurec && nurec_files.empty()) return std::unexpected(options.nurec_dir + " holds no .bin file");

    if (std::expected<void, std::string> made = create_directories(map_dir); !made) {
        return std::unexpected(made.error());
    }
    std::expected<ReplayStoreWriter, std::string> writer = replay_store_begin(store_path, options.tape);
    if (!writer) return std::unexpected(writer.error());

    // One dataset: the work on its files in chunks of the threads' size, the tapes appended in the files' order.
    const size_t chunk_size = static_cast<size_t>(options.threads) * 32;
    constexpr uint32_t no_map = UINT32_MAX;
    std::vector<uint32_t> city_map(cities.size(), no_map);  // a city's map index in the store, once it is used
    const auto pack_dataset = [&](const char *name, const std::vector<Listed> &files, const std::string &directory,
                                  bool nuplan) -> std::expected<void, std::string> {
        ReplayPackDataset dataset;
        dataset.name = name;
        dataset.listed = static_cast<int64_t>(files.size());
        dataset.unlisted = nuplan ? nuplan_unlisted : 0;
        if (std::expected<void, std::string> begun = replay_store_begin_dataset(*writer, name); !begun) return begun;
        double last_progress = seconds_since(start);
        std::vector<Work> works;
        for (size_t begin = 0; begin < files.size(); begin += chunk_size) {
            const size_t count = std::min(chunk_size, files.size() - begin);
            works.assign(count, Work{});
            run_parallel(count, options.threads, [&](size_t index) {
                const Listed &entry = files[begin + index];
                const std::string path = directory + "/" + entry.file;
                works[index] = nuplan ? pack_nuplan_file(path, entry.centroid, cities, city_lanes, options.tape)
                                      : pack_nurec_file(path, options.tape);
            });
            for (size_t index = 0; index < count; ++index) {
                Work &work = works[index];
                const std::string &file = files[begin + index].file;
                if (!work.tape) {
                    count_drop(dataset, file, work.tape.error());
                    continue;
                }
                uint32_t map = no_map;
                if (nuplan) {
                    const size_t city = static_cast<size_t>(work.city);
                    if (city_map[city] == no_map) {
                        // the first scenario of this city: its map file joins the store, byte for byte
                        const std::string &map_file = cities[city].file_name;
                        std::expected<std::string, std::string> bytes
                            = read_file(options.nuplan_city_dir + "/" + map_file);
                        if (!bytes) return std::unexpected(bytes.error());
                        if (std::expected<void, std::string> written = write_file(map_dir + "/" + map_file, *bytes);
                            !written) {
                            return written;
                        }
                        std::expected<uint32_t, std::string> added = replay_store_add_map(
                            *writer, map_file, *bytes, static_cast<uint32_t>(cities[city].map.roads.size()));
                        if (!added) return std::unexpected(added.error());
                        city_map[city] = *added;
                        dataset.map_count += 1;
                        dataset.map_bytes += bytes->size();
                    }
                    map = city_map[city];
                } else {
                    if (std::expected<void, std::string> written = write_file(map_dir + "/" + file, work.map_bytes);
                        !written) {
                        return written;
                    }
                    std::expected<uint32_t, std::string> added
                        = replay_store_add_map(*writer, file, work.map_bytes, work.road_count);
                    if (!added) return std::unexpected(added.error());
                    map = *added;
                    dataset.map_count += 1;
                    dataset.map_bytes += work.map_bytes.size();
                }
                settle_id(*work.tape, file);
                if (std::expected<void, std::string> added = replay_store_add_tape(*writer, *work.tape, map);
                    !added) {
                    return added;
                }
                count_tape(dataset, *work.tape);
            }
            if (options.progress && seconds_since(start) - last_progress >= 10.0) {
                last_progress = seconds_since(start);
                print_progress(dataset, static_cast<int64_t>(begin + count), last_progress);
            }
        }
        if (options.progress) print_progress(dataset, dataset.listed, seconds_since(start));
        if (dataset.packed == 0) return std::unexpected(no_tape_message(dataset));
        report.datasets.push_back(std::move(dataset));
        return {};
    };
    if (with_nuplan) {
        if (std::expected<void, std::string> packed = pack_dataset(kReplayNuplanDataset, nuplan_files,
                                                                    options.nuplan_dir, true);
            !packed) {
            return std::unexpected(packed.error());
        }
        for (size_t city = 0; city < cities.size(); ++city) {
            if (city_map[city] == no_map) continue;
            const SimReplayStoreMap &map = writer->maps[city_map[city]];
            report.maps.push_back(ReplayPackMap{map.file, map.road_count, map.scenario_count});
        }
    }
    if (with_nurec) {
        if (std::expected<void, std::string> packed = pack_dataset(kReplayNurecDataset, nurec_files,
                                                                    options.nurec_dir, false);
            !packed) {
            return std::unexpected(packed.error());
        }
    }
    if (std::expected<void, std::string> finished = replay_store_finish(*writer); !finished) {
        return std::unexpected(finished.error());
    }
    report.store_bytes = writer->header.file_bytes;
    report.seconds = seconds_since(start);
    if (std::expected<void, std::string> written
        = write_file(options.output_dir + "/" + kReplayReportFile, replay_pack_report_json(report) + "\n");
        !written) {
        return std::unexpected(written.error());
    }
    return report;
}

std::string replay_pack_report_json(const ReplayPackReport &report) {
    const auto mean = [](uint64_t sum, int64_t count) {
        return json_number(count > 0 ? static_cast<double>(sum) / static_cast<double>(count) : 0.0);
    };
    const auto integer = [](uint64_t value) { return json_integer(static_cast<int64_t>(value)); };
    JsonValue root = json_object();
    json_object_set(root, "frame_stride", json_integer(report.tape.stride));
    json_object_set(root, "frame_count", json_integer(report.tape.frame_count));
    json_object_set(root, "threads", json_integer(report.threads));
    json_object_set(root, "seconds", json_number(report.seconds));
    json_object_set(root, "store_bytes", integer(report.store_bytes));
    json_object_set(root, "trig_fingerprint", json_string(std::format("{:016x}", report.trig_fingerprint)));
    JsonValue datasets = json_array();
    for (const ReplayPackDataset &dataset : report.datasets) {
        JsonValue entry = json_object();
        json_object_set(entry, "name", json_string(dataset.name));
        json_object_set(entry, "files", json_integer(dataset.listed));
        json_object_set(entry, "files_not_in_metadata", json_integer(dataset.unlisted));
        json_object_set(entry, "packed", json_integer(dataset.packed));
        json_object_set(entry, "dropped", json_integer(dropped_total(dataset)));
        JsonValue reasons = json_object();
        JsonValue examples = json_object();
        for (size_t reason = 0; reason < kReplayDropCount; ++reason) {
            if (dataset.dropped[reason] == 0) continue;
            const char *name = replay_drop_name(static_cast<ReplayDrop>(reason));
            json_object_set(reasons, name, json_integer(dataset.dropped[reason]));
            JsonValue list = json_array();
            for (const ReplayPackExample &example : dataset.examples[reason]) {
                JsonValue item = json_object();
                json_object_set(item, "file", json_string(example.file));
                // a detail may quote a file's bytes
                json_object_set(item, "detail",
                                json_string(utf8_is_valid(example.detail) ? example.detail : "(not text)"));
                json_array_append(list, std::move(item));
            }
            json_object_set(examples, name, std::move(list));
        }
        json_object_set(entry, "dropped_by_reason", std::move(reasons));
        json_object_set(entry, "dropped_examples", std::move(examples));
        json_object_set(entry, "maps", json_integer(dataset.map_count));
        json_object_set(entry, "map_bytes", integer(dataset.map_bytes));
        json_object_set(entry, "tape_bytes", integer(dataset.tape_bytes));
        json_object_set(entry, "tape_bytes_mean", mean(dataset.tape_bytes, dataset.packed));
        json_object_set(entry, "tape_bytes_max", integer(dataset.max_tape_bytes));
        json_object_set(entry, "agents_mean", mean(dataset.tracks, dataset.packed));
        json_object_set(entry, "agents_max", json_integer(dataset.max_tracks));
        json_object_set(entry, "partners_per_frame_mean",
                        mean(dataset.partner_frames, static_cast<int64_t>(dataset.frames)));
        json_object_set(entry, "partners_per_frame_max", json_integer(dataset.max_partners));
        json_object_set(entry, "traffic_controls_mean", mean(dataset.traffic_controls, dataset.packed));
        json_object_set(entry, "route_lanes_mean", mean(dataset.route_lanes, dataset.packed));
        json_object_set(entry, "scenarios_with_a_removed_agent", json_integer(dataset.removed_tracks));
        json_array_append(datasets, std::move(entry));
    }
    json_object_set(root, "datasets", std::move(datasets));
    JsonValue maps = json_array();
    for (const ReplayPackMap &map : report.maps) {
        JsonValue entry = json_object();
        json_object_set(entry, "file", json_string(map.file));
        json_object_set(entry, "roads", json_integer(map.road_count));
        json_object_set(entry, "scenarios", json_integer(map.scenario_count));
        json_array_append(maps, std::move(entry));
    }
    json_object_set(root, "city_maps", std::move(maps));
    return json_write(root);
}

namespace {

// The opened store of a store directory, closed with the scope.
struct OpenStore {
    SimReplayStore *handle = nullptr;
    OpenStore() = default;
    OpenStore(const OpenStore &) = delete;
    OpenStore &operator=(const OpenStore &) = delete;
    ~OpenStore() { sim_replay_store_close(handle); }
};

std::expected<void, std::string> open_store(const std::string &store_dir, OpenStore &store) {
    char error[SIM_ERROR_CAPACITY] = {};
    store.handle = sim_replay_store_open((store_dir + "/" + kReplayStoreFile).c_str(), error, sizeof error);
    if (store.handle == nullptr) return std::unexpected(std::string(error));
    return {};
}

}  // namespace

std::expected<ReplayStoreCheck, std::string> replay_store_check(const std::string &store_dir, int threads) {
    const Clock::time_point start = Clock::now();
    if (threads < 1) return std::unexpected("a check needs a thread");
    OpenStore store;
    if (std::expected<void, std::string> opened = open_store(store_dir, store); !opened) {
        return std::unexpected(opened.error());
    }
    const SimReplayStoreHeader *header = sim_replay_store_header(store.handle);
    if (header->trig_fingerprint != sim_replay_trig_fingerprint()) {
        return std::unexpected(std::format("{}: the store was packed where cosf and sinf give other bits than here "
                                           "(fingerprint {:016x}, here {:016x}): pack it on this kind of machine",
                                           store_dir, header->trig_fingerprint, sim_replay_trig_fingerprint()));
    }

    // The first failure by index, so that the message does not depend on the threads.
    std::mutex mutex;
    size_t failed_index = SIZE_MAX;
    std::string failure;
    const auto fail = [&](size_t index, std::string message) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (index < failed_index) {
            failed_index = index;
            failure = std::move(message);
        }
    };
    run_parallel(header->map_count, threads, [&](size_t index) {
        const SimReplayStoreMap *map = sim_replay_store_map(store.handle, static_cast<int>(index));
        const std::string path = store_dir + "/" + kReplayMapFolder + "/" + map->file;
        std::expected<std::string, std::string> bytes = read_file(path);
        if (!bytes) return fail(index, bytes.error());
        if (bytes->size() != map->file_bytes || replay_file_hash(*bytes) != map->file_hash) {
            return fail(index, path + " is not the map file the store was packed with (size or hash differ)");
        }
        std::expected<ScenarioBin, std::string> content = scenario_bin_parse(*bytes);
        if (!content) return fail(index, path + ": " + content.error());
        if (content->roads.size() != map->road_count) {
            return fail(index, std::format("{} has {} roads, the store says {}", path, content->roads.size(),
                                           map->road_count));
        }
    });
    if (failed_index != SIZE_MAX) return std::unexpected(failure);
    run_parallel(header->scenario_count, threads, [&](size_t index) {
        char error[SIM_ERROR_CAPACITY] = {};
        if (sim_replay_store_check_tape(store.handle, static_cast<int>(index), error, sizeof error) != 0) {
            fail(index, store_dir + ": " + error);
        }
    });
    if (failed_index != SIZE_MAX) return std::unexpected(failure);

    ReplayStoreCheck check;
    check.scenario_count = header->scenario_count;
    check.map_count = header->map_count;
    check.store_bytes = header->file_bytes;
    check.partner_frame_count = header->partner_frame_count;
    check.seconds = seconds_since(start);
    return check;
}

std::expected<std::string, std::string> replay_store_info(const std::string &store_dir, int map_limit) {
    OpenStore store;
    if (std::expected<void, std::string> opened = open_store(store_dir, store); !opened) {
        return std::unexpected(opened.error());
    }
    const SimReplayStoreHeader *header = sim_replay_store_header(store.handle);
    std::string text;
    text += std::format("store      {}/{}: version {}, {} bytes ({:.2f} GB)\n", store_dir, kReplayStoreFile,
                        header->version, header->file_bytes, static_cast<double>(header->file_bytes) / 1e9);
    text += std::format("scenarios  {} in {} datasets on {} maps\n", header->scenario_count, header->dataset_count,
                        header->map_count);
    text += std::format("frames     {} to {} per scenario, one of every {} log frames\n", header->min_frame_count,
                        header->max_frame_count, header->frame_stride);
    text += std::format("partners   {} partner frames, at most {} in a frame; at most {} agents, {} traffic controls, "
                        "{} route lanes\n",
                        header->partner_frame_count, header->max_partner_count, header->max_track_count,
                        header->max_traffic_count, header->max_route_length);
    const bool same_trig = header->trig_fingerprint == sim_replay_trig_fingerprint();
    text += std::format("cosf/sinf  fingerprint {:016x}, {}\n", header->trig_fingerprint,
                        same_trig ? "this machine's" : "NOT this machine's");
    for (uint32_t index = 0; index < header->dataset_count; ++index) {
        const SimReplayStoreDataset *dataset = sim_replay_store_dataset(store.handle, static_cast<int>(index));
        uint64_t tape_bytes = 0, partner_frames = 0, frames = 0;
        for (uint32_t scenario = 0; scenario < dataset->scenario_count; ++scenario) {
            const SimReplayStoreScenario *entry
                = sim_replay_store_scenario(store.handle, static_cast<int>(dataset->first_scenario + scenario));
            tape_bytes += entry->tape_bytes;
            partner_frames += entry->partner_frame_count;
            frames += entry->frame_count;
        }
        text += std::format("dataset    {}: {} scenarios from {}, {:.2f} GB of tapes ({:.0f} KB each), {:.1f} "
                            "partners per frame\n",
                            dataset->name, dataset->scenario_count, dataset->first_scenario,
                            static_cast<double>(tape_bytes) / 1e9,
                            static_cast<double>(tape_bytes) / 1e3 / static_cast<double>(dataset->scenario_count),
                            static_cast<double>(partner_frames) / static_cast<double>(frames));
    }
    const uint32_t shown = std::min(header->map_count, static_cast<uint32_t>(std::max(map_limit, 0)));
    for (uint32_t index = 0; index < shown; ++index) {
        const SimReplayStoreMap *map = sim_replay_store_map(store.handle, static_cast<int>(index));
        text += std::format("map {:<6} {}: {} roads, {} bytes, {} scenarios\n", index, map->file, map->road_count,
                            map->file_bytes, map->scenario_count);
    }
    if (shown < header->map_count) text += std::format("           and {} more maps\n", header->map_count - shown);
    return text;
}

}  // namespace spc
