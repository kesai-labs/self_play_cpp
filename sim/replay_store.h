/* The scenario store of log-replay training, read side: the file mapped read-only and checked (sim_api.h
 * sim_replay_store_*; sim/replay_store_format.h has the layout).
 *
 * Included by sim.c. The mapping is the file's pages in the page cache, shared by every process that maps the store;
 * sim_replay_store_populate maps all of them in the calling process at once, which a trainer does before its first
 * step. Two levels of checking:
 *   - sim_replay_store_open checks the header and the four tables completely (every offset, count and name), so the
 *     accessors below are safe on any file that opens;
 *   - sim_replay_store_check_tape checks one tape completely (every offset, count and index inside it, and the
 *     invariants a tape environment relies on, among them that a block's displacements are the distances between its
 *     poses and the previous ones). It reads the whole tape, so nothing runs it per episode: the packer runs it over
 *     every tape (spc_replay_pack check), and so does whoever copies a store.
 */
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct SimReplayStore {
    const unsigned char *bytes; /* the mapping */
    size_t size;
    const SimReplayStoreHeader *header;
    const SimReplayStoreMap *maps;
    const SimReplayStoreDataset *datasets;
    const SimReplayStoreScenario *scenarios;
    const char *ids;
};

/* A table of `count` entries of `entry_bytes` at `offset` lies inside a file of `size` bytes, aligned. */
static int sim_replay_table_fits(uint64_t offset, uint64_t count, uint64_t entry_bytes, uint64_t size) {
    return offset % SIM_REPLAY_ALIGN == 0 && offset <= size && count <= (size - offset) / entry_bytes;
}

/* text[0, capacity) holds a NUL, and at least one character before it. */
static int sim_replay_is_name(const char *text, size_t capacity) {
    return text[0] != '\0' && memchr(text, '\0', capacity) != NULL;
}

static int sim_replay_store_check_tables(const SimReplayStore *store, char *error, size_t error_capacity) {
    const SimReplayStoreHeader *header = store->header;
    const uint64_t size = store->size;
    if (memcmp(header->magic, SIM_REPLAY_STORE_MAGIC, sizeof header->magic) != 0) {
        return sim_fail(error, error_capacity, "not a scenario store (the first 8 bytes are not %s)",
                        SIM_REPLAY_STORE_MAGIC);
    }
    if (header->version != SIM_REPLAY_STORE_VERSION || header->header_bytes != sizeof(SimReplayStoreHeader)) {
        return sim_fail(error, error_capacity, "store version %u with a %u-byte header; this build reads version %u",
                        header->version, header->header_bytes, SIM_REPLAY_STORE_VERSION);
    }
    if (header->file_bytes != size) {
        return sim_fail(error, error_capacity, "the store says it has %llu bytes, the file has %llu (a partial copy?)",
                        (unsigned long long) header->file_bytes, (unsigned long long) size);
    }
    if (header->map_count == 0 || header->dataset_count == 0 || header->scenario_count == 0) {
        return sim_fail(error, error_capacity, "the store has %u maps, %u datasets and %u scenarios; each must be > 0",
                        header->map_count, header->dataset_count, header->scenario_count);
    }
    if (header->scenario_count > (uint32_t) INT32_MAX || header->map_count > (uint32_t) INT32_MAX) {
        return sim_fail(error, error_capacity, "the store's counts do not fit an int");
    }
    if (!sim_replay_table_fits(header->maps_offset, header->map_count, sizeof(SimReplayStoreMap), size)
        || !sim_replay_table_fits(header->datasets_offset, header->dataset_count, sizeof(SimReplayStoreDataset), size)
        || !sim_replay_table_fits(header->scenarios_offset, header->scenario_count, sizeof(SimReplayStoreScenario),
                                  size)
        || !sim_replay_table_fits(header->ids_offset, header->scenario_count, SIM_REPLAY_ID_BYTES, size)
        || header->tapes_offset % SIM_REPLAY_ALIGN != 0 || header->tapes_offset < sizeof(SimReplayStoreHeader)
        || header->tapes_offset > size) {
        return sim_fail(error, error_capacity, "a table of the store lies outside the file or is not aligned");
    }
    if (header->min_frame_count < 2 || header->min_frame_count > header->max_frame_count
        || header->max_frame_count > SIM_REPLAY_MAX_FRAMES || header->max_track_count > SIM_REPLAY_MAX_TRACKS
        || header->max_track_count < 1 || header->max_partner_count >= header->max_track_count) {
        return sim_fail(error, error_capacity, "the store's maxima are impossible (frames %u to %u, tracks %u, "
                                               "partners %u)",
                        header->min_frame_count, header->max_frame_count, header->max_track_count,
                        header->max_partner_count);
    }
    for (uint32_t i = 0; i < header->map_count; i++) {
        const SimReplayStoreMap *map = &store->maps[i];
        if (!sim_replay_is_name(map->file, sizeof map->file) || strchr(map->file, '/') != NULL) {
            return sim_fail(error, error_capacity, "map %u of the store has no plain file name", i);
        }
        if (map->road_count == 0 || map->road_count > (uint32_t) INT32_MAX) {
            return sim_fail(error, error_capacity, "map %u (%s) of the store has %u roads", i, map->file,
                            map->road_count);
        }
    }
    uint64_t next_scenario = 0;
    for (uint32_t i = 0; i < header->dataset_count; i++) {
        const SimReplayStoreDataset *dataset = &store->datasets[i];
        if (!sim_replay_is_name(dataset->name, sizeof dataset->name)) {
            return sim_fail(error, error_capacity, "dataset %u of the store has no name", i);
        }
        if (dataset->first_scenario != next_scenario || dataset->scenario_count == 0) {
            return sim_fail(error, error_capacity, "dataset %u (%s) is not the scenarios after dataset %u's", i,
                            dataset->name, i == 0 ? 0 : i - 1);
        }
        next_scenario += dataset->scenario_count;
    }
    if (next_scenario != header->scenario_count) {
        return sim_fail(error, error_capacity, "the datasets hold %llu scenarios, the store %u",
                        (unsigned long long) next_scenario, header->scenario_count);
    }
    uint32_t dataset_idx = 0;
    for (uint32_t i = 0; i < header->scenario_count; i++) {
        const SimReplayStoreScenario *scenario = &store->scenarios[i];
        while (i >= store->datasets[dataset_idx].first_scenario + store->datasets[dataset_idx].scenario_count) {
            dataset_idx++;
        }
        if (scenario->tape_offset % SIM_REPLAY_ALIGN != 0 || scenario->tape_bytes % SIM_REPLAY_ALIGN != 0
            || scenario->tape_bytes < sizeof(SimReplayTapeHeader) || scenario->tape_offset < header->tapes_offset
            || scenario->tape_offset > size || scenario->tape_bytes > size - scenario->tape_offset) {
            return sim_fail(error, error_capacity, "scenario %u: its tape lies outside the file or is not aligned", i);
        }
        if (scenario->map >= header->map_count || scenario->dataset != dataset_idx) {
            return sim_fail(error, error_capacity, "scenario %u names map %u and dataset %u", i, scenario->map,
                            scenario->dataset);
        }
        if (scenario->frame_count < header->min_frame_count || scenario->frame_count > header->max_frame_count
            || scenario->track_count < 1 || scenario->track_count > header->max_track_count) {
            return sim_fail(error, error_capacity, "scenario %u has %u frames and %u tracks, outside the store's range",
                            i, scenario->frame_count, scenario->track_count);
        }
        if (!sim_replay_is_name(store->ids + (size_t) i * SIM_REPLAY_ID_BYTES, SIM_REPLAY_ID_BYTES)) {
            return sim_fail(error, error_capacity, "scenario %u has no id", i);
        }
    }
    return 0;
}

SimReplayStore *sim_replay_store_open(const char *path, char *error, size_t error_capacity) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        sim_fail(error, error_capacity, "opening the scenario store %s failed: %s", path, strerror(errno));
        return NULL;
    }
    struct stat status;
    if (fstat(fd, &status) != 0 || !S_ISREG(status.st_mode)) {
        sim_fail(error, error_capacity, "the scenario store %s is not a regular file", path);
        close(fd);
        return NULL;
    }
    if ((uint64_t) status.st_size < sizeof(SimReplayStoreHeader)) {
        sim_fail(error, error_capacity, "the scenario store %s has %lld bytes, less than a header", path,
                 (long long) status.st_size);
        close(fd);
        return NULL;
    }
    size_t size = (size_t) status.st_size;
    void *bytes = mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0);
    int map_errno = errno;
    close(fd); /* the mapping keeps the file */
    if (bytes == MAP_FAILED) {
        sim_fail(error, error_capacity, "mapping the scenario store %s failed: %s", path, strerror(map_errno));
        return NULL;
    }
    SimReplayStore *store = (SimReplayStore *) calloc(1, sizeof(SimReplayStore));
    if (store == NULL) {
        munmap(bytes, size);
        sim_fail(error, error_capacity, "out of memory opening the scenario store");
        return NULL;
    }
    store->bytes = (const unsigned char *) bytes;
    store->size = size;
    store->header = (const SimReplayStoreHeader *) bytes;
    /* the table pointers are used only after sim_replay_store_check_tables found the tables inside the file */
    char reason[SIM_ERROR_CAPACITY] = {0};
    const SimReplayStoreHeader *header = store->header;
    int tables_inside = header->maps_offset <= size && header->datasets_offset <= size
        && header->scenarios_offset <= size && header->ids_offset <= size;
    if (tables_inside) {
        store->maps = (const SimReplayStoreMap *) (store->bytes + header->maps_offset);
        store->datasets = (const SimReplayStoreDataset *) (store->bytes + header->datasets_offset);
        store->scenarios = (const SimReplayStoreScenario *) (store->bytes + header->scenarios_offset);
        store->ids = (const char *) (store->bytes + header->ids_offset);
    }
    /* The order of the checks inside matters: nothing reads a table before the header says it fits. */
    if (memcmp(header->magic, SIM_REPLAY_STORE_MAGIC, sizeof header->magic) != 0 || !tables_inside
        || sim_replay_store_check_tables(store, reason, sizeof reason) != 0) {
        if (reason[0] == '\0') {
            snprintf(reason, sizeof reason, "not a scenario store, or its tables lie outside the file");
        }
        sim_fail(error, error_capacity, "%s: %s", path, reason);
        sim_replay_store_close(store);
        return NULL;
    }
    return store;
}

/* Linux 5.14 and glibc 2.34; the number is the kernel's on every architecture. */
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif

/* Why at once and not as the steps read the tapes: a page of a file mapping is mapped by the first read that finds
 * it missing, in a page fault. Most file systems map the 16 pages around it in the same fault; CephFS maps one, and
 * the faults of all processes on the file wait for each other. On the store of the nuPlan train split (67 GB, 16.4
 * million pages; AGENTS.md section 12, jobs 13166 and 13169) one thread took 3.2 million faults in its first 3,000
 * steps of 1,024 rows and a step 5.3 ms instead of 4.3, and with the 120 simulator threads of two ranks faulting
 * the first epoch took five times as long as the seventh. Here one thread per process maps them before any step:
 * 7 s for that store from CephFS, 190 s each for eight processes at once (job 13172; sim/README.md). */
int sim_replay_store_populate(const SimReplayStore *store, char *error, size_t error_capacity) {
    /* A call holds the address space's lock, which a thread that maps or unmaps memory waits for: a GiB per call. */
    const size_t call_bytes = (size_t) 1 << 30;
    for (size_t offset = 0; offset < store->size; offset += call_bytes) {
        const size_t rest = store->size - offset;
        int status;
        do {
            status = madvise((void *) (store->bytes + offset), rest < call_bytes ? rest : call_bytes,
                             MADV_POPULATE_READ);
        } while (status != 0 && errno == EINTR);
        if (status != 0) {
            const char *reason = errno == EFAULT ? "the file cannot be read there (it ends earlier than when it "
                                                   "was opened, or the read failed)"
                : errno == EINVAL ? "the kernel does not know MADV_POPULATE_READ (Linux 5.14)"
                : strerror(errno);
            return sim_fail(error, error_capacity, "mapping the pages of the scenario store failed in the bytes from "
                            "%zu of %zu: %s", offset, store->size, reason);
        }
    }
    return 0;
}

void sim_replay_store_close(SimReplayStore *store) {
    if (store == NULL) {
        return;
    }
    munmap((void *) store->bytes, store->size);
    free(store);
}

const SimReplayStoreHeader *sim_replay_store_header(const SimReplayStore *store) {
    return store->header;
}

const SimReplayStoreMap *sim_replay_store_map(const SimReplayStore *store, int map) {
    return &store->maps[map];
}

const SimReplayStoreDataset *sim_replay_store_dataset(const SimReplayStore *store, int dataset) {
    return &store->datasets[dataset];
}

const SimReplayStoreScenario *sim_replay_store_scenario(const SimReplayStore *store, int scenario) {
    return &store->scenarios[scenario];
}

const char *sim_replay_store_scenario_id(const SimReplayStore *store, int scenario) {
    return store->ids + (size_t) scenario * SIM_REPLAY_ID_BYTES;
}

const SimReplayTapeHeader *sim_replay_store_tape(const SimReplayStore *store, int scenario) {
    return (const SimReplayTapeHeader *) (store->bytes + store->scenarios[scenario].tape_offset);
}

/* `count` entries of `entry_bytes` at `offset` lie inside a tape of `tape_bytes`, 4-byte aligned. */
static int sim_replay_section_fits(uint32_t offset, uint64_t count, uint64_t entry_bytes, uint32_t tape_bytes) {
    return offset % 4 == 0 && offset >= sizeof(SimReplayTapeHeader) && offset <= tape_bytes
        && count <= (tape_bytes - offset) / entry_bytes;
}

int sim_replay_store_check_tape(const SimReplayStore *store, int scenario_idx, char *error, size_t error_capacity) {
    if (scenario_idx < 0 || (uint32_t) scenario_idx >= store->header->scenario_count) {
        return sim_fail(error, error_capacity, "the store has no scenario %d", scenario_idx);
    }
    const SimReplayStoreScenario *scenario = &store->scenarios[scenario_idx];
    const SimReplayTapeHeader *tape = sim_replay_store_tape(store, scenario_idx);
    const unsigned char *base = (const unsigned char *) tape;
    const char *id = sim_replay_store_scenario_id(store, scenario_idx);
    const uint32_t tape_bytes = scenario->tape_bytes;
    const uint32_t frames = tape->frame_count;
    const uint32_t tracks = tape->track_count;
    if (tape->tape_bytes != tape_bytes || tape->scenario != (uint32_t) scenario_idx || tape->map != scenario->map
        || frames != scenario->frame_count || tracks != scenario->track_count) {
        return sim_fail(error, error_capacity, "scenario %d (%s): the tape's header is not the scenario table's entry",
                        scenario_idx, id);
    }
    const uint32_t road_count = store->maps[tape->map].road_count;
    if (frames < 2 || tracks < 1 || tape->route_length < 1 || tape->traffic_count > (uint32_t) INT32_MAX
        || !isfinite(tape->log_dt) || !(tape->log_dt > 0.0f)) {
        return sim_fail(error, error_capacity, "scenario %d (%s): %u frames, %u tracks, a route of %u, log_dt %g",
                        scenario_idx, id, frames, tracks, tape->route_length, (double) tape->log_dt);
    }
    if (!sim_replay_section_fits(tape->ego_log_offset, frames,
                                 SIM_REPLAY_EGO_FLOAT_ARRAYS * sizeof(float) + sizeof(int32_t), tape_bytes)
        || !sim_replay_section_fits(tape->route_offset, tape->route_length, sizeof(int32_t), tape_bytes)
        || tape->track_types_offset < sizeof(SimReplayTapeHeader) || tape->track_types_offset > tape_bytes
        || tracks > tape_bytes - tape->track_types_offset
        || !sim_replay_section_fits(tape->frames_offset, frames, sizeof(SimReplayTapeFrame), tape_bytes)
        || !sim_replay_section_fits(tape->traffic_offset, tape->traffic_count, sizeof(SimReplayTapeTraffic),
                                    tape_bytes)) {
        return sim_fail(error, error_capacity, "scenario %d (%s): a section lies outside the tape", scenario_idx, id);
    }
    if (tape->ego_type != VEHICLE) {
        return sim_fail(error, error_capacity, "scenario %d (%s): the ego has type %d, a tape's ego is a vehicle",
                        scenario_idx, id, tape->ego_type);
    }
    const float *ego_log = (const float *) (base + tape->ego_log_offset);
    const int32_t *ego_valid = (const int32_t *) (ego_log + (size_t) frames * SIM_REPLAY_EGO_FLOAT_ARRAYS);
    for (uint32_t t = 0; t < frames; t++) {
        if (ego_valid[t] != 1) {
            return sim_fail(error, error_capacity, "scenario %d (%s): the ego is not valid in frame %u", scenario_idx,
                            id, t);
        }
        for (uint32_t array = 0; array < SIM_REPLAY_EGO_FLOAT_ARRAYS; array++) {
            if (!isfinite(ego_log[(size_t) array * frames + t])) {
                return sim_fail(error, error_capacity, "scenario %d (%s): the ego's log holds a number that is not "
                                                       "finite in frame %u",
                                scenario_idx, id, t);
            }
        }
    }
    const int32_t *route = (const int32_t *) (base + tape->route_offset);
    for (uint32_t i = 0; i < tape->route_length; i++) {
        if (route[i] < 0 || (uint32_t) route[i] >= road_count) {
            return sim_fail(error, error_capacity, "scenario %d (%s): route lane %d is no road of map %s",
                            scenario_idx, id, route[i], store->maps[tape->map].file);
        }
    }
    const SimReplayTapeTraffic *traffic = (const SimReplayTapeTraffic *) (base + tape->traffic_offset);
    for (uint32_t k = 0; k < tape->traffic_count; k++) {
        const SimReplayTapeTraffic *element = &traffic[k];
        if ((element->state_count != 0 && element->state_count != frames)
            || (element->state_count != 0
                && !sim_replay_section_fits(element->states_offset, element->state_count, sizeof(int32_t), tape_bytes))
            || (element->controlled_count != 0
                && !sim_replay_section_fits(element->controlled_offset, element->controlled_count, sizeof(int32_t),
                                            tape_bytes))) {
            return sim_fail(error, error_capacity, "scenario %d (%s): traffic control %u's states or lanes lie "
                                                   "outside the tape",
                            scenario_idx, id, k);
        }
        const int32_t *lanes = (const int32_t *) (base + element->controlled_offset);
        for (uint32_t i = 0; i < element->controlled_count; i++) {
            if (lanes[i] < 0 || (uint32_t) lanes[i] >= road_count) {
                return sim_fail(error, error_capacity, "scenario %d (%s): traffic control %u controls %d, no road",
                                scenario_idx, id, k, lanes[i]);
            }
        }
    }
    const unsigned char *types = base + tape->track_types_offset;
    const SimReplayTapeFrame *frame_table = (const SimReplayTapeFrame *) (base + tape->frames_offset);
    uint32_t reset_draws = 0;
    for (uint32_t t = 0; t < frames; t++) {
        const uint32_t count = frame_table[t].count;
        if (count == 0) {
            continue;
        }
        const uint32_t block_offset = frame_table[t].block_offset;
        if (count >= tracks || block_offset % SIM_REPLAY_ALIGN != 0 || block_offset < sizeof(SimReplayTapeHeader)
            || block_offset > tape_bytes || sim_replay_block_bytes(count) > tape_bytes - block_offset) {
            return sim_fail(error, error_capacity, "scenario %d (%s): frame %u's block of %u partners lies outside "
                                                   "the tape",
                            scenario_idx, id, t, count);
        }
        const void *block = base + block_offset;
        const uint16_t *track = sim_replay_block_indices(block, count, SIM_REPLAY_TRACK);
        const uint16_t *previous = sim_replay_block_indices(block, count, SIM_REPLAY_PREVIOUS);
        const uint16_t *stopped = sim_replay_block_indices(block, count, SIM_REPLAY_STOPPED_STEPS);
        const uint32_t previous_count = t == 0 ? 0 : frame_table[t - 1].count;
        const void *previous_block = previous_count == 0 ? NULL : base + frame_table[t - 1].block_offset;
        const uint16_t *previous_track
            = previous_count == 0 ? NULL
                                  : sim_replay_block_indices(previous_block, previous_count, SIM_REPLAY_TRACK);
        const float *x = sim_replay_block_floats(block, count, SIM_REPLAY_X);
        const float *y = sim_replay_block_floats(block, count, SIM_REPLAY_Y);
        const float *disp = sim_replay_block_floats(block, count, SIM_REPLAY_DISP);
        for (uint32_t i = 0; i < count; i++) {
            if (track[i] < 1 || track[i] >= tracks || (i > 0 && track[i] <= track[i - 1])) {
                return sim_fail(error, error_capacity, "scenario %d (%s): frame %u's tracks are not ascending "
                                                       "partners",
                                scenario_idx, id, t);
            }
            if (previous[i] != SIM_REPLAY_NO_SLOT
                && (previous[i] >= previous_count || previous_track[previous[i]] != track[i])) {
                return sim_fail(error, error_capacity, "scenario %d (%s): frame %u entry %u names a previous entry "
                                                       "that is not its track",
                                scenario_idx, id, t, i);
            }
            if (stopped[i] > t) {
                return sim_fail(error, error_capacity, "scenario %d (%s): frame %u entry %u stood for %u steps",
                                scenario_idx, id, t, i, stopped[i]);
            }
            for (int array = 0; array < SIM_REPLAY_FLOAT_ARRAYS; array++) {
                if (!isfinite(sim_replay_block_floats(block, count, (SimReplayFloatArray) array)[i])) {
                    return sim_fail(error, error_capacity, "scenario %d (%s): frame %u entry %u holds a number that "
                                                           "is not finite",
                                    scenario_idx, id, t, i);
                }
            }
            /* disp is collision_check's distance between the entry's pose and its previous one, the poses a tape
             * environment makes the entry an Agent with: a lean step tests collisions with the array itself
             * (sim/fast_step.h collision_check_tape_avx512) */
            float previous_x = x[i];
            float previous_y = y[i];
            if (previous[i] != SIM_REPLAY_NO_SLOT) {
                previous_x = sim_replay_block_floats(previous_block, previous_count, SIM_REPLAY_X)[previous[i]];
                previous_y = sim_replay_block_floats(previous_block, previous_count, SIM_REPLAY_Y)[previous[i]];
            }
            if (disp[i] != compute_euclidean_distance(x[i], y[i], previous_x, previous_y)) {
                return sim_fail(error, error_capacity, "scenario %d (%s): frame %u entry %u's displacement is not the "
                                                       "distance to its previous pose",
                                scenario_idx, id, t, i);
            }
            if (t == 0 && types[track[i]] != UNKNOWN) {
                reset_draws++;
            }
        }
    }
    if (reset_draws != tape->reset_draw_count) {
        return sim_fail(error, error_capacity, "scenario %d (%s): %u typed partners in frame 0, the header says %u",
                        scenario_idx, id, reset_draws, tape->reset_draw_count);
    }
    return 0;
}
