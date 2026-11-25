# src/io: file formats

Host C++ (GCC 16, C++26), library target `spc_io`, no third-party dependencies. Tests are in `tests/io/`; golden files are in `tests/golden/io/`.
Error handling follows the repo rule: problems with external files come back as `std::expected<..., std::string>` (JSON parse errors as `JsonParseError{byte_offset, message}`). Programming errors (bad arguments from our own code) fail an `SPC_CHECK` and abort.

## Files

| File | What it does |
|---|---|
| `json.{hpp,cpp}` | `JsonValue` (plain tagged struct), a strict RFC 8259 parser, a compact writer, and token writers (`json_write_string_to`, `json_write_double_to`, ...) for streaming output. |
| `crc32c.{hpp,cpp}` | Table-driven CRC-32C, plus TFRecord's masked form (`crc32c_mask`). |
| `file_util.{hpp,cpp}` | `write_all` (handles partial writes and EINTR), `create_directories`, and `AtomicFileWriter` (temporary file in the same directory, fsync, rename, directory fsync). |
| `safetensors.{hpp,cpp}` | Checkpoint container: `safetensors_write` (atomic) and `safetensors_read` (mmap + full validation), `safetensors_parse` (in-memory, owns its bytes), `tensor_entry_as_span<T>`. |
| `tensorboard_writer.{hpp,cpp}` | Scalar event files for TensorBoard: TFRecord framing with hand-encoded `Event` and `Summary` protobufs. |
| `jsonl_writer.{hpp,cpp}` | Appends one JSON object per log step to a `.jsonl` file and resumes by appending. The wandb uploader (`src/wandb/`) reads this file: one line becomes one history line of the run. |
| `python_text.{hpp,cpp}` | Python's readings of text for files the reference's scripts write: `python_csv_rows` (csv.reader), `python_float` / `python_float_of` (float()), `python_json_parse` (json.loads, with NaN and Infinity). Used by `src/wandb/` (evaluation results) and `src/cosim/` (CARLA leaderboard records, telemetry). |

The Python tools that went with the module (`tools/convert_checkpoint.py`: `.pt` state_dict to safetensors and back; `tools/make_io_golden.py`; the manual cross-checks `tools/verify_checkpoint_roundtrip.sh` and `tools/check_io_with_python.py` with `spc_io_tool`) were removed with the reference tools on 2026-11-25 (git history). This trainer reads and writes only safetensors.

## Formats and the specs they follow

**JSON** follows RFC 8259, strictly:
- The parser rejects duplicate keys, invalid UTF-8, lone surrogates, leading zeros, NaN/Infinity, trailing garbage, nesting deeper than 256 levels, and numbers outside the double range. That includes nonzero decimals that round to zero.
- Integers without a fraction or exponent that fit in int64 become `JsonKind::integer` and stay exact. All other numbers become `JsonKind::number`.
- Objects keep insertion order.
- The writer uses `std::to_chars` shortest round-trip doubles, with `.0` appended when the text would look like an integer. It writes NaN and infinity as `null`.
- Invariant (tested): `json_parse(json_write(v))` equals `v` for every value that holds no NaN or infinity.

**safetensors** follows the "Format" section of https://github.com/huggingface/safetensors (README), plus the checks the reference Rust loader does:
- File layout: an 8-byte little-endian header length N, then N bytes of UTF-8 JSON that starts with `{` and may be padded with spaces, then the data section.
- Each tensor's header entry has exactly `dtype`, `shape` and `data_offsets`. `__metadata__` is an optional map of strings to strings.
- Sorted by offset, the tensors tile the data section exactly: no holes, no overlap, no trailing bytes.
- `end - begin` equals the element count times the dtype size, and the element count is checked for overflow.
- The header is at most 100,000,000 bytes, and duplicate keys are rejected.
- Supported dtypes: `F64 F32 F16 BF16 F8_E4M3 F8_E5M2 I64 I32 I16 I8 U64 U32 U16 U8 BOOL`. Sub-byte and complex dtypes are rejected.
- Writer invariant: the header is compact JSON with `__metadata__` first, then each tensor's fields in the order `dtype, shape, data_offsets`. It is space-padded to a multiple of 8, so the data section starts 8-byte aligned.
- Tensors keep the caller's order. The Rust writer sorts them by alignment instead.
- For a given tensor order, `safetensors_write` and Python's converter produced byte-identical files (`test_safetensors_golden`).
- Reader invariant: every `TensorEntry::data` is aligned to its element size. A tensor whose offset in the file is misaligned is copied into an aligned buffer owned by `SafetensorsFile::storage`. Empty tensors point at a static aligned placeholder, never at null.
- Entries stay valid while any copy of the `SafetensorsFile` exists. The mmap survives an unlink, or an atomic replacement of the file through rename. Truncating the file in place while it is mapped would raise SIGBUS. Our writers never do that.
- Checkpoints keep the PyTorch state_dict key names, as described in PLAN.md section 7.

Python loads a checkpoint with the `safetensors` package (`safetensors.torch.load_file`; not tested here).

**TensorBoard event files**:
- Records use TFRecord framing (`tensorflow/core/lib/io/record_writer.cc`): `u64 length | u32 masked crc32c(length bytes) | payload | u32 masked crc32c(payload)`.
- The masking follows `tensorflow/core/lib/hash/crc32c.h`. CRC-32C follows RFC 3720 appendix B.4.
- Payloads follow `tensorboard/compat/proto/event.proto` and `summary.proto`, encoded per https://protobuf.dev/programming-guides/encoding/.
- Encoding matches proto3: fields go in field-number order, and `wall_time == +0.0` and `step == 0` are omitted. `simple_value` is always written, because it is a oneof member.
- The file name is the one tensorboard's `EventFileWriter` uses: `events.out.tfevents.<%010d seconds>.<hostname>.<pid>.<per-process counter>`.
- The first record is `file_version = "brain.Event:2"`. tensorboard also writes `source_metadata.writer` there; we do not, because the field is optional.
- `tensorboard_add_scalar` only queues records. `tensorboard_flush` writes them, without fsync. Call it once per log step.

**JSONL** (https://jsonlines.org):
- Each line is `{"step":<int64>,"wall_time":<double>,"<tag>":<double>,...}\n`, written with a single `write()` on an `O_APPEND` descriptor.
- On reopen, a partial last line left by a crash is terminated with `\n` first. Existing lines are never changed.

## Tests (`tests/io/`, CTest)

| Test | Labels | Covers |
|---|---|---|
| `test_json` | cpu | parsing, writing, 200k random-double round trips, error offsets, duplicate keys, depth limit, UTF-8 |
| `test_crc32c` | cpu | RFC 3720 and catalogue vectors, tensorboard masked values, `crc32c_extend` |
| `test_file_util` | cpu | atomic replace, abort and cleanup, error reporting |
| `test_safetensors` | cpu | exact header bytes, every dtype, empty and 0-d tensors, metadata, realignment, about 40 malformed files, every truncation, a byte-corruption sweep (run it under ASan) |
| `test_safetensors_golden` | cpu, parity | reads the converter's golden file with exact values; the C++ writer reproduces it byte for byte |
| `test_tensorboard_writer` | cpu | protobuf bytes, framing, files read back by the independent CRC-checking decoder in `io_test_util.hpp` |
| `test_tensorboard_golden` | cpu, parity | our bytes equal the official tensorboard protobuf + RecordWriter output |
| `test_jsonl_writer` | cpu | exact line format, append on reopen, partial-line recovery, every line parsed back |
| `test_python_text` | cpu | csv.reader rows (quotes, line ends, empty lines), float() accepted and refused texts, json.loads with NaN and Infinity |

Every test executable writes only to its own `build/<preset>/tests/io/<test>_output/`.

Pitfall for agents: some editing tools decode JSON-style backslash-u escapes inside the text they write. In `test_json.cpp`, escape inputs are therefore built at run time with `unicode_escape("00e9")`. Keep it that way, and check that a test containing escapes still holds them after you edit it.

## The golden files

Fixed data, written once with Python's own code (the scripts went with the reference tools on 2026-11-25; git history):
- `tests/golden/io/converter_all_dtypes.safetensors`, through the `.pt` -> safetensors converter. Its tensor values are hard-coded again in `test_safetensors_golden.cpp`.
- `tests/golden/io/tensorboard_scalars.tfevents`, through tensorboard's protobuf classes and `RecordWriter`. Its scalar list is repeated in `test_tensorboard_golden.cpp`.
