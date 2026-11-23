# io: file formats the trainer reads and writes (JSON, safetensors checkpoints, TensorBoard event files, JSONL).
# Host C++ only, no third-party dependencies. Module documentation: README.md in this directory.
spc_add_library(spc_io
    SOURCES
        crc32c.cpp
        file_util.cpp
        json.cpp
        python_text.cpp
        jsonl_writer.cpp
        safetensors.cpp
        tensorboard_writer.cpp
    LIBS spc_base)
