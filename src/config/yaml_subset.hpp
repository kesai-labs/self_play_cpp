// Reader for the small part of YAML that the reference trainer's config files use:
//
//     run_name: default_run        # top-level scalar
//     tag: null
//     train:                       # one level of sections
//       learning_rate: 0.0005
//       data_dir: "experiments"
//
// Supported: comments, blank lines, top-level scalars, one level of sections, plain / single-quoted / double-quoted
// scalars. Everything inside a section named in ignored_sections is skipped without being interpreted, however it
// is written (nested mappings, lists, flow style). Anything else (deeper nesting, lists, flow collections,
// multi-line scalars, tabs for indentation) is an error that names the line.
#pragma once

#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace spc::cfg {

struct YamlEntry {
    std::string path;        // "key" or "section.key"
    std::string value_text;  // as written, including quotes; empty for an empty value (YAML null)
    int line_number;         // 1-based, for error messages
};

// Returns the scalar entries in file order.
std::expected<std::vector<YamlEntry>, std::string> parse_yaml_subset(
    std::string_view text, std::span<const std::string_view> ignored_sections);

}  // namespace spc::cfg
