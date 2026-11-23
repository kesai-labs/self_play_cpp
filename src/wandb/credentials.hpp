// Where the wandb uploader takes its API key and its target from. Nothing in this file talks to the network.
//
// THE KEY IS A SECRET. No function here prints it or puts it into an error text, and callers must not either:
// log WandbApiKey::source, never WandbApiKey::secret. Error texts name files and settings only; they never quote
// the content of a key file or of a netrc file (a stray word in a netrc file can be part of a password).
//
// The key is looked for in this order, and the first place that is set decides (a place that is set but unusable
// is an error, not a reason to try the next one: the next one could hold a key for somebody else's team):
//   1. WANDB_API_KEY        the key itself
//   2. WANDB_API_KEY_FILE   a file with the key on its first and only line
//   3. the netrc file       NETRC, else $HOME/.netrc: the password of the entry for the server's host, else of
//                           the "default" entry. This is where `wandb login` stores it.
// Key files and netrc files must be regular files that belong to the calling user and that nobody else can read
// (mode 0600 or stricter).
#pragma once

#include <expected>
#include <optional>
#include <string>
#include <string_view>

namespace spc {

// The settings the wandb tools read from the process environment, gathered once so that everything below is a pure
// function of them (tests pass their own values). A variable that is unset or empty is std::nullopt.
struct WandbEnvironment {
    std::optional<std::string> api_key;       // WANDB_API_KEY
    std::optional<std::string> api_key_file;  // WANDB_API_KEY_FILE
    std::optional<std::string> netrc_file;    // NETRC
    std::optional<std::string> home;          // HOME
    std::optional<std::string> base_url;      // WANDB_BASE_URL, for example https://api.wandb.ai
    std::optional<std::string> entity;        // WANDB_ENTITY: the team or user the runs belong to
    std::optional<std::string> project;       // WANDB_PROJECT
};

WandbEnvironment wandb_environment_from_process();

struct WandbApiKey {
    std::string secret;  // never print
    std::string source;  // safe to print: "WANDB_API_KEY", "the file <path>", "the netrc file <path>"
};

// The key for the server with host name `host` (wandb_host_of_url), or why there is none.
[[nodiscard]] std::expected<WandbApiKey, std::string> wandb_find_api_key(const WandbEnvironment &environment,
                                                                         std::string_view host);

// "api.wandb.ai" for "https://api.wandb.ai/", "127.0.0.1" for "http://127.0.0.1:8080". Only http and https URLs
// without a user part are accepted.
[[nodiscard]] std::expected<std::string, std::string> wandb_host_of_url(std::string_view base_url);

// True for text that can be an API key: 1 to 512 printable ASCII characters, no blanks.
bool wandb_is_plausible_api_key(std::string_view text);

// The password a netrc file's text holds for `host`: the entry "machine <host>", else the "default" entry, else
// std::nullopt. Understands quoted values ("..." with backslash escapes), comments from '#' to the end of the
// line, and skips macro definitions (macdef up to the next empty line).
[[nodiscard]] std::expected<std::optional<std::string>, std::string> netrc_find_password(std::string_view netrc_text,
                                                                                         std::string_view host);

}  // namespace spc
