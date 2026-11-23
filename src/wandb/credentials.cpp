// API key lookup for the wandb uploader; the rules are documented in credentials.hpp.
#include "wandb/credentials.hpp"

#include "io/file_util.hpp"

#include <cerrno>
#include <cstdlib>
#include <format>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace spc {

namespace {

constexpr size_t max_secret_file_bytes = 64 * 1024;

std::optional<std::string> environment_value(const char *name) {
    const char *value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return std::nullopt;
    return std::string(value);
}

bool is_blank(char character) {
    return character == ' ' || character == '\t' || character == '\n' || character == '\r';
}

std::string_view trim_blanks(std::string_view text) {
    while (!text.empty() && is_blank(text.front())) text.remove_prefix(1);
    while (!text.empty() && is_blank(text.back())) text.remove_suffix(1);
    return text;
}

struct PrivateFile {
    bool exists = false;
    std::string content;
};

// The whole content of a file that holds a secret. `what` names the file's role in error texts. A file that does
// not exist is not an error here (exists = false): the callers word that case themselves.
std::expected<PrivateFile, std::string> read_private_file(const std::string &path, std::string_view what) {
    int file_descriptor = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file_descriptor < 0) {
        if (errno == ENOENT) return PrivateFile{};
        return std::unexpected(std::format("{} {} cannot be opened: {}", what, path, errno_message(errno)));
    }
    auto fail = [&](std::string message) {
        ::close(file_descriptor);
        return std::unexpected(std::move(message));
    };
    struct stat status {};
    if (::fstat(file_descriptor, &status) != 0) {
        return fail(std::format("{} {}: fstat failed: {}", what, path, errno_message(errno)));
    }
    if (!S_ISREG(status.st_mode)) return fail(std::format("{} {} is not a regular file", what, path));
    if (status.st_uid != ::geteuid()) {
        return fail(std::format("{} {} does not belong to the user this program runs as", what, path));
    }
    if ((status.st_mode & 077) != 0) {
        return fail(std::format("{} {} can be read by other users (mode {:o}); run: chmod 600 {}", what, path,
                                (unsigned) (status.st_mode & 0777), path));
    }
    if ((size_t) status.st_size > max_secret_file_bytes) {
        return fail(std::format("{} {} is larger than {} bytes", what, path, max_secret_file_bytes));
    }
    PrivateFile file;
    file.exists = true;
    char buffer[4096];
    for (;;) {
        ssize_t count = ::read(file_descriptor, buffer, sizeof buffer);
        if (count < 0 && errno == EINTR) continue;
        if (count < 0) return fail(std::format("reading {} {} failed: {}", what, path, errno_message(errno)));
        if (count == 0) break;
        file.content.append(buffer, (size_t) count);
        if (file.content.size() > max_secret_file_bytes) {
            return fail(std::format("{} {} is larger than {} bytes", what, path, max_secret_file_bytes));
        }
    }
    ::close(file_descriptor);
    return file;
}

// ---- netrc

struct NetrcCursor {
    std::string_view text;
    size_t position = 0;
};

void netrc_skip_blanks(NetrcCursor &cursor) {
    while (cursor.position < cursor.text.size() && is_blank(cursor.text[cursor.position])) ++cursor.position;
}

void netrc_skip_line(NetrcCursor &cursor) {
    while (cursor.position < cursor.text.size() && cursor.text[cursor.position] != '\n') ++cursor.position;
}

// The next word: a run of non-blank characters, or a double-quoted text. A backslash takes the character after it
// literally, inside and outside quotes (as Python's netrc module and curl read the file). std::nullopt at the end.
std::expected<std::optional<std::string>, std::string> netrc_next_word(NetrcCursor &cursor) {
    netrc_skip_blanks(cursor);
    std::string_view text = cursor.text;
    if (cursor.position >= text.size()) return std::optional<std::string>{};
    std::string word;
    if (text[cursor.position] == '"') {
        ++cursor.position;
        for (;;) {
            if (cursor.position >= text.size()) return std::unexpected("the netrc file has a quoted value that is not closed");
            char character = text[cursor.position++];
            if (character == '"') return std::optional<std::string>{std::move(word)};
            if (character == '\\') {
                if (cursor.position >= text.size()) {
                    return std::unexpected("the netrc file has a quoted value that is not closed");
                }
                character = text[cursor.position++];
            }
            word += character;
        }
    }
    while (cursor.position < text.size() && !is_blank(text[cursor.position])) {
        char character = text[cursor.position++];
        if (character == '\\' && cursor.position < text.size()) character = text[cursor.position++];
        word += character;
    }
    return std::optional<std::string>{std::move(word)};
}

// The next keyword. Where a keyword is expected, a word that starts with '#' begins a comment that runs to the
// end of its line; in a value position '#' is an ordinary character (a password may start with it).
std::expected<std::optional<std::string>, std::string> netrc_next_keyword(NetrcCursor &cursor) {
    for (;;) {
        netrc_skip_blanks(cursor);
        if (cursor.position < cursor.text.size() && cursor.text[cursor.position] == '#') {
            netrc_skip_line(cursor);
            continue;
        }
        return netrc_next_word(cursor);
    }
}

// Moves past a macro definition: everything up to the next line that is empty or holds only blanks.
void netrc_skip_macro(NetrcCursor &cursor) {
    netrc_skip_line(cursor);
    while (cursor.position < cursor.text.size()) {
        ++cursor.position;  // the '\n' that ended the previous line
        size_t line_begin = cursor.position;
        netrc_skip_line(cursor);
        if (trim_blanks(cursor.text.substr(line_begin, cursor.position - line_begin)).empty()) return;
    }
}

}  // namespace

WandbEnvironment wandb_environment_from_process() {
    WandbEnvironment environment;
    environment.api_key = environment_value("WANDB_API_KEY");
    environment.api_key_file = environment_value("WANDB_API_KEY_FILE");
    environment.netrc_file = environment_value("NETRC");
    environment.home = environment_value("HOME");
    environment.base_url = environment_value("WANDB_BASE_URL");
    environment.entity = environment_value("WANDB_ENTITY");
    environment.project = environment_value("WANDB_PROJECT");
    return environment;
}

bool wandb_is_plausible_api_key(std::string_view text) {
    if (text.empty() || text.size() > 512) return false;
    for (char character : text) {
        if (character < 0x21 || character > 0x7e) return false;
    }
    return true;
}

std::expected<std::optional<std::string>, std::string> netrc_find_password(std::string_view netrc_text,
                                                                           std::string_view host) {
    // The whole file is read before anything is returned: a file that is not well-formed (for example an unquoted
    // password with a blank in it) is an error, not a source of half a password.
    NetrcCursor cursor{netrc_text};
    std::optional<std::string> host_password;
    std::optional<std::string> default_password;
    bool in_entry = false;
    bool entry_is_for_host = false;
    bool entry_is_default = false;
    for (;;) {
        std::expected<std::optional<std::string>, std::string> keyword = netrc_next_keyword(cursor);
        if (!keyword) return std::unexpected(keyword.error());
        if (!keyword->has_value()) break;
        const std::string &name = **keyword;
        if (name == "default") {
            in_entry = true;
            entry_is_for_host = false;
            entry_is_default = true;
            continue;
        }
        if (name == "macdef") {
            std::expected<std::optional<std::string>, std::string> macro_name = netrc_next_word(cursor);
            if (!macro_name) return std::unexpected(macro_name.error());
            netrc_skip_macro(cursor);
            continue;
        }
        if (name != "machine" && name != "login" && name != "user" && name != "password" && name != "account") {
            // the word itself stays out of the message: it can be a piece of a password
            return std::unexpected(
                "the netrc file has a word where machine, default, login, password, account or macdef is expected");
        }
        std::expected<std::optional<std::string>, std::string> value = netrc_next_word(cursor);
        if (!value) return std::unexpected(value.error());
        if (!value->has_value()) return std::unexpected(std::format("the netrc file ends after '{}'", name));
        if (name == "machine") {
            in_entry = true;
            entry_is_for_host = **value == host;
            entry_is_default = false;
            continue;
        }
        if (!in_entry) return std::unexpected(std::format("the netrc file has '{}' before its first machine entry", name));
        if (name == "password") {
            if (entry_is_for_host && !host_password) host_password = std::move(**value);
            if (entry_is_default && !default_password) default_password = std::move(**value);
        }
    }
    return host_password ? host_password : default_password;
}

std::expected<std::string, std::string> wandb_host_of_url(std::string_view base_url) {
    std::string_view rest;
    if (base_url.starts_with("https://")) {
        rest = base_url.substr(8);
    } else if (base_url.starts_with("http://")) {
        rest = base_url.substr(7);
    } else {
        return std::unexpected("the server address must start with https:// or http://");
    }
    std::string_view authority = rest.substr(0, rest.find_first_of("/?#"));
    // not echoed: a URL of this form carries a password
    if (authority.find('@') != std::string_view::npos) {
        return std::unexpected("the server address must not carry a user name or password");
    }
    std::string_view host = authority;
    if (host.starts_with('[')) {
        size_t close = host.find(']');
        if (close == std::string_view::npos) return std::unexpected(std::format("'{}' has no host name", base_url));
        host = host.substr(1, close - 1);
    } else if (size_t colon = host.rfind(':'); colon != std::string_view::npos) {
        host = host.substr(0, colon);
    }
    if (host.empty()) return std::unexpected(std::format("'{}' has no host name", base_url));
    return std::string(host);
}

std::expected<WandbApiKey, std::string> wandb_find_api_key(const WandbEnvironment &environment, std::string_view host) {
    const char *key_rule = "an API key is 1 to 512 printable characters without blanks";
    if (environment.api_key) {
        if (!wandb_is_plausible_api_key(*environment.api_key)) {
            return std::unexpected(std::format("WANDB_API_KEY does not hold an API key ({})", key_rule));
        }
        return WandbApiKey{*environment.api_key, "WANDB_API_KEY"};
    }
    if (environment.api_key_file) {
        const std::string &path = *environment.api_key_file;
        std::expected<PrivateFile, std::string> file = read_private_file(path, "the key file");
        if (!file) return std::unexpected(file.error());
        if (!file->exists) return std::unexpected(std::format("the key file {} (WANDB_API_KEY_FILE) does not exist", path));
        std::string_view key = trim_blanks(file->content);
        if (!wandb_is_plausible_api_key(key)) {
            return std::unexpected(std::format("the key file {} does not hold an API key on a single line ({})", path, key_rule));
        }
        return WandbApiKey{std::string(key), std::format("the file {}", path)};
    }
    std::string netrc_path;
    if (environment.netrc_file) {
        netrc_path = *environment.netrc_file;
    } else if (environment.home) {
        netrc_path = *environment.home + "/.netrc";
    } else {
        return std::unexpected(std::format(
            "no API key for {}: WANDB_API_KEY and WANDB_API_KEY_FILE are not set, and neither NETRC nor HOME names a netrc file",
            host));
    }
    std::expected<PrivateFile, std::string> file = read_private_file(netrc_path, "the netrc file");
    if (!file) return std::unexpected(file.error());
    if (!file->exists) {
        return std::unexpected(std::format(
            "no API key for {}: WANDB_API_KEY and WANDB_API_KEY_FILE are not set, and the netrc file {} does not exist",
            host, netrc_path));
    }
    std::expected<std::optional<std::string>, std::string> password = netrc_find_password(file->content, host);
    if (!password) return std::unexpected(std::format("{} ({})", password.error(), netrc_path));
    if (!password->has_value()) {
        return std::unexpected(std::format(
            "no API key for {}: WANDB_API_KEY and WANDB_API_KEY_FILE are not set, and the netrc file {} has no entry for that host",
            host, netrc_path));
    }
    if (!wandb_is_plausible_api_key(**password)) {
        return std::unexpected(std::format("the netrc file {} holds no API key in its entry for {} ({})", netrc_path, host, key_rule));
    }
    return WandbApiKey{std::move(**password), std::format("the netrc file {}", netrc_path)};
}

}  // namespace spc
