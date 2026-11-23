// HTTP POST through the curl program; the interface and the reasons are in http.hpp.
#include "wandb/http.hpp"

#include "io/file_util.hpp"
#include "wandb/sigpipe.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstring>
#include <format>

#include <fcntl.h>
#include <poll.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

namespace spc {

namespace {

constexpr size_t max_response_bytes = size_t{16} << 20;
constexpr size_t max_error_text_bytes = size_t{16} << 10;
constexpr int connect_timeout_seconds = 20;
// curl ends itself after HttpRequest::timeout_seconds; this much later it is killed
constexpr int kill_margin_seconds = 10;

// curl exit codes that mean "the network or the server did not cooperate this time" (curl's EXIT CODES list):
// 5 proxy not resolved, 6 host not resolved, 7 connection failed, 16 HTTP/2 framing, 18 partial transfer,
// 28 timeout, 35 TLS handshake, 52 empty reply, 55 send failed, 56 receive failed, 92 HTTP/2 stream error.
constexpr int transient_curl_exit_codes[] = {5, 6, 7, 16, 18, 28, 35, 52, 55, 56, 92};

struct Pipe {
    int read_end = -1;
    int write_end = -1;
};

void close_if_open(int &file_descriptor) {
    if (file_descriptor >= 0) ::close(file_descriptor);
    file_descriptor = -1;
}

// The four pipes between this process and curl. Every end that is still open is closed when this goes away.
struct CurlPipes {
    Pipe config;  // we write curl's options, curl reads them as its standard input
    Pipe body;    // we write the request body, curl reads it from descriptor 3
    Pipe output;  // curl's standard output: the response body and the status line
    Pipe error;   // curl's standard error

    CurlPipes() = default;
    CurlPipes(const CurlPipes &) = delete;
    CurlPipes &operator=(const CurlPipes &) = delete;
    ~CurlPipes() {
        for (Pipe *pipe : {&config, &body, &output, &error}) {
            close_if_open(pipe->read_end);
            close_if_open(pipe->write_end);
        }
    }
};

bool open_pipe(Pipe &pipe) {
    int ends[2];
    if (::pipe2(ends, O_CLOEXEC) != 0) return false;
    pipe.read_end = ends[0];
    pipe.write_end = ends[1];
    return true;
}

void set_non_blocking(int file_descriptor) {
    int flags = ::fcntl(file_descriptor, F_GETFL);
    if (flags >= 0) ::fcntl(file_descriptor, F_SETFL, flags | O_NONBLOCK);
}

// curl's options for one request, in the syntax of a curl config file. Holds the login when one is given.
std::string curl_config_text(const HttpRequest &request) {
    std::string config = std::format("url = \"{}\"\n", request.url);
    config += "header = \"Content-Type: application/json\"\n";
    config += "header = \"Accept: application/json\"\n";
    config += "header = \"User-Agent: spc-wandb/1\"\n";
    // without this curl waits up to a second for "100 Continue" before it sends a body of more than 1 MiB
    config += "header = \"Expect:\"\n";
    if (!request.basic_login.empty()) {
        config += std::format("header = \"Authorization: Basic {}\"\n", base64_encode(request.basic_login));
    }
    config += "data-binary = \"@/dev/fd/3\"\n";
    config += std::format("max-time = {}\n", request.timeout_seconds);
    config += std::format("connect-timeout = {}\n", std::min(connect_timeout_seconds, request.timeout_seconds));
    config += "proto = \"=http,https\"\n";
    config += "silent\n";
    config += "show-error\n";
    config += "write-out = \"\\n%{http_code}\"\n";
    return config;
}

// Writes what the pipe takes now. Closes the write end when everything is written or the reader is gone.
void write_some(int &file_descriptor, std::string_view data, size_t &written) {
    if (written < data.size()) {
        ssize_t count = ::write(file_descriptor, data.data() + written, data.size() - written);
        if (count > 0) {
            written += (size_t) count;
        } else if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            return;
        } else {
            close_if_open(file_descriptor);  // EPIPE: curl ended or closed its end before reading everything
            return;
        }
    }
    if (written == data.size()) close_if_open(file_descriptor);
}

// Reads what the pipe holds now and appends it to `text`, which keeps at most `limit` bytes: what arrives beyond
// that is dropped and reported through `over_limit`. Returns false at the end of the stream.
bool read_some(int file_descriptor, std::string &text, size_t limit, bool &over_limit) {
    char buffer[65536];
    ssize_t count = ::read(file_descriptor, buffer, sizeof buffer);
    if (count < 0) return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
    if (count == 0) return false;
    size_t room = limit - text.size();
    if ((size_t) count > room) over_limit = true;
    text.append(buffer, std::min((size_t) count, room));
    return true;
}

std::string_view first_line(std::string_view text) {
    while (!text.empty() && (text.front() == '\n' || text.front() == '\r')) text.remove_prefix(1);
    return text.substr(0, text.find_first_of("\r\n"));
}

bool url_is_safe_for_curl_config(std::string_view url) {
    if (!url.starts_with("http://") && !url.starts_with("https://")) return false;
    for (char character : url) {
        if (character <= 0x20 || character > 0x7e || character == '"' || character == '\\') return false;
    }
    return true;
}

}  // namespace

std::string base64_encode(std::string_view bytes) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string encoded;
    encoded.reserve((bytes.size() + 2) / 3 * 4);
    size_t index = 0;
    for (; index + 3 <= bytes.size(); index += 3) {
        uint32_t group = (uint32_t) (unsigned char) bytes[index] << 16 | (uint32_t) (unsigned char) bytes[index + 1] << 8 |
                         (uint32_t) (unsigned char) bytes[index + 2];
        encoded += alphabet[group >> 18 & 63];
        encoded += alphabet[group >> 12 & 63];
        encoded += alphabet[group >> 6 & 63];
        encoded += alphabet[group & 63];
    }
    size_t rest = bytes.size() - index;
    if (rest == 1) {
        uint32_t group = (uint32_t) (unsigned char) bytes[index] << 16;
        encoded += alphabet[group >> 18 & 63];
        encoded += alphabet[group >> 12 & 63];
        encoded += "==";
    } else if (rest == 2) {
        uint32_t group = (uint32_t) (unsigned char) bytes[index] << 16 | (uint32_t) (unsigned char) bytes[index + 1] << 8;
        encoded += alphabet[group >> 18 & 63];
        encoded += alphabet[group >> 12 & 63];
        encoded += alphabet[group >> 6 & 63];
        encoded += '=';
    }
    return encoded;
}

std::expected<HttpResponse, HttpFailure> http_post_json(const HttpClient &client, const HttpRequest &request) {
    if (!url_is_safe_for_curl_config(request.url)) {
        return std::unexpected(HttpFailure{
            false, "the address is not an http or https URL of printable characters without quotes, blanks or backslashes"});
    }
    if (request.timeout_seconds < 1) return std::unexpected(HttpFailure{false, "the timeout must be at least one second"});

    SigpipeBlocked sigpipe_blocked;  // a curl that ends early must not end the caller
    CurlPipes pipes;
    if (!open_pipe(pipes.config) || !open_pipe(pipes.body) || !open_pipe(pipes.output) || !open_pipe(pipes.error)) {
        return std::unexpected(HttpFailure{true, std::format("creating pipes for curl failed: {}", errno_message(errno))});
    }

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, pipes.config.read_end, 0);
    posix_spawn_file_actions_adddup2(&actions, pipes.output.write_end, 1);
    posix_spawn_file_actions_adddup2(&actions, pipes.error.write_end, 2);
    posix_spawn_file_actions_adddup2(&actions, pipes.body.read_end, 3);
    // nothing else of this process is curl's business
    posix_spawn_file_actions_addclosefrom_np(&actions, 4);
    std::string program = client.curl_program;
    char option_no_curlrc[] = "-q";
    char option_config[] = "--config";
    char option_standard_input[] = "-";
    char *arguments[] = {program.data(), option_no_curlrc, option_config, option_standard_input, nullptr};
    pid_t child = -1;
    int spawn_error = ::posix_spawnp(&child, program.c_str(), &actions, nullptr, arguments, environ);
    posix_spawn_file_actions_destroy(&actions);
    if (spawn_error != 0) {
        return std::unexpected(HttpFailure{
            false, std::format("the program '{}' cannot be started: {}", client.curl_program, errno_message(spawn_error))});
    }
    close_if_open(pipes.config.read_end);
    close_if_open(pipes.body.read_end);
    close_if_open(pipes.output.write_end);
    close_if_open(pipes.error.write_end);
    for (int file_descriptor : {pipes.config.write_end, pipes.body.write_end, pipes.output.read_end, pipes.error.read_end}) {
        set_non_blocking(file_descriptor);
    }

    std::string config = curl_config_text(request);
    size_t config_written = 0;
    size_t body_written = 0;
    std::string output;
    std::string error_text;
    bool output_open = true;
    bool error_open = true;
    bool response_too_large = false;
    bool error_text_cut = false;  // only the start of a long error text is kept; nothing depends on the rest
    bool timed_out = false;
    bool poll_failed = false;
    bool killed = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(request.timeout_seconds + kill_margin_seconds);
    // Until curl has closed both of its output streams (it has ended, or was killed below): feed it the options
    // and the body as fast as it takes them, and collect what it prints.
    while (output_open || error_open) {
        pollfd descriptors[4];
        int count = 0;
        int config_slot = -1, body_slot = -1, output_slot = -1, error_slot = -1;
        if (pipes.config.write_end >= 0) descriptors[config_slot = count++] = {pipes.config.write_end, POLLOUT, 0};
        if (pipes.body.write_end >= 0) descriptors[body_slot = count++] = {pipes.body.write_end, POLLOUT, 0};
        if (output_open) descriptors[output_slot = count++] = {pipes.output.read_end, POLLIN, 0};
        if (error_open) descriptors[error_slot = count++] = {pipes.error.read_end, POLLIN, 0};

        int64_t remaining_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
        if (!killed && (remaining_ms <= 0 || response_too_large || poll_failed)) {
            timed_out = remaining_ms <= 0 && !response_too_large && !poll_failed;
            ::kill(child, SIGKILL);  // its pipes close when it dies, which ends this loop
            killed = true;
        }
        int ready = ::poll(descriptors, (nfds_t) count, killed ? 1000 : (int) std::clamp<int64_t>(remaining_ms, 1, 1000));
        if (ready < 0) {
            if (errno != EINTR) poll_failed = true;
            continue;
        }
        if (config_slot >= 0 && descriptors[config_slot].revents != 0) write_some(pipes.config.write_end, config, config_written);
        if (body_slot >= 0 && descriptors[body_slot].revents != 0) write_some(pipes.body.write_end, request.body, body_written);
        if (output_slot >= 0 && descriptors[output_slot].revents != 0) {
            output_open = read_some(pipes.output.read_end, output, max_response_bytes, response_too_large);
        }
        if (error_slot >= 0 && descriptors[error_slot].revents != 0) {
            error_open = read_some(pipes.error.read_end, error_text, max_error_text_bytes, error_text_cut);
        }
    }
    explicit_bzero(config.data(), config.size());  // it held the login

    int wait_status = 0;
    while (::waitpid(child, &wait_status, 0) < 0 && errno == EINTR) {
    }
    if (response_too_large) {
        return std::unexpected(HttpFailure{false, std::format("the response is larger than {} bytes", max_response_bytes)});
    }
    if (timed_out) {
        return std::unexpected(HttpFailure{
            true, std::format("no response within {} seconds", request.timeout_seconds + kill_margin_seconds)});
    }
    if (poll_failed) return std::unexpected(HttpFailure{true, "waiting for curl failed"});
    if (WIFSIGNALED(wait_status)) {
        return std::unexpected(HttpFailure{true, std::format("curl was ended by signal {}", WTERMSIG(wait_status))});
    }
    int exit_code = WIFEXITED(wait_status) ? WEXITSTATUS(wait_status) : -1;
    if (exit_code != 0) {
        bool transient = std::find(std::begin(transient_curl_exit_codes), std::end(transient_curl_exit_codes), exit_code) !=
                         std::end(transient_curl_exit_codes);
        std::string_view reason = first_line(error_text);
        return std::unexpected(HttpFailure{
            transient, std::format("curl exit code {}{}{}", exit_code, reason.empty() ? "" : ": ", reason)});
    }

    // the response body, then the line --write-out added: "\n<status>"
    size_t status_line = output.rfind('\n');
    int status = 0;
    if (status_line != std::string::npos) {
        std::string_view status_text = std::string_view(output).substr(status_line + 1);
        auto [end, error] = std::from_chars(status_text.data(), status_text.data() + status_text.size(), status);
        if (error != std::errc{} || end != status_text.data() + status_text.size()) status = 0;
    }
    if (status < 100 || status > 599) {
        return std::unexpected(HttpFailure{true, "curl reported no HTTP status for the exchange"});
    }
    HttpResponse response;
    response.status = status;
    response.body = output.substr(0, status_line);
    return response;
}

}  // namespace spc
