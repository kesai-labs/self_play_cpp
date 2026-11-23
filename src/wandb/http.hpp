// One HTTP POST of a JSON body, done by the system's curl program.
//
// Why a program and not a library: the nodes this trainer runs on have curl but not the libcurl headers, and a
// separate short-lived process keeps TLS, DNS and proxy handling out of this code. An upload makes about four
// requests a minute, so the cost of starting a process does not matter.
//
// How a request reaches curl (nothing secret ever appears on a command line or in a file):
//   standard input   curl's options, one per line (`--config -`): the URL, the headers and, when a login is given,
//                    the "Authorization: Basic ..." header
//   descriptor 3     the request body (`--data-binary @/dev/fd/3`)
//   standard output  the response body, followed by a line with the HTTP status (`--write-out`)
//   standard error   curl's own error text (`--silent --show-error`)
// curl is started with `-q`, so no curlrc file changes what a request does.
#pragma once

#include <expected>
#include <string>
#include <string_view>

namespace spc {

struct HttpClient {
    std::string curl_program = "curl";  // looked up in PATH unless it contains a slash
};

struct HttpRequest {
    std::string url;          // http:// or https://
    std::string body;         // sent as it is, with Content-Type: application/json
    std::string basic_login;  // "user:password" for HTTP Basic authentication, or empty. SECRET: never log it.
    int timeout_seconds = 60; // for the whole exchange; curl is killed a few seconds after it
};

struct HttpResponse {
    int status = 0;    // the HTTP status code, for example 200 or 403
    std::string body;  // the response body, complete
};

// A request that got no HTTP response at all.
struct HttpFailure {
    bool worth_retrying = false;  // true for network trouble (no route, DNS, TLS, timeout, connection lost); false
                                  // when curl cannot be started or rejects the request itself
    std::string message;          // never contains the login
};

// Sends the request and returns the server's response, whatever its status. The calling thread's SIGPIPE is
// blocked for the duration of the call, so a curl that dies early cannot kill the caller.
[[nodiscard]] std::expected<HttpResponse, HttpFailure> http_post_json(const HttpClient &client, const HttpRequest &request);

// RFC 4648 base64 with padding.
std::string base64_encode(std::string_view bytes);

}  // namespace spc
