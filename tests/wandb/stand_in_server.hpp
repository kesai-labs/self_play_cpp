// A tiny HTTP/1.1 server for tests: listens on 127.0.0.1, takes one request per connection, hands it to a handler
// function and sends the handler's reply. It stands in for the wandb server, so no test needs the network or a key.
//
//     wandb_test::StandInServer server([](const wandb_test::ReceivedRequest &request) {
//         return wandb_test::Reply{200, "{\"ok\":true}"};
//     });
//     ... send requests to server.base_url() ...
//     std::vector<wandb_test::ReceivedRequest> seen = server.received();
//
// The handler runs on the server's thread, one request at a time, so it may keep state without locking as long as
// the test reads that state only through received() or after the server object is gone.
#pragma once

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstring>
#include <format>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace wandb_test {

struct ReceivedRequest {
    std::string method;                                        // "POST"
    std::string path;                                          // as sent, for example "/graphql"
    std::vector<std::pair<std::string, std::string>> headers;  // names in lower case, values trimmed
    std::string body;
};

// The value of a header (name in lower case), or "" when the request has none.
inline std::string header_of(const ReceivedRequest &request, std::string_view name) {
    for (const auto &[header_name, value] : request.headers) {
        if (header_name == name) return value;
    }
    return {};
}

struct Reply {
    int status = 200;
    std::string body;
    int delay_milliseconds = 0;    // wait this long before answering
    bool drop_connection = false;  // close the connection without any answer
};

using Handler = std::function<Reply(const ReceivedRequest &)>;

struct StandInServer {
    int listen_socket = -1;
    int port = 0;
    Handler handler;
    std::atomic<bool> stopping{false};
    std::mutex requests_mutex;
    std::vector<ReceivedRequest> requests;  // guarded by requests_mutex
    std::thread thread;

    explicit StandInServer(Handler request_handler) : handler(std::move(request_handler)) {
        listen_socket = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = 0;  // the kernel picks a free port
        ::bind(listen_socket, (const sockaddr *) &address, sizeof address);
        ::listen(listen_socket, 64);
        socklen_t length = sizeof address;
        ::getsockname(listen_socket, (sockaddr *) &address, &length);
        port = ntohs(address.sin_port);
        thread = std::thread([this] { serve(); });
    }
    StandInServer(const StandInServer &) = delete;
    StandInServer &operator=(const StandInServer &) = delete;
    ~StandInServer() {
        stopping.store(true);
        thread.join();
        ::close(listen_socket);
    }

    std::string base_url() const { return std::format("http://127.0.0.1:{}", port); }

    std::vector<ReceivedRequest> received() {
        std::lock_guard<std::mutex> lock(requests_mutex);
        return requests;
    }

    void serve() {
        while (!stopping.load()) {
            pollfd waiting{listen_socket, POLLIN, 0};
            if (::poll(&waiting, 1, 20) <= 0) continue;
            int connection = ::accept4(listen_socket, nullptr, nullptr, SOCK_CLOEXEC);
            if (connection < 0) continue;
            timeval receive_timeout{5, 0};
            ::setsockopt(connection, SOL_SOCKET, SO_RCVTIMEO, &receive_timeout, sizeof receive_timeout);
            handle(connection);
            ::close(connection);
        }
    }

    void handle(int connection) {
        std::string data;
        size_t header_end = std::string::npos;
        char buffer[65536];
        while ((header_end = data.find("\r\n\r\n")) == std::string::npos) {
            ssize_t count = ::recv(connection, buffer, sizeof buffer, 0);
            if (count <= 0) return;
            data.append(buffer, (size_t) count);
        }
        ReceivedRequest request;
        std::string_view head = std::string_view(data).substr(0, header_end);
        std::string_view request_line = head.substr(0, head.find("\r\n"));
        size_t first_space = request_line.find(' ');
        size_t second_space = request_line.rfind(' ');
        if (first_space == std::string_view::npos || second_space <= first_space) return;
        request.method = std::string(request_line.substr(0, first_space));
        request.path = std::string(request_line.substr(first_space + 1, second_space - first_space - 1));
        std::string_view header_lines = head.size() > request_line.size() ? head.substr(request_line.size() + 2) : "";
        size_t content_length = 0;
        while (!header_lines.empty()) {
            size_t line_end = header_lines.find("\r\n");
            std::string_view line = header_lines.substr(0, line_end);
            header_lines = line_end == std::string_view::npos ? std::string_view{} : header_lines.substr(line_end + 2);
            size_t colon = line.find(':');
            if (colon == std::string_view::npos) continue;
            std::string name(line.substr(0, colon));
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            std::string_view value = line.substr(colon + 1);
            while (!value.empty() && value.front() == ' ') value.remove_prefix(1);
            while (!value.empty() && value.back() == ' ') value.remove_suffix(1);
            if (name == "content-length") std::from_chars(value.data(), value.data() + value.size(), content_length);
            request.headers.emplace_back(std::move(name), std::string(value));
        }
        request.body = data.substr(header_end + 4);
        while (request.body.size() < content_length) {
            ssize_t count = ::recv(connection, buffer, sizeof buffer, 0);
            if (count <= 0) return;
            request.body.append(buffer, (size_t) count);
        }
        {
            std::lock_guard<std::mutex> lock(requests_mutex);
            requests.push_back(request);
        }
        Reply reply = handler(request);
        // in slices, so that stopping the server does not have to wait out a long delay
        for (int waited = 0; waited < reply.delay_milliseconds && !stopping.load(); waited += 10) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (reply.drop_connection) return;
        std::string response = std::format(
            "HTTP/1.1 {} Reply\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            reply.status, reply.body.size());
        response += reply.body;
        size_t sent = 0;
        while (sent < response.size()) {
            ssize_t count = ::send(connection, response.data() + sent, response.size() - sent, MSG_NOSIGNAL);
            if (count <= 0) return;
            sent += (size_t) count;
        }
        ::shutdown(connection, SHUT_WR);
        // let the client read everything before the socket goes away
        while (::recv(connection, buffer, sizeof buffer, 0) > 0) {
        }
    }
};

// A port on 127.0.0.1 that nothing listens on (it was bound once and released).
inline int unused_port() {
    int probe = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ::bind(probe, (const sockaddr *) &address, sizeof address);
    socklen_t length = sizeof address;
    ::getsockname(probe, (sockaddr *) &address, &length);
    ::close(probe);
    return ntohs(address.sin_port);
}

}  // namespace wandb_test
