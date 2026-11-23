// Tests of src/wandb/http against the stand-in server: what reaches the server (method, headers, login, body),
// what comes back (status and body, large and empty ones), and how failures of the network or of curl are reported.
// These tests start the real curl program; the trainer's nodes have it, and the uploader cannot work without it.
#include "tests/harness/test_harness.hpp"
#include "tests/wandb/stand_in_server.hpp"
#include "wandb/http.hpp"

#include <chrono>
#include <expected>

#include <signal.h>

namespace {

bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

spc::HttpRequest request_to(const std::string &url, std::string body = "{}") {
    spc::HttpRequest request;
    request.url = url;
    request.body = std::move(body);
    request.basic_login = "api:s3cr3t-key";
    request.timeout_seconds = 20;
    return request;
}

// A body of `size` bytes in which every position is recognisable, so a lost or repeated piece shows.
std::string patterned_text(size_t size) {
    std::string text(size, ' ');
    for (size_t index = 0; index < size; ++index) text[index] = (char) ('a' + (index * 7 + index / 251) % 26);
    return text;
}

}  // namespace

TEST_CASE(base64_matches_rfc_4648) {
    CHECK_EQ(spc::base64_encode(""), "");
    CHECK_EQ(spc::base64_encode("f"), "Zg==");
    CHECK_EQ(spc::base64_encode("fo"), "Zm8=");
    CHECK_EQ(spc::base64_encode("foo"), "Zm9v");
    CHECK_EQ(spc::base64_encode("foob"), "Zm9vYg==");
    CHECK_EQ(spc::base64_encode("fooba"), "Zm9vYmE=");
    CHECK_EQ(spc::base64_encode("foobar"), "Zm9vYmFy");
    CHECK_EQ(spc::base64_encode(std::string_view("\xff\xfe\x00\x01", 4)), "//4AAQ==");
    CHECK_EQ(spc::base64_encode("api:key"), "YXBpOmtleQ==");
}

TEST_CASE(the_request_arrives_as_it_was_given) {
    wandb_test::StandInServer server([](const wandb_test::ReceivedRequest &) {
        return wandb_test::Reply{200, "{\"data\":{\"ok\":true}}"};
    });
    std::string body = "{\"query\":\"query Q { a }\",\"text\":\"line one\\nline two \\u00e4 \xc3\xa4\"}";
    std::expected<spc::HttpResponse, spc::HttpFailure> response =
        spc::http_post_json({}, request_to(server.base_url() + "/graphql?x=1", body));
    if (!response) test::note(response.error().message);
    REQUIRE(response.has_value());
    CHECK_EQ(response->status, 200);
    CHECK_EQ(response->body, "{\"data\":{\"ok\":true}}");

    std::vector<wandb_test::ReceivedRequest> seen = server.received();
    REQUIRE(seen.size() == 1u);
    CHECK_EQ(seen[0].method, "POST");
    CHECK_EQ(seen[0].path, "/graphql?x=1");
    CHECK_EQ(seen[0].body, body);
    CHECK_EQ(wandb_test::header_of(seen[0], "content-type"), "application/json");
    CHECK_EQ(wandb_test::header_of(seen[0], "accept"), "application/json");
    CHECK_EQ(wandb_test::header_of(seen[0], "user-agent"), "spc-wandb/1");
    CHECK_EQ(wandb_test::header_of(seen[0], "authorization"), "Basic " + spc::base64_encode("api:s3cr3t-key"));
    CHECK_EQ(wandb_test::header_of(seen[0], "expect"), "");
}

TEST_CASE(without_a_login_no_authorization_is_sent) {
    wandb_test::StandInServer server([](const wandb_test::ReceivedRequest &) { return wandb_test::Reply{200, "{}"}; });
    spc::HttpRequest request = request_to(server.base_url() + "/open");
    request.basic_login.clear();
    REQUIRE(spc::http_post_json({}, request).has_value());
    std::vector<wandb_test::ReceivedRequest> seen = server.received();
    REQUIRE(seen.size() == 1u);
    CHECK_EQ(wandb_test::header_of(seen[0], "authorization"), "");
}

TEST_CASE(error_statuses_come_back_with_their_bodies) {
    wandb_test::StandInServer server([](const wandb_test::ReceivedRequest &request) {
        if (request.path == "/forbidden") return wandb_test::Reply{403, "{\"errors\":[{\"message\":\"no access\"}]}"};
        if (request.path == "/missing") return wandb_test::Reply{404, "{\"error\":\"not found\"}"};
        if (request.path == "/busy") return wandb_test::Reply{503, "try later"};
        return wandb_test::Reply{500, ""};
    });
    std::expected<spc::HttpResponse, spc::HttpFailure> forbidden = spc::http_post_json({}, request_to(server.base_url() + "/forbidden"));
    REQUIRE(forbidden.has_value());
    CHECK_EQ(forbidden->status, 403);
    CHECK_EQ(forbidden->body, "{\"errors\":[{\"message\":\"no access\"}]}");
    std::expected<spc::HttpResponse, spc::HttpFailure> missing = spc::http_post_json({}, request_to(server.base_url() + "/missing"));
    REQUIRE(missing.has_value());
    CHECK_EQ(missing->status, 404);
    std::expected<spc::HttpResponse, spc::HttpFailure> busy = spc::http_post_json({}, request_to(server.base_url() + "/busy"));
    REQUIRE(busy.has_value());
    CHECK_EQ(busy->status, 503);
    CHECK_EQ(busy->body, "try later");
    // an empty body
    std::expected<spc::HttpResponse, spc::HttpFailure> empty = spc::http_post_json({}, request_to(server.base_url() + "/other"));
    REQUIRE(empty.has_value());
    CHECK_EQ(empty->status, 500);
    CHECK_EQ(empty->body, "");
}

TEST_CASE(response_bodies_keep_their_line_breaks) {
    wandb_test::StandInServer server([](const wandb_test::ReceivedRequest &request) {
        if (request.path == "/trailing") return wandb_test::Reply{200, "first\nsecond\n"};
        if (request.path == "/digits") return wandb_test::Reply{200, "body\n404"};
        return wandb_test::Reply{200, "\n"};
    });
    CHECK_EQ(spc::http_post_json({}, request_to(server.base_url() + "/trailing")).value().body, "first\nsecond\n");
    // a body that ends like the status line curl appends
    std::expected<spc::HttpResponse, spc::HttpFailure> digits = spc::http_post_json({}, request_to(server.base_url() + "/digits"));
    REQUIRE(digits.has_value());
    CHECK_EQ(digits->status, 200);
    CHECK_EQ(digits->body, "body\n404");
    CHECK_EQ(spc::http_post_json({}, request_to(server.base_url() + "/newline")).value().body, "\n");
}

TEST_CASE(large_bodies_travel_complete_in_both_directions) {
    const std::string large_reply = patterned_text(2'500'000);
    wandb_test::StandInServer server([&](const wandb_test::ReceivedRequest &) { return wandb_test::Reply{200, large_reply}; });
    const std::string large_body = patterned_text(3'300'000);
    std::expected<spc::HttpResponse, spc::HttpFailure> response =
        spc::http_post_json({}, request_to(server.base_url() + "/files/e/p/r/file_stream", large_body));
    if (!response) test::note(response.error().message);
    REQUIRE(response.has_value());
    CHECK_EQ(response->status, 200);
    CHECK(response->body == large_reply);
    std::vector<wandb_test::ReceivedRequest> seen = server.received();
    REQUIRE(seen.size() == 1u);
    CHECK(seen[0].body == large_body);
    CHECK_EQ(wandb_test::header_of(seen[0], "content-length"), "3300000");
}

TEST_CASE(a_refused_connection_is_worth_retrying) {
    std::string url = std::format("http://127.0.0.1:{}/graphql", wandb_test::unused_port());
    std::expected<spc::HttpResponse, spc::HttpFailure> response = spc::http_post_json({}, request_to(url));
    REQUIRE(!response.has_value());
    CHECK(response.error().worth_retrying);
    CHECK(response.error().message.starts_with("curl exit code 7"));
    CHECK(!contains(response.error().message, "s3cr3t"));
}

TEST_CASE(a_connection_the_server_drops_is_worth_retrying) {
    wandb_test::StandInServer server([](const wandb_test::ReceivedRequest &) {
        wandb_test::Reply reply;
        reply.drop_connection = true;
        return reply;
    });
    std::expected<spc::HttpResponse, spc::HttpFailure> response = spc::http_post_json({}, request_to(server.base_url() + "/graphql"));
    REQUIRE(!response.has_value());
    CHECK(response.error().worth_retrying);
    CHECK(response.error().message.starts_with("curl exit code 52"));
}

TEST_CASE(a_server_that_does_not_answer_in_time_is_worth_retrying) {
    wandb_test::StandInServer server([](const wandb_test::ReceivedRequest &) {
        wandb_test::Reply reply{200, "{}"};
        reply.delay_milliseconds = 4000;
        return reply;
    });
    spc::HttpRequest request = request_to(server.base_url() + "/graphql");
    request.timeout_seconds = 1;
    auto begin = std::chrono::steady_clock::now();
    std::expected<spc::HttpResponse, spc::HttpFailure> response = spc::http_post_json({}, request);
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    REQUIRE(!response.has_value());
    CHECK(response.error().worth_retrying);
    CHECK(response.error().message.starts_with("curl exit code 28"));
    CHECK(seconds < 3.5);
}

TEST_CASE(a_missing_curl_program_is_named_and_not_retried) {
    spc::HttpClient client;
    client.curl_program = "/no/such/directory/curl";
    std::expected<spc::HttpResponse, spc::HttpFailure> response = spc::http_post_json(client, request_to("http://127.0.0.1:1/x"));
    REQUIRE(!response.has_value());
    CHECK(!response.error().worth_retrying);
    CHECK(contains(response.error().message, "/no/such/directory/curl"));
}

TEST_CASE(a_program_that_reads_nothing_does_not_kill_the_caller) {
    // `true` ends at once without reading its input: writing the 5 MB body hits a closed pipe, which must come
    // back as a failure and not as a SIGPIPE that ends this test program
    spc::HttpClient client;
    client.curl_program = "true";
    std::expected<spc::HttpResponse, spc::HttpFailure> response =
        spc::http_post_json(client, request_to("http://127.0.0.1:1/x", patterned_text(5'000'000)));
    REQUIRE(!response.has_value());
    CHECK_EQ(response.error().message, "curl reported no HTTP status for the exchange");
    // and the signal is not left pending for whatever writes to a closed pipe next
    sigset_t pending;
    sigpending(&pending);
    CHECK(sigismember(&pending, SIGPIPE) == 0);
}

TEST_CASE(a_program_that_fails_reports_its_exit_code) {
    spc::HttpClient client;
    client.curl_program = "false";
    std::expected<spc::HttpResponse, spc::HttpFailure> response = spc::http_post_json(client, request_to("http://127.0.0.1:1/x"));
    REQUIRE(!response.has_value());
    CHECK(!response.error().worth_retrying);
    CHECK_EQ(response.error().message, "curl exit code 1");
}

TEST_CASE(addresses_that_could_break_the_option_file_are_refused) {
    for (const char *url : {"http://127.0.0.1:1/a b", "http://127.0.0.1:1/a\"b", "http://127.0.0.1:1/a\\b",
                            "http://127.0.0.1:1/a\nurl = \"http://evil.test\"", "ftp://127.0.0.1/x", "127.0.0.1/x", ""}) {
        std::expected<spc::HttpResponse, spc::HttpFailure> response = spc::http_post_json({}, request_to(url));
        REQUIRE(!response.has_value());
        CHECK(!response.error().worth_retrying);
    }
    spc::HttpRequest no_time = request_to("http://127.0.0.1:1/x");
    no_time.timeout_seconds = 0;
    CHECK(!spc::http_post_json({}, no_time).has_value());
}

TEST_CASE(a_login_with_any_characters_travels_intact) {
    wandb_test::StandInServer server([](const wandb_test::ReceivedRequest &) { return wandb_test::Reply{200, "{}"}; });
    spc::HttpRequest request = request_to(server.base_url() + "/graphql");
    request.basic_login = "api:quote\" backslash\\ percent% hash# newline-free";
    REQUIRE(spc::http_post_json({}, request).has_value());
    std::vector<wandb_test::ReceivedRequest> seen = server.received();
    REQUIRE(seen.size() == 1u);
    CHECK_EQ(wandb_test::header_of(seen[0], "authorization"), "Basic " + spc::base64_encode(request.basic_login));
}
