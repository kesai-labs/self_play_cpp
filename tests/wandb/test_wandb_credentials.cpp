// Tests of src/wandb/credentials: the netrc reader, the order of the places a key is looked for in, the rules for
// files that hold a key, and that no error text repeats what such a file holds.
#include "tests/harness/test_harness.hpp"
#include "tests/wandb/wandb_test_util.hpp"
#include "wandb/credentials.hpp"

namespace {

const char *const host = "api.example.test";

// What netrc_find_password returns, flattened for one-line checks: the password, "<none>" or "error: <text>".
std::string password_in(std::string_view netrc_text, std::string_view for_host = host) {
    std::expected<std::optional<std::string>, std::string> password = spc::netrc_find_password(netrc_text, for_host);
    if (!password) return "error: " + password.error();
    return password->has_value() ? **password : "<none>";
}

// What wandb_find_api_key returns, flattened: "<secret> from <source>" or "error: <text>".
std::string key_in(const spc::WandbEnvironment &environment) {
    std::expected<spc::WandbApiKey, std::string> key = spc::wandb_find_api_key(environment, host);
    if (!key) return "error: " + key.error();
    return key->secret + " from " + key->source;
}

bool contains(std::string_view text, std::string_view part) { return text.find(part) != std::string_view::npos; }

}  // namespace

TEST_CASE(netrc_entry_of_the_host_is_found_in_every_layout) {
    // the layout `wandb login` writes
    CHECK_EQ(password_in("machine api.example.test\n  login user\n  password key_one\n"), "key_one");
    // everything on one line
    CHECK_EQ(password_in("machine api.example.test login user password key_one\n"), "key_one");
    // no newline at the end, tabs and carriage returns as separators
    CHECK_EQ(password_in("machine\tapi.example.test\r\n\tlogin user\r\n\tpassword key_one"), "key_one");
    // other machines before and after
    CHECK_EQ(password_in("machine other.test login a password wrong\n"
                         "machine api.example.test login user password key_one\n"
                         "machine third.test login b password wrong_too\n"),
             "key_one");
    // the password may come before the login, and an account may sit in between
    CHECK_EQ(password_in("machine api.example.test password key_one account team login user\n"), "key_one");
}

TEST_CASE(netrc_host_names_must_match_exactly) {
    const char *text = "machine api.example.test login user password key_one\n";
    CHECK_EQ(password_in(text, "example.test"), "<none>");
    CHECK_EQ(password_in(text, "api.example.test.evil"), "<none>");
    CHECK_EQ(password_in(text, "API.EXAMPLE.TEST"), "<none>");
    CHECK_EQ(password_in("", host), "<none>");
    CHECK_EQ(password_in("\n\n   \n", host), "<none>");
}

TEST_CASE(netrc_default_entry_is_used_only_without_an_entry_for_the_host) {
    CHECK_EQ(password_in("default login anyone password fallback\n"), "fallback");
    CHECK_EQ(password_in("default login anyone password fallback\n"
                         "machine api.example.test login user password key_one\n"),
             "key_one");
    CHECK_EQ(password_in("machine other.test login a password wrong\ndefault login anyone password fallback\n"), "fallback");
    // an entry for the host without a password does not hide a later one
    CHECK_EQ(password_in("machine api.example.test login user\nmachine api.example.test password key_two\n"), "key_two");
}

TEST_CASE(netrc_quotes_escapes_and_comments) {
    CHECK_EQ(password_in("machine api.example.test login user password \"with blank\"\n"), "with blank");
    CHECK_EQ(password_in("machine api.example.test login user password \"a\\\"b\\\\c\"\n"), "a\"b\\c");
    CHECK_EQ(password_in("machine api.example.test login user password a\\ b\n"), "a b");
    // a comment where a keyword is expected runs to the end of its line
    CHECK_EQ(password_in("# the wandb server\nmachine api.example.test # ignored words password nope\n"
                         "  login user\n  password key_one\n"),
             "key_one");
    // in the place of a value '#' is an ordinary character
    CHECK_EQ(password_in("machine api.example.test login user password #key\n"), "#key");
}

TEST_CASE(netrc_macro_definitions_are_skipped) {
    CHECK_EQ(password_in("macdef init\nmachine api.example.test password inside_a_macro\nlcd /tmp\n\n"
                         "machine api.example.test login user password key_one\n"),
             "key_one");
    // a macro that runs to the end of the file hides everything after it
    CHECK_EQ(password_in("macdef init\nmachine api.example.test password inside_a_macro\n"), "<none>");
}

TEST_CASE(netrc_errors_never_repeat_what_the_file_holds) {
    // an unquoted password with a blank: its second half stands where a keyword belongs
    std::string unexpected_word = password_in("machine api.example.test login user password s3cr3t part2\n");
    CHECK(unexpected_word.starts_with("error: "));
    CHECK(!contains(unexpected_word, "part2"));
    CHECK(!contains(unexpected_word, "s3cr3t"));

    std::string open_quote = password_in("machine api.example.test login user password \"s3cr3t\n");
    CHECK(open_quote.starts_with("error: "));
    CHECK(!contains(open_quote, "s3cr3t"));

    CHECK_EQ(password_in("machine api.example.test login user password"), "error: the netrc file ends after 'password'");
    CHECK_EQ(password_in("login user password key_one\n"), "error: the netrc file has 'login' before its first machine entry");
}

TEST_CASE(plausible_keys) {
    CHECK(spc::wandb_is_plausible_api_key("wandb_v1_AbC123-xyz"));
    CHECK(spc::wandb_is_plausible_api_key(std::string(40, 'a')));
    CHECK(spc::wandb_is_plausible_api_key(std::string(512, 'a')));
    CHECK(!spc::wandb_is_plausible_api_key(""));
    CHECK(!spc::wandb_is_plausible_api_key(std::string(513, 'a')));
    CHECK(!spc::wandb_is_plausible_api_key("two words"));
    CHECK(!spc::wandb_is_plausible_api_key("line\nbreak"));
    CHECK(!spc::wandb_is_plausible_api_key("tab\there"));
    CHECK(!spc::wandb_is_plausible_api_key("umlaut\xc3\xa4"));
}

TEST_CASE(host_of_a_server_address) {
    CHECK_EQ(spc::wandb_host_of_url("https://api.wandb.ai").value_or("?"), "api.wandb.ai");
    CHECK_EQ(spc::wandb_host_of_url("https://api.wandb.ai/").value_or("?"), "api.wandb.ai");
    CHECK_EQ(spc::wandb_host_of_url("https://api.example.test:8443/path?x=1").value_or("?"), "api.example.test");
    CHECK_EQ(spc::wandb_host_of_url("http://127.0.0.1:8080").value_or("?"), "127.0.0.1");
    CHECK_EQ(spc::wandb_host_of_url("http://[::1]:8080/graphql").value_or("?"), "::1");
    CHECK(!spc::wandb_host_of_url("api.wandb.ai").has_value());
    CHECK(!spc::wandb_host_of_url("ftp://api.wandb.ai").has_value());
    CHECK(!spc::wandb_host_of_url("https://").has_value());
    CHECK(!spc::wandb_host_of_url("https://:8080").has_value());
    // an address with a password in it is refused, and the refusal does not repeat it
    std::expected<std::string, std::string> with_login = spc::wandb_host_of_url("https://api:s3cr3t@api.wandb.ai");
    REQUIRE(!with_login.has_value());
    CHECK(!contains(with_login.error(), "s3cr3t"));
}

TEST_CASE(the_first_place_that_is_set_decides) {
    std::string directory = wandb_test::fresh_directory("order");
    std::string key_file = directory + "/key";
    std::string netrc_file = directory + "/netrc";
    wandb_test::write_file(key_file, "key_from_file\n", 0600);
    wandb_test::write_file(netrc_file, "machine api.example.test login user password key_from_netrc\n", 0600);

    spc::WandbEnvironment all;
    all.api_key = "key_from_environment";
    all.api_key_file = key_file;
    all.netrc_file = netrc_file;
    CHECK_EQ(key_in(all), "key_from_environment from WANDB_API_KEY");

    spc::WandbEnvironment file_and_netrc;
    file_and_netrc.api_key_file = key_file;
    file_and_netrc.netrc_file = netrc_file;
    CHECK_EQ(key_in(file_and_netrc), "key_from_file from the file " + key_file);

    spc::WandbEnvironment netrc_only;
    netrc_only.netrc_file = netrc_file;
    CHECK_EQ(key_in(netrc_only), "key_from_netrc from the netrc file " + netrc_file);

    // NETRC wins over $HOME/.netrc; without NETRC the file in the home directory is read
    wandb_test::write_file(directory + "/.netrc", "machine api.example.test login user password key_from_home\n", 0600);
    spc::WandbEnvironment home_and_netrc;
    home_and_netrc.home = directory;
    home_and_netrc.netrc_file = netrc_file;
    CHECK_EQ(key_in(home_and_netrc), "key_from_netrc from the netrc file " + netrc_file);
    spc::WandbEnvironment home_only;
    home_only.home = directory;
    CHECK_EQ(key_in(home_only), "key_from_home from the netrc file " + directory + "/.netrc");
}

TEST_CASE(a_place_that_is_set_but_unusable_is_an_error_and_not_skipped) {
    std::string directory = wandb_test::fresh_directory("no_fallthrough");
    std::string netrc_file = directory + "/netrc";
    wandb_test::write_file(netrc_file, "machine api.example.test login user password key_from_netrc\n", 0600);

    spc::WandbEnvironment bad_environment_key;
    bad_environment_key.api_key = "two words";
    bad_environment_key.netrc_file = netrc_file;
    CHECK(key_in(bad_environment_key).starts_with("error: WANDB_API_KEY does not hold an API key"));
    CHECK(!contains(key_in(bad_environment_key), "two words"));

    spc::WandbEnvironment missing_key_file;
    missing_key_file.api_key_file = directory + "/no_such_file";
    missing_key_file.netrc_file = netrc_file;
    CHECK_EQ(key_in(missing_key_file),
             "error: the key file " + directory + "/no_such_file (WANDB_API_KEY_FILE) does not exist");
}

TEST_CASE(key_files_hold_one_key_and_nothing_else) {
    std::string directory = wandb_test::fresh_directory("key_file");
    std::string key_file = directory + "/key";
    spc::WandbEnvironment environment;
    environment.api_key_file = key_file;

    wandb_test::write_file(key_file, "  key_one  \r\n\n", 0600);
    CHECK_EQ(key_in(environment), "key_one from the file " + key_file);
    wandb_test::write_file(key_file, "key_one", 0400);
    CHECK_EQ(key_in(environment), "key_one from the file " + key_file);

    for (const char *content : {"", "\n", "key_one\nkey_two\n", "key one\n"}) {
        wandb_test::write_file(key_file, content, 0600);
        std::string result = key_in(environment);
        CHECK(result.starts_with("error: the key file " + key_file + " does not hold an API key on a single line"));
        CHECK(!contains(result, "key_one"));
    }
    wandb_test::write_file(key_file, std::string(70000, 'a'), 0600);
    CHECK(contains(key_in(environment), "is larger than"));
}

TEST_CASE(files_that_others_can_read_are_refused) {
    std::string directory = wandb_test::fresh_directory("modes");
    std::string key_file = directory + "/key";
    std::string netrc_file = directory + "/netrc";
    spc::WandbEnvironment with_key_file;
    with_key_file.api_key_file = key_file;
    spc::WandbEnvironment with_netrc;
    with_netrc.netrc_file = netrc_file;
    for (mode_t mode : {(mode_t) 0644, (mode_t) 0640, (mode_t) 0604, (mode_t) 0660}) {
        wandb_test::write_file(key_file, "key_one\n", mode);
        std::string key_result = key_in(with_key_file);
        CHECK(contains(key_result, "can be read by other users"));
        CHECK(contains(key_result, "chmod 600 " + key_file));
        CHECK(!contains(key_result, "key_one"));

        wandb_test::write_file(netrc_file, "machine api.example.test login user password key_two\n", mode);
        std::string netrc_result = key_in(with_netrc);
        CHECK(contains(netrc_result, "can be read by other users"));
        CHECK(!contains(netrc_result, "key_two"));
    }
    // a directory in the place of the file
    spc::WandbEnvironment with_directory;
    with_directory.api_key_file = directory;
    CHECK(contains(key_in(with_directory), "is not a regular file"));
}

TEST_CASE(a_missing_key_says_where_one_was_looked_for) {
    std::string directory = wandb_test::fresh_directory("missing");
    spc::WandbEnvironment nothing;
    CHECK_EQ(key_in(nothing),
             "error: no API key for api.example.test: WANDB_API_KEY and WANDB_API_KEY_FILE are not set, and neither NETRC "
             "nor HOME names a netrc file");

    spc::WandbEnvironment home_without_netrc;
    home_without_netrc.home = directory;
    CHECK_EQ(key_in(home_without_netrc),
             "error: no API key for api.example.test: WANDB_API_KEY and WANDB_API_KEY_FILE are not set, and the netrc file " +
                 directory + "/.netrc does not exist");

    wandb_test::write_file(directory + "/.netrc", "machine other.test login user password other_key\n", 0600);
    std::string no_entry = key_in(home_without_netrc);
    CHECK_EQ(no_entry,
             "error: no API key for api.example.test: WANDB_API_KEY and WANDB_API_KEY_FILE are not set, and the netrc file " +
                 directory + "/.netrc has no entry for that host");

    // a netrc entry whose password cannot be a key
    wandb_test::write_file(directory + "/.netrc", "machine api.example.test login user password \"two words\"\n", 0600);
    std::string bad_entry = key_in(home_without_netrc);
    CHECK(contains(bad_entry, "holds no API key in its entry for api.example.test"));
    CHECK(!contains(bad_entry, "two words"));

    // a netrc file that cannot be read as one names the file, not its content
    wandb_test::write_file(directory + "/.netrc", "machine api.example.test password s3cr3t part2\n", 0600);
    std::string broken = key_in(home_without_netrc);
    CHECK(contains(broken, directory + "/.netrc"));
    CHECK(!contains(broken, "s3cr3t"));
    CHECK(!contains(broken, "part2"));
}

TEST_CASE(empty_environment_variables_count_as_unset) {
    // the process environment is read once; an empty value must not shadow the places after it
    ::setenv("WANDB_API_KEY", "", 1);
    ::setenv("WANDB_ENTITY", "team", 1);
    ::setenv("WANDB_BASE_URL", "https://api.example.test", 1);
    ::unsetenv("WANDB_PROJECT");
    spc::WandbEnvironment environment = spc::wandb_environment_from_process();
    CHECK(!environment.api_key.has_value());
    CHECK(!environment.project.has_value());
    CHECK_EQ(environment.entity.value_or("?"), "team");
    CHECK_EQ(environment.base_url.value_or("?"), "https://api.example.test");
    ::unsetenv("WANDB_API_KEY");
    ::unsetenv("WANDB_ENTITY");
    ::unsetenv("WANDB_BASE_URL");
}
