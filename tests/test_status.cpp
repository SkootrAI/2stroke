#include <memory>
#include <string>

#include "core/status.h"
#include "core/test.h"

using ts::Result;
using ts::Status;
using ts::StatusCode;

namespace {

Result<int> parse_positive(int v) {
  if (v <= 0) return ts::invalid_argument("value %d is not positive", v);
  return v;
}

Status use_parse(int v, int* out) {
  TS_ASSIGN_OR_RETURN(int x, parse_positive(v));
  *out = x * 2;
  return Status::ok();
}

Status chain(int v) {
  TS_RETURN_IF_ERROR(parse_positive(v).status().is_ok() ? Status::ok() : ts::not_found("missing"));
  return Status::ok();
}

}  // namespace

TEST(status_ok_and_error) {
  Status ok;
  CHECK(ok.is_ok());
  CHECK_EQ(ok.to_string(), std::string("OK"));
  Status e = ts::out_of_range("index %d of %d", 5, 3);
  CHECK(!e.is_ok());
  CHECK(e.code() == StatusCode::kOutOfRange);
  CHECK_EQ(e.message(), std::string("index 5 of 3"));
  CHECK_EQ(e.to_string(), std::string("OutOfRange: index 5 of 3"));
  CHECK_EQ(e.with_context("loading").message(), std::string("loading: index 5 of 3"));
  CHECK(ok.with_context("x").is_ok());
}

TEST(status_result_value_and_error) {
  Result<int> a = parse_positive(4);
  REQUIRE(a.is_ok());
  CHECK_EQ(*a, 4);
  Result<int> b = parse_positive(-1);
  CHECK(!b.is_ok());
  CHECK(b.status().code() == StatusCode::kInvalidArgument);
  CHECK_EQ(b.value_or(7), 7);
}

TEST(status_result_move_only_and_copies) {
  Result<std::unique_ptr<int>> r(std::make_unique<int>(42));
  REQUIRE(r.is_ok());
  std::unique_ptr<int> p = std::move(r).value();
  CHECK_EQ(*p, 42);

  Result<std::string> s(std::string("hello"));
  Result<std::string> copy = s;
  CHECK_EQ(*copy, std::string("hello"));
  copy = Result<std::string>(ts::internal_error("boom"));
  CHECK(!copy.is_ok());
  copy = s;
  CHECK_EQ(copy->size(), 5u);
}

TEST(status_macros) {
  int out = 0;
  CHECK_OK(use_parse(3, &out));
  CHECK_EQ(out, 6);
  Status e = use_parse(0, &out);
  CHECK(e.code() == StatusCode::kInvalidArgument);
  CHECK(chain(1).is_ok());
  CHECK(chain(-1).code() == StatusCode::kNotFound);
}

TEST(status_long_message) {
  std::string big(5000, 'x');
  Status e = ts::io_error("%s", big.c_str());
  CHECK_EQ(e.message().size(), 5000u);
}
