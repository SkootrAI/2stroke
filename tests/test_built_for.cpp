// A chip the binary has no GPU code for is refused by name when its device is opened.
#include <string>

#include "backend/backend.h"
#include "core/test.h"

using ts::backend::check_built_for;

TEST(built_for_listed_chips) {
  CHECK(check_built_for("gfx1201", "gfx1201,gfx1151").is_ok());
  CHECK(check_built_for("gfx1151", "gfx1201,gfx1151:xnack-").is_ok());
  CHECK(check_built_for("gfx1100", "").is_ok());
}

TEST(built_for_refuses_others_by_name) {
  const ts::Status s = check_built_for("gfx1100", "gfx1201,gfx1151");
  CHECK(!s.is_ok());
  CHECK_EQ(static_cast<int>(s.code()), static_cast<int>(ts::StatusCode::kUnimplemented));
  CHECK(s.message().find("gfx1201 and gfx1151, not for gfx1100") != std::string::npos);
  CHECK(!check_built_for("gfx120", "gfx1201").is_ok());  // a prefix is not the chip
}
