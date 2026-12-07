#pragma once
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace xeniphs::test {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& Registry() {
    static std::vector<TestCase> cases;
    return cases;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        Registry().push_back({name, std::move(fn)});
    }
};

inline void Require(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        std::ostringstream oss;
        oss << file << ":" << line << " assertion failed: " << expr;
        throw std::runtime_error(oss.str());
    }
}

} // namespace xeniphs::test

#define XN_TEST(name) \
    static void test_fn_##name(); \
    static ::xeniphs::test::Registrar test_reg_##name(#name, test_fn_##name); \
    static void test_fn_##name()

#define XN_EXPECT(expr) ::xeniphs::test::Require((expr), #expr, __FILE__, __LINE__)
