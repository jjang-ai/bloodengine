/* json_min.h — small strict JSON reader for config.json and Safetensors headers. MIT License. */
#ifndef BLOODENGINE_VULKAN_JSON_MIN_H
#define BLOODENGINE_VULKAN_JSON_MIN_H

#include <cstdint>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace bloodengine::vulkan {

struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0.0;
    std::string str; /* String value, or the exact digits of a Number */
    std::vector<Json> arr;
    std::map<std::string, Json> obj;

    const Json* get(const char* key) const {
        if (kind != Object) return nullptr;
        auto it = obj.find(key);
        return (it == obj.end() || it->second.kind == Null) ? nullptr : &it->second;
    }
    uint64_t as_u64(const char* what) const {
        if (kind != Number || str.empty() || str.find_first_not_of("0123456789") != std::string::npos || str.size() > 19) {
            throw std::runtime_error(std::string(what) + " must be a whole number");
        }
        return std::strtoull(str.c_str(), nullptr, 10);
    }
};

class JsonParser {
public:
    static Json parse(const char* p, size_t n) {
        JsonParser j(p, p + n);
        Json v = j.value(0);
        j.ws();
        if (j.p_ != j.end_) j.fail("text after the end");
        return v;
    }

private:
    JsonParser(const char* p, const char* end) : p_(p), end_(end) {}
    const char* p_;
    const char* end_;

    [[noreturn]] void fail(const char* m) const { throw std::runtime_error(std::string("bad JSON: ") + m); }
    void ws() { while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_; }
    char peek() { ws(); if (p_ >= end_) fail("cut short"); return *p_; }
    void expect(char c) { if (peek() != c) fail("unexpected character"); ++p_; }
    bool word(const char* w) {
        const char* q = p_;
        while (*w) { if (q >= end_ || *q != *w) return false; ++q; ++w; }
        p_ = q;
        return true;
    }

    uint32_t hex4() {
        if (end_ - p_ < 4) fail("cut short");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v = v * 16u + (c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10
                         : c >= 'A' && c <= 'F' ? c - 'A' + 10 : (fail("bad \\u escape"), 0));
        }
        return v;
    }
    static void utf8(std::string& s, uint32_t c) {
        if (c < 0x80) { s += static_cast<char>(c); }
        else if (c < 0x800) { s += static_cast<char>(0xC0 | (c >> 6)); s += static_cast<char>(0x80 | (c & 63)); }
        else if (c < 0x10000) {
            s += static_cast<char>(0xE0 | (c >> 12)); s += static_cast<char>(0x80 | ((c >> 6) & 63));
            s += static_cast<char>(0x80 | (c & 63));
        } else {
            s += static_cast<char>(0xF0 | (c >> 18)); s += static_cast<char>(0x80 | ((c >> 12) & 63));
            s += static_cast<char>(0x80 | ((c >> 6) & 63)); s += static_cast<char>(0x80 | (c & 63));
        }
    }
    std::string string() {
        expect('"');
        std::string s;
        while (true) {
            if (p_ >= end_) fail("cut short");
            const char c = *p_++;
            if (c == '"') return s;
            if (c != '\\') { s += c; continue; }
            if (p_ >= end_) fail("cut short");
            switch (*p_++) {
                case '"': s += '"'; break;
                case '\\': s += '\\'; break;
                case '/': s += '/'; break;
                case 'b': s += '\b'; break;
                case 'f': s += '\f'; break;
                case 'n': s += '\n'; break;
                case 'r': s += '\r'; break;
                case 't': s += '\t'; break;
                case 'u': {
                    uint32_t u = hex4();
                    if (u >= 0xD800 && u < 0xDC00 && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                        p_ += 2;
                        u = 0x10000u + ((u - 0xD800u) << 10) + ((hex4() - 0xDC00u) & 0x3FFu);
                    }
                    utf8(s, u);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }

    Json value(int depth) {
        if (depth > 64) fail("nested too deep");
        Json v;
        const char c = peek();
        if (c == '{') {
            ++p_;
            v.kind = Json::Object;
            if (peek() == '}') { ++p_; return v; }
            while (true) {
                ws();
                std::string k = string();
                expect(':');
                Json item = value(depth + 1);
                if (!v.obj.emplace(std::move(k), std::move(item)).second) fail("a key appears twice");
                if (peek() == ',') { ++p_; continue; }
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            ++p_;
            v.kind = Json::Array;
            if (peek() == ']') { ++p_; return v; }
            while (true) {
                v.arr.push_back(value(depth + 1));
                if (peek() == ',') { ++p_; continue; }
                expect(']');
                return v;
            }
        }
        if (c == '"') { v.kind = Json::String; v.str = string(); return v; }
        if (word("true")) { v.kind = Json::Bool; v.b = true; return v; }
        if (word("false")) { v.kind = Json::Bool; return v; }
        if (word("null")) return v;
        const char* s = p_;
        while (p_ < end_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '-' || *p_ == '+' || *p_ == '.' || *p_ == 'e' || *p_ == 'E')) ++p_;
        if (s == p_) fail("unexpected character");
        v.kind = Json::Number;
        v.str.assign(s, p_);
        char* stop = nullptr;
        v.num = std::strtod(v.str.c_str(), &stop);
        if (*stop != '\0') fail("bad number");
        return v;
    }
};

} // namespace bloodengine::vulkan

#endif
