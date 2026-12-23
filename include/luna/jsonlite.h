#pragma once
// JSON minimalista (só o que o projeto precisa: escapar texto e ler campos
// simples de objetos planos). Não é um parser genérico, de propósito.
#include <string>
#include <vector>
#include <cstdlib>
#include <cstdio>

namespace luna { namespace json {

inline std::string escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if ((unsigned char)c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)(unsigned char)c);
                    out += buf;
                } else out += c;
        }
    }
    return out;
}

inline void append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
    else { out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F)); out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F)); }
}

inline bool get_string(const std::string& body, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p);
    if (p == std::string::npos) return false;
    p = body.find('"', p);
    if (p == std::string::npos) return false;
    ++p;
    std::string val;
    while (p < body.size() && body[p] != '"') {
        if (body[p] == '\\' && p + 1 < body.size()) {
            char n = body[p + 1];
            if (n == 'n') { val += '\n'; p += 2; }
            else if (n == 't') { val += '\t'; p += 2; }
            else if (n == 'r') { val += '\r'; p += 2; }
            else if (n == 'u' && p + 5 < body.size()) {
                unsigned cp = (unsigned)std::strtoul(body.substr(p + 2, 4).c_str(), nullptr, 16);
                p += 6;
                if (cp >= 0xD800 && cp < 0xDC00 && p + 5 < body.size() && body[p] == '\\' && body[p + 1] == 'u') {
                    unsigned lo = (unsigned)std::strtoul(body.substr(p + 2, 4).c_str(), nullptr, 16);
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    p += 6;
                }
                append_utf8(val, cp);
            } else { val += n; p += 2; }
        } else { val += body[p]; ++p; }
    }
    out = val;
    return true;
}

inline bool get_number(const std::string& body, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return false;
    p = body.find(':', p);
    if (p == std::string::npos) return false;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    char* end = nullptr;
    out = std::strtod(body.c_str() + p, &end);
    return end != body.c_str() + p;
}

}}
