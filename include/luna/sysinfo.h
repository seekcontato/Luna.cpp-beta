#pragma once
#include <cstdint>
#include <cstddef>

namespace luna {

struct MemInfo {
    uint64_t total_mb = 0;      // RAM física total
    uint64_t available_mb = 0;  // RAM livre/reaproveitável AGORA (o que importa pra decidir)
    bool     ok = false;        // false = não conseguiu ler (plataforma não suportada etc)
};

// Lê memória do sistema operacional (Linux/Android via /proc/meminfo,
// macOS via sysctl+vm_statistics, Windows via GlobalMemoryStatusEx).
MemInfo get_mem_info();

// Formata "1.8 GB" / "512 MB" de um valor em MB, pra mensagens pro usuário.
const char* format_mb_cstr(uint64_t mb, char* buf, size_t bufsize);

}
