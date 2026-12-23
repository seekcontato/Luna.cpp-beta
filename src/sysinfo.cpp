#include "luna/sysinfo.h"
#include <cstdio>

#if defined(__linux__) || defined(__ANDROID__)
#include <fstream>
#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#include <mach/mach.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace luna {

MemInfo get_mem_info() {
    MemInfo m;

#if defined(__linux__) || defined(__ANDROID__)
    // /proc/meminfo existe tanto em Linux de PC quanto em Android — mesmo
    // caminho de código serve os dois.
    std::ifstream f("/proc/meminfo");
    if (!f) return m;
    std::string line;
    uint64_t mem_total_kb = 0, mem_available_kb = 0;
    bool got_available = false;
    while (std::getline(f, line)) {
        uint64_t kb = 0;
        if (std::sscanf(line.c_str(), "MemTotal: %llu kB", (unsigned long long*)&kb) == 1) {
            mem_total_kb = kb;
        } else if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", (unsigned long long*)&kb) == 1) {
            mem_available_kb = kb;
            got_available = true;
        }
    }
    if (mem_total_kb == 0) return m;
    m.total_mb = mem_total_kb / 1024;
    // Kernels bem antigos (raro, mas alguns Android customizados) não têm
    // MemAvailable — nesse caso usamos o total como estimativa conservadora
    // de "pode não caber", preferindo avisar demais a travar o aparelho.
    m.available_mb = got_available ? (mem_available_kb / 1024) : m.total_mb;
    m.ok = true;
    return m;

#elif defined(__APPLE__)
    int64_t total = 0;
    size_t len = sizeof(total);
    if (sysctlbyname("hw.memsize", &total, &len, nullptr, 0) != 0) return m;
    m.total_mb = (uint64_t)total / (1024*1024);

    mach_port_t host = mach_host_self();
    vm_size_t page_size = 4096;
    host_page_size(host, &page_size);
    vm_statistics64_data_t vm_stat;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm_stat, &count) == KERN_SUCCESS) {
        uint64_t free_bytes = (uint64_t)(vm_stat.free_count + vm_stat.inactive_count) * page_size;
        m.available_mb = free_bytes / (1024*1024);
    } else {
        m.available_mb = m.total_mb; // fallback conservador
    }
    m.ok = true;
    return m;

#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (!GlobalMemoryStatusEx(&st)) return m;
    m.total_mb     = (uint64_t)(st.ullTotalPhys / (1024*1024));
    m.available_mb = (uint64_t)(st.ullAvailPhys / (1024*1024));
    m.ok = true;
    return m;

#else
    return m; // plataforma não reconhecida — chamador trata m.ok == false
#endif
}

const char* format_mb_cstr(uint64_t mb, char* buf, size_t bufsize) {
    if (mb >= 1024) std::snprintf(buf, bufsize, "%.1f GB", mb / 1024.0);
    else            std::snprintf(buf, bufsize, "%llu MB", (unsigned long long)mb);
    return buf;
}

}
