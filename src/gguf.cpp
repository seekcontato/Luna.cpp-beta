#include "luna/gguf.h"
#include "luna/quant.h"
#include <cstdio>
#include <stdexcept>
#include <climits>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace luna {

static constexpr uint32_t GGUF_MAGIC = 0x46554747u;

std::string GgufFile::read_string(const uint8_t*& p, const uint8_t* end) {
    if (p + 8 > end) throw std::runtime_error("gguf: str header overflow");
    uint64_t n; std::memcpy(&n, p, 8); p += 8;
    if (n > (uint64_t)(end - p)) throw std::runtime_error("gguf: str data overflow");
    std::string s(reinterpret_cast<const char*>(p), n);
    p += n;
    return s;
}

GgufValue GgufFile::read_value(GgufType t, const uint8_t*& p, const uint8_t* end) {
    auto need = [&](size_t n) {
        if (p + n > end) throw std::runtime_error("gguf: value overflow");
    };
    switch (t) {
        case GgufType::U8:   { need(1); uint8_t  v; std::memcpy(&v,p,1); p+=1; return v; }
        case GgufType::I8:   { need(1); int8_t   v; std::memcpy(&v,p,1); p+=1; return v; }
        case GgufType::U16:  { need(2); uint16_t v; std::memcpy(&v,p,2); p+=2; return v; }
        case GgufType::I16:  { need(2); int16_t  v; std::memcpy(&v,p,2); p+=2; return v; }
        case GgufType::U32:  { need(4); uint32_t v; std::memcpy(&v,p,4); p+=4; return v; }
        case GgufType::I32:  { need(4); int32_t  v; std::memcpy(&v,p,4); p+=4; return v; }
        case GgufType::F32:  { need(4); float    v; std::memcpy(&v,p,4); p+=4; return v; }
        case GgufType::Bool: { need(1); uint8_t  v; std::memcpy(&v,p,1); p+=1; return v != 0; }  // byte != 0/1 em bool cru e UB
        case GgufType::U64:  { need(8); uint64_t v; std::memcpy(&v,p,8); p+=8; return v; }
        case GgufType::I64:  { need(8); int64_t  v; std::memcpy(&v,p,8); p+=8; return v; }
        case GgufType::F64:  { need(8); double   v; std::memcpy(&v,p,8); p+=8; return v; }
        case GgufType::String: return GgufString{read_string(p, end)};
        case GgufType::Array: {
            need(12);
            uint32_t at; std::memcpy(&at, p, 4); p += 4;
            uint64_t n;  std::memcpy(&n,  p, 8); p += 8;
            if (at > (uint32_t)GgufType::F64) throw std::runtime_error("gguf: tipo de array desconhecido");
            // Array de array não existe no formato GGUF: sem este guarda um
            // arquivo malicioso recursava até estourar a pilha.
            if (at == (uint32_t)GgufType::Array) throw std::runtime_error("gguf: array aninhado nao suportado");
            auto arr = std::make_shared<GgufArray>();
            arr->type = static_cast<GgufType>(at);
            // Cada elemento ocupa ao menos 1 byte no arquivo; contagens
            // maiores que isso são impossíveis e, sem o teto, o reserve()
            // abaixo alocava gigabytes com um arquivo pequeno.
            if (n > (uint64_t)(end - p)) throw std::runtime_error("gguf: array maior que o arquivo");
            arr->items.reserve((size_t)n);
            for (uint64_t i = 0; i < n; ++i)
                arr->items.push_back(read_value(arr->type, p, end));
            return arr;
        }
    }
    throw std::runtime_error("gguf: tipo desconhecido");
}

bool GgufFile::load(const std::string& path) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;

    struct stat st{};
    if (fstat(fd_, &st) != 0) { close(); return false; }
    mmap_size_ = (size_t)st.st_size;
    if (mmap_size_ < 24) { close(); return false; }   // cabecalho minimo
    mmap_base_ = (uint8_t*)mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mmap_base_ == MAP_FAILED) { mmap_base_ = nullptr; close(); return false; }

    // Antes, qualquer falha depois do mmap devolvia false SEM fechar (vazava
    // o mapeamento) e os throw de read_string/read_value nao eram capturados
    // em lugar nenhum -> arquivo truncado/corrompido derrubava o programa
    // com std::terminate em vez de dar erro legivel.
    try {
        const uint8_t* p   = mmap_base_;
        const uint8_t* end = mmap_base_ + mmap_size_;
        auto need = [&](size_t n) {
            if ((size_t)(end - p) < n) throw std::runtime_error("gguf: arquivo truncado");
        };

        uint32_t magic, version;
        need(4); std::memcpy(&magic, p, 4); p += 4;
        if (magic != GGUF_MAGIC) throw std::runtime_error("gguf: magic invalido (nao e um .gguf)");
        need(4); std::memcpy(&version, p, 4); p += 4;
        if (version < 2 || version > 3) throw std::runtime_error("gguf: versao nao suportada");

        uint64_t tcount, mcount;
        need(16); std::memcpy(&tcount, p, 8); p += 8;
        std::memcpy(&mcount, p, 8); p += 8;
        // cada entrada ocupa bem mais que 8 bytes; isso barra contagens absurdas
        if (tcount > mmap_size_ / 8 || mcount > mmap_size_ / 8)
            throw std::runtime_error("gguf: contagem de tensores/metadados absurda");

        for (uint64_t i = 0; i < mcount; ++i) {
            std::string k = read_string(p, end);
            need(4);
            uint32_t t; std::memcpy(&t, p, 4); p += 4;
            meta_[k] = read_value((GgufType)t, p, end);
        }

        tensors_.resize(tcount);
        for (uint64_t i = 0; i < tcount; ++i) {
            TensorInfo& ti = tensors_[i];
            ti.name = read_string(p, end);
            need(4);
            uint32_t nd; std::memcpy(&nd, p, 4); p += 4;
            if (nd > 4) throw std::runtime_error("gguf: tensor com mais de 4 dimensoes");
            ti.n_dims = nd;
            need((size_t)nd * 8 + 4 + 8);
            for (uint32_t d = 0; d < nd; ++d) { std::memcpy(&ti.dims[d], p, 8); p += 8; }
            for (uint32_t d = nd; d < 4; ++d) ti.dims[d] = 1;
            uint32_t ty; std::memcpy(&ty, p, 4); p += 4;
            ti.type = (GgmlType)ty;
            std::memcpy(&ti.offset, p, 8); p += 8;

            // Validação de tensor (antes não existia): dims com zero,
            // produto com overflow, tipo desconhecido ou dados além do
            // fim do arquivo passavam batido e o backend lia fora do
            // mmap (SIGBUS / lixo) na primeira inferência.
            if (ggml_type_size(ti.type) == 0 && ti.type != GgmlType::F32) {
                // Tipo reconhecido mas sem suporte: o motivo em pt-BR
                // diz o porquê (ex: IQ com grade, variante de GPU, tipo
                // removido). Tipo de número desconhecido cai no erro genérico.
                const char* motivo = ggml_type_unsupported_reason(ti.type);
                if (motivo)
                    throw std::runtime_error("gguf: tensor '" + ti.name + "' usa o tipo ggml " +
                        ggml_type_name(ti.type) + " (sem suporte): " + motivo);
                throw std::runtime_error("gguf: tensor '" + ti.name + "' com tipo ggml desconhecido/sem suporte");
            }
            size_t n = 1;
            for (uint32_t d = 0; d < nd; ++d) {
                if (ti.dims[d] == 0) throw std::runtime_error("gguf: tensor '" + ti.name + "' com dimensao zero");
                if (n > (size_t)-1 / (size_t)ti.dims[d])
                    throw std::runtime_error("gguf: tensor '" + ti.name + "' grande demais (overflow)");
                n *= (size_t)ti.dims[d];
            }
            ti.n_elements = n;
            // Bytes que este tensor ocupa na seção de dados (linhas
            // arredondadas para o bloco de quantização). Uma linha tem
            // dims[0] elementos; há dims[1]*dims[2]*... linhas (1, se o
            // tensor for 1-D — o bug anterior usava n_elements aqui e
            // recusava tensores 1-D legítimos, como os biases).
            size_t rows = 1;
            for (uint32_t d = 1; d < nd; ++d) rows *= (size_t)ti.dims[d];
            // dims[0] > INT_MAX truncava no cast p/ int e o produto
            // row_bytes*rows podia transbordar size_t (ex.: dims
            // [2^61,2] F32 -> n_bytes=0): o load aceitava tensor
            // absurdo e o backend lia fora do mmap.
            if (ti.dims[0] > (uint64_t)INT32_MAX)
                throw std::runtime_error("gguf: tensor '" + ti.name + "' com dimensao grande demais");
            size_t row = ggml_row_bytes(ti.type, (int)ti.dims[0]);
            if (row != 0 && rows > (size_t)-1 / row)
                throw std::runtime_error("gguf: tensor '" + ti.name + "' grande demais (overflow)");
            ti.n_bytes = row * rows;
            if (ti.offset > mmap_size_)
                throw std::runtime_error("gguf: offset de tensor fora do arquivo (arquivo truncado?)");
        }

        // Alinhamento: o padrao e 32, mas o arquivo pode declarar outro em
        // general.alignment (antes era fixo em 32).
        size_t align = (size_t)get_int("general.alignment", 32);
        if (align == 0 || (align & (align - 1)) != 0) align = 32;
        size_t consumed = (size_t)(p - mmap_base_);
        size_t aligned  = (consumed + align - 1) & ~(align - 1);
        for (auto& ti : tensors_) {
            if (aligned + ti.offset > mmap_size_ || ti.n_bytes > mmap_size_ - (aligned + ti.offset))
                throw std::runtime_error("gguf: dados do tensor '" + ti.name + "' fora do arquivo (arquivo truncado?)");
            ti.data = mmap_base_ + aligned + ti.offset;
        }

        auto it = meta_.find("general.architecture");
        if (it != meta_.end())
            if (auto* s = std::get_if<GgufString>(&it->second)) arch_ = s->value;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[gguf] %s: %s\n", path.c_str(), e.what());
        close();
        return false;
    }
    return true;
}

void GgufFile::close() {
    if (mmap_base_) { munmap(mmap_base_, mmap_size_); mmap_base_ = nullptr; }
    if (fd_ >= 0)   { ::close(fd_); fd_ = -1; }
    tensors_.clear(); meta_.clear(); arch_.clear(); mmap_size_ = 0;
}

const TensorInfo* GgufFile::tensor(const std::string& n) const {
    for (auto& t : tensors_) if (t.name == n) return &t;
    return nullptr;
}

int64_t GgufFile::get_int(const std::string& k, int64_t d) const {
    auto it = meta_.find(k);
    if (it == meta_.end()) return d;
    return std::visit([&](auto&& v) -> int64_t {
        using T = std::decay_t<decltype(v)>;
        // bool é "aritmético" em C++, mas um metadado booleano não é um
        // número: sem este guarda, get_int("...") lia true como 1.
        if constexpr (std::is_same_v<T, bool>) return d;
        else if constexpr (std::is_arithmetic_v<T>) return (int64_t)v;
        else return d;
    }, it->second);
}

float GgufFile::get_float(const std::string& k, float d) const {
    auto it = meta_.find(k);
    if (it == meta_.end()) return d;
    return std::visit([&](auto&& v) -> float {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, bool>) return d;
        else if constexpr (std::is_arithmetic_v<T>) return (float)v;
        else return d;
    }, it->second);
}

std::string GgufFile::get_str(const std::string& k, const std::string& d) const {
    auto it = meta_.find(k);
    if (it == meta_.end()) return d;
    if (auto* s = std::get_if<GgufString>(&it->second)) return s->value;
    return d;
}

}
