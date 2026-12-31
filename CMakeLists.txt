cmake_minimum_required(VERSION 3.20)
project(luna_lite VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -----------------------------------------------------------------------------
# De propósito, NENHUMA flag de -march é forçada aqui. A versão anterior
# deste projeto ligava "-march=armv8.2-a+dotprod" pra qualquer build
# aarch64, assumindo que todo chip ARM64 tem a extensão dotprod — o que não
# é verdade (alguns SoCs de entrada/meio-termo não têm), e causava SIGILL
# silencioso em hardware sem essa extensão.
#
# Aqui, o código de aceleração que precisa de dotprod (src/sdot.cpp) usa
# atributos de "target" por função, então compila em QUALQUER build aarch64
# sem precisar do -march global, e decide em TEMPO DE EXECUÇÃO (lendo a
# capability real do chip) se usa ou não. Resultado: um binário só, sem
# flags especiais, funciona em qualquer PC e qualquer Android.
#
# LUNA_NATIVE é opcional, pra quem quer espremer desempenho na MESMA
# máquina onde vai compilar E rodar (não dá pra distribuir o binário pra
# outro aparelho depois, pode usar instrução que o outro não tem).
# -----------------------------------------------------------------------------
option(LUNA_NATIVE "Compilar com -march=native (só pra uso na mesma máquina)" OFF)

# -----------------------------------------------------------------------------
# GPU via Vulkan compute (1.6.0). Padrão DESLIGADO: o build continua
# funcionando em qualquer lugar, sem headers de Vulkan.
#
# Com -DLUNA_VULKAN=ON é preciso ter vulkan-headers + glslangValidator
# (no Termux: pkg install vulkan-headers vulkan-loader-android shaderc;
#  no Ubuntu/Debian: apt install libvulkan-dev glslang-tools).
# O shader (shaders/gemv.comp) é compilado para SPIR-V no build e
# embutido no binário, em DUAS variantes: com a entrada x em FP16
# empacotado (kGemvF16Spv, usada quando o pipeline sobe) e com x em
# F32 (kGemvSpv, fallback); em tempo de execução o libvulkan.so é
# aberto com dlopen (nunca linkado), então o binário sobe normalmente
# mesmo sem Vulkan instalado — só não usa a GPU. Sem GPU, tudo cai
# para a CPU em silêncio (ver include/luna/gpu.h). CUDA e OpenCL não
# são usados: CUDA só existe em NVIDIA (não há no celular) e o OpenCL
# do fornecedor não é exposto de forma estável para apps Termux — o
# caminho documentado para GPU no Android é o Vulkan (llama.cpp
# GGML_VULKAN), que funciona no Mali via libvulkan.so, sem root.
# -----------------------------------------------------------------------------
option(LUNA_VULKAN "Compilar com backend de GPU Vulkan (compute shader)" OFF)

if(LUNA_VULKAN)
  find_path(VULKAN_INCLUDE_DIR NAMES vulkan/vulkan.h)
  if(NOT VULKAN_INCLUDE_DIR)
    message(FATAL_ERROR "LUNA_VULKAN=ON precisa de vulkan/vulkan.h (Termux: pkg install vulkan-headers; Ubuntu: apt install libvulkan-dev)")
  endif()
  find_program(GLSLANG_VALIDATOR NAMES glslangValidator)
  if(NOT GLSLANG_VALIDATOR)
    message(FATAL_ERROR "LUNA_VULKAN=ON precisa do glslangValidator (Termux: pkg install shaderc; Ubuntu: apt install glslang-tools)")
  endif()
  # shader -> SPIR-V -> header C embutido no binário (duas variantes)
  set(GEMV_SPV ${CMAKE_BINARY_DIR}/gemv.spv)
  set(GEMV_F16_SPV ${CMAKE_BINARY_DIR}/gemv_f16.spv)
  set(GPU_SPIRV_H ${CMAKE_BINARY_DIR}/gpu_spirv.h)
  set(GEMV_F16_SPIRV_H ${CMAKE_BINARY_DIR}/gemv_f16_spirv.h)
  add_custom_command(
    OUTPUT ${GEMV_SPV}
    COMMAND ${GLSLANG_VALIDATOR} -V ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemv.comp -o ${GEMV_SPV}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemv.comp
    COMMENT "Compilando shader Vulkan (shaders/gemv.comp -> SPIR-V, x F32)")
  add_custom_command(
    OUTPUT ${GEMV_F16_SPV}
    COMMAND ${GLSLANG_VALIDATOR} -V -DX_FP16 ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemv.comp -o ${GEMV_F16_SPV}
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gemv.comp
    COMMENT "Compilando shader Vulkan (shaders/gemv.comp -> SPIR-V, x FP16)")
  add_custom_command(
    OUTPUT ${GPU_SPIRV_H}
    COMMAND ${CMAKE_COMMAND} -DSPV=${GEMV_SPV} -DOUT=${GPU_SPIRV_H} -DVAR=kGemvSpv
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/spv_to_header.cmake
    DEPENDS ${GEMV_SPV}
    COMMENT "Embutindo SPIR-V no binario (gpu_spirv.h)")
  add_custom_command(
    OUTPUT ${GEMV_F16_SPIRV_H}
    COMMAND ${CMAKE_COMMAND} -DSPV=${GEMV_F16_SPV} -DOUT=${GEMV_F16_SPIRV_H} -DVAR=kGemvF16Spv
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/spv_to_header.cmake
    DEPENDS ${GEMV_F16_SPV}
    COMMENT "Embutindo SPIR-V no binario (gemv_f16_spirv.h)")
  add_custom_target(luna_spirv DEPENDS ${GPU_SPIRV_H} ${GEMV_F16_SPIRV_H})
endif()

if(MSVC)
  set(CMAKE_CXX_FLAGS_RELEASE "/O2")
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -funroll-loops")
  if(LUNA_NATIVE)
    add_compile_options(-march=native)
  endif()
endif()

file(GLOB_RECURSE LUNA_CORE_SRC
  src/*.cpp
  src/backends/*/*.cpp
)
list(REMOVE_ITEM LUNA_CORE_SRC ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp)

add_library(luna_core STATIC ${LUNA_CORE_SRC})
target_include_directories(luna_core PUBLIC include)
if(LUNA_VULKAN)
  target_include_directories(luna_core PRIVATE ${CMAKE_BINARY_DIR} ${VULKAN_INCLUDE_DIR})
  target_compile_definitions(luna_core PUBLIC LUNA_VULKAN)
  add_dependencies(luna_core luna_spirv)
  # dlopen (Linux/Android): o libvulkan.so é aberto em tempo de execução.
  target_link_libraries(luna_core PUBLIC ${CMAKE_DL_LIBS})
endif()

find_package(Threads REQUIRED)
target_link_libraries(luna_core PUBLIC Threads::Threads)

# -----------------------------------------------------------------------------
# TTS neural opcional (Piper/VITS via onnxruntime). Padrao DESLIGADO: o build
# continua sem dependencia nova e `luna falar --motor neural` recusa com
# motivo. Com -DLUNA_TTS_ONNXRUNTIME=ON e preciso headers+lib do onnxruntime:
#   Termux/A32: pkg install onnxruntime   (headers em $PREFIX/include)
#   VM/PC: tarball oficial microsoft/onnxruntime e -DONNXRUNTIME_ROOT=<pasta>
# A voz (.onnx + .onnx.json, ex. pt_BR-faber-medium, CC0) NAO vem no repo:
# o usuario aponta com --modelo-tts. Ver RELATORIO-INTEGRACAO-TTS.md.
# -----------------------------------------------------------------------------
option(LUNA_TTS_ONNXRUNTIME "TTS neural Piper via onnxruntime (opcional)" OFF)
if(LUNA_TTS_ONNXRUNTIME)
  # Prefixos candidatos: ONNXRUNTIME_ROOT, $PREFIX do Termux (nem sempre a
  # variavel PREFIX chega ao CMake, entao o caminho padrao do Termux entra
  # explicito) e os prefixos de sistema.
  set(_ort_prefixos ${ONNXRUNTIME_ROOT} $ENV{ONNXRUNTIME_ROOT} $ENV{PREFIX}
      /data/data/com.termux/files/usr /usr /usr/local)
  list(REMOVE_DUPLICATES _ort_prefixos)
  # No Termux o pacote pode ser o Python: a lib fica em
  # $PREFIX/lib/python3.x/site-packages/onnxruntime/capi/ (as vezes so com
  # nome versionado, libonnxruntime.so.1.x) e os headers podem nao vir.
  set(_ort_globs_inc "" )
  set(_ort_globs_lib "")
  foreach(_p IN LISTS _ort_prefixos)
    if(_p)
      file(GLOB _g "${_p}/lib/python*/site-packages/onnxruntime/include"
                   "${_p}/lib/python*/site-packages/onnxruntime/capi")
      list(APPEND _ort_globs_inc ${_g})
      file(GLOB _g "${_p}/lib/python*/site-packages/onnxruntime/capi")
      list(APPEND _ort_globs_lib ${_g})
    endif()
  endforeach()
  find_path(ONNXRUNTIME_INCLUDE_DIR NAMES onnxruntime_cxx_api.h
    HINTS ${_ort_globs_inc}
    PATHS ${_ort_prefixos}
    PATH_SUFFIXES include include/onnxruntime)
  find_library(ONNXRUNTIME_LIB NAMES onnxruntime
    HINTS ${_ort_globs_lib}
    PATHS ${_ort_prefixos}
    PATH_SUFFIXES lib lib64)
  if(NOT ONNXRUNTIME_LIB)
    # So existe a lib versionada (libonnxruntime.so.1.32.0, sem symlink .so):
    # find_library nao casa esse nome, entao procura na mao nos mesmos lugares.
    foreach(_d IN LISTS _ort_globs_lib)
      file(GLOB _cands "${_d}/libonnxruntime.so.*")
      if(_cands)
        list(SORT _cands)
        list(GET _cands -1 ONNXRUNTIME_LIB)
        break()
      endif()
    endforeach()
  endif()
  if(NOT ONNXRUNTIME_INCLUDE_DIR)
    # Reserva: headers oficiais MIT embutidos (third_party/onnxruntime).
    # A biblioteca continua sendo a do sistema; so o header vem daqui.
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include/onnxruntime_cxx_api.h)
      set(ONNXRUNTIME_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include)
      message(STATUS "TTS neural: headers do onnxruntime nao achados no sistema, usando os embutidos (third_party/onnxruntime, MIT)")
    endif()
  endif()
  if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "LUNA_TTS_ONNXRUNTIME=ON nao achou a biblioteca do onnxruntime. Termux: pkg install onnxruntime e confira com: find $PREFIX -name 'libonnxruntime*' 2>/dev/null. PC: baixe o tarball oficial e passe -DONNXRUNTIME_ROOT=<pasta extraida>")
  endif()
  target_include_directories(luna_core PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
  target_compile_definitions(luna_core PUBLIC LUNA_TTS_ONNXRUNTIME)
  target_link_libraries(luna_core PUBLIC ${ONNXRUNTIME_LIB})
  # A lib pode morar fora do caminho padrao do carregador (site-packages):
  # grava o diretorio dela no RPATH pra o binario achar em tempo de execucao.
  get_filename_component(_ort_lib_dir ${ONNXRUNTIME_LIB} DIRECTORY)
  # O SONAME da lib e libonnxruntime.so.1; se no disco ela so existe com
  # nome versionado (libonnxruntime.so.1.32.0), o carregador nao acha pelo
  # SONAME. Cria o link com o nome do SONAME dentro da pasta de build e
  # poe os dois diretorios no RPATH.
  set(_ort_rpath "${_ort_lib_dir}")
  if(NOT EXISTS "${_ort_lib_dir}/libonnxruntime.so.1")
    file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/ort-lib)
    file(CREATE_LINK ${ONNXRUNTIME_LIB} ${CMAKE_BINARY_DIR}/ort-lib/libonnxruntime.so.1 SYMBOLIC)
    list(APPEND _ort_rpath ${CMAKE_BINARY_DIR}/ort-lib)
  endif()
  set(CMAKE_BUILD_RPATH "${_ort_rpath}" CACHE STRING "" FORCE)
  message(STATUS "TTS neural: onnxruntime em ${ONNXRUNTIME_LIB} (headers em ${ONNXRUNTIME_INCLUDE_DIR})")
endif()

add_executable(luna src/main.cpp)
target_link_libraries(luna PRIVATE luna_core)

if(WIN32)
  target_link_libraries(luna_core PUBLIC ws2_32)
endif()

install(TARGETS luna RUNTIME DESTINATION bin)

# Testes unitários (sem modelo, sem rede):
#   cmake -B build -DLUNA_BUILD_TESTS=ON && cmake --build build -j && ./build/luna_testes
option(LUNA_BUILD_TESTS "Compilar os testes unitarios (tests/teste_unidade.cpp)" OFF)
if(LUNA_BUILD_TESTS)
  add_executable(luna_testes tests/teste_unidade.cpp)
  target_link_libraries(luna_testes PRIVATE luna_core)
  # Frentes de audio (harness proprio em cada arquivo; rodar UM de cada vez):
  add_executable(luna_testes_transcricao tests/teste_transcricao.cpp)
  target_link_libraries(luna_testes_transcricao PRIVATE luna_core)
  add_executable(luna_testes_tts tests/teste_tts.cpp)
  target_link_libraries(luna_testes_tts PRIVATE luna_core)
  add_executable(luna_testes_tts_backend tests/teste_tts_backend.cpp)
  target_link_libraries(luna_testes_tts_backend PRIVATE luna_core)
  add_executable(luna_testes_pipeline tests/teste_pipeline.cpp)
  target_link_libraries(luna_testes_pipeline PRIVATE luna_core)
  add_executable(luna_testes_ligacao tests/teste_ligacao.cpp)
  target_link_libraries(luna_testes_ligacao PRIVATE luna_core)
  add_executable(luna_testes_visao_sinal tests/teste_visao_sinal.cpp)
  target_link_libraries(luna_testes_visao_sinal PRIVATE luna_core)
  add_executable(luna_testes_memoria tests/teste_memoria_notas.cpp)
  target_link_libraries(luna_testes_memoria PRIVATE luna_core)
  add_executable(luna_testes_projetor tests/teste_projetor_universal.cpp)
  target_link_libraries(luna_testes_projetor PRIVATE luna_core)
  add_executable(luna_testes_arquiteturas_projetor tests/teste_arquiteturas_projetor.cpp)
  target_link_libraries(luna_testes_arquiteturas_projetor PRIVATE luna_core)
  add_executable(luna_testes_template tests/teste_template_visual.cpp)
  target_link_libraries(luna_testes_template PRIVATE luna_core)
  add_executable(luna_testes_encoder_visual tests/teste_encoder_visual.cpp)
  target_link_libraries(luna_testes_encoder_visual PRIVATE luna_core)
  # Encadeamento do pipeline de ponta a ponta (subprocessos):
  #   python3 tests/testar_pipeline.py build/luna
endif()
