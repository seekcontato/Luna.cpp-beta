# Converte um .spv em header C com o array de uint32_t (para embutir o
# shader no binário, sem precisar do arquivo .spv em tempo de execução).
# Uso: cmake -DSPV=<arquivo.spv> -DOUT=<saida.h> -DVAR=<nome-do-array> -P spv_to_header.cmake
if(NOT DEFINED SPV OR NOT DEFINED OUT OR NOT DEFINED VAR)
  message(FATAL_ERROR "spv_to_header.cmake precisa de -DSPV= -DOUT= -DVAR=")
endif()
file(READ "${SPV}" SPV_HEX HEX)
string(LENGTH "${SPV_HEX}" HEX_LEN)
if(NOT HEX_LEN GREATER 0)
  message(FATAL_ERROR "spv vazio: ${SPV}")
endif()
# HEX_LEN é par (2 por byte) e o tamanho em bytes é múltiplo de 4 (SPIR-V).
math(EXPR NBYTES "${HEX_LEN} / 2")
math(EXPR NWORDS "${NBYTES} / 4")
set(BODY "")
set(I 0)
while(I LESS NWORDS)
  math(EXPR OFF "${I} * 8")
  string(SUBSTRING "${SPV_HEX}" ${OFF} 8 WORD_HEX)
  # O .spv é little-endian; o array uint32_t precisa do valor com os
  # bytes na ordem do arquivo: 0xAABBCCDD no hex vira 0xDDCCBBAA.
  string(SUBSTRING "${WORD_HEX}" 0 2 B0)
  string(SUBSTRING "${WORD_HEX}" 2 2 B1)
  string(SUBSTRING "${WORD_HEX}" 4 2 B2)
  string(SUBSTRING "${WORD_HEX}" 6 2 B3)
  set(BODY "${BODY}0x${B3}${B2}${B1}${B0}u,")
  math(EXPR COL "${I} % 8")
  if(COL EQUAL 7)
    set(BODY "${BODY}\n")
  else()
    set(BODY "${BODY} ")
  endif()
  math(EXPR I "${I} + 1")
endwhile()
file(WRITE "${OUT}"
  "// Gerado no build a partir de ${SPV} — nao edite.\n"
  "#pragma once\n"
  "#include <cstddef>\n"
  "#include <cstdint>\n"
  "static const uint32_t ${VAR}[] = {\n${BODY}};\n"
  "static const size_t ${VAR}Size = sizeof(${VAR}) / sizeof(uint32_t);\n")
message(STATUS "spv_to_header: ${SPV} -> ${OUT} (${NWORDS} words)")
