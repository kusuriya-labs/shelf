file(READ "${INPUT}" image HEX)
string(REGEX REPLACE "(..)" "0x\\1," bytes "${image}")
file(WRITE "${OUTPUT}"
    "alignas(64) static constexpr unsigned char ${SYMBOL}[] = {${bytes}};\n"
    "static constexpr unsigned int ${SYMBOL}_len = sizeof(${SYMBOL});\n")
