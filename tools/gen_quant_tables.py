#!/usr/bin/env python3
"""Extract the codebooks of the GGUF IQ2_S / IQ3_XXS / IQ3_S / IQ4 weight formats from a llama.cpp
checkout into src/quant_tables.h. These tables are part of the file format definition
(ggml/src/ggml-common.h, MIT licence); nothing else of ggml is used.
usage: tools/gen_quant_tables.py ../llama.cpp src/quant_tables.h"""
import re, sys
src = open(sys.argv[1] + "/ggml/src/ggml-common.h").read()
def table(ty, name):
    m = re.search(r"GGML_TABLE_BEGIN\(\s*%s\s*,\s*%s\s*,\s*(\w+)\s*\)(.*?)GGML_TABLE_END\(\)" % (ty, name), src, re.S)
    if not m: sys.exit("table %s not found" % name)
    return [v.strip() for v in re.sub(r"//.*", "", m.group(2)).replace("\n", " ").split(",") if v.strip()]
out = ["// GGUF weight-format codebooks of IQ3_S, IQ3_XXS and IQ2_S, extracted from ggml-common.h (MIT licence) - do not edit",
       "#pragma once", "#include <cstdint>", "namespace qt {"]
for ty, name, per in (("uint32_t", "iq3s_grid", 8), ("uint8_t", "ksigns_iq2xs", 16), ("uint64_t", "iq2s_grid", 4),
                      ("uint32_t", "iq3xxs_grid", 8)):
    v = table(ty, name)
    out.append("static const %s %s[%d] = {" % (ty, name, len(v)))
    for i in range(0, len(v), per): out.append("    " + ", ".join(v[i:i + per]) + ",")
    out.append("};")
out += ["static const int8_t kvalues_iq4nl[16] = {%s};" % ", ".join(table("int8_t", "kvalues_iq4nl")), "}  // namespace qt"]
open(sys.argv[2], "w").write("\n".join(out) + "\n")
