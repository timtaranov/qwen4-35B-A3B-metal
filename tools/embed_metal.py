#!/usr/bin/env python3
"""Embed a Metal source file into a C header as a byte array.
usage: embed_metal.py SOURCE.metal OUT.h [ARRAY_NAME]"""
import sys
src = open(sys.argv[1], 'rb').read()
name = sys.argv[3] if len(sys.argv) > 3 else "kernels_metal_src"
with open(sys.argv[2], 'w') as f:
    f.write("// generated from %s - do not edit\n" % sys.argv[1])
    f.write("static const unsigned char %s[] = {\n" % name)
    for i in range(0, len(src), 24):
        f.write(",".join(str(b) for b in src[i:i+24]) + ",\n")
    f.write("0};\nstatic const unsigned long %s_len = %d;\n" % (name, len(src)))
