#!/usr/bin/env python3
"""Prints the header with the DOS code pages for the SDL patch."""

print("static const struct\n{\n\tUint16 id;\n\tUint16 chars[128];\n} codepages[] = {")
for codepage in [437, 737, 775, 850, 852, 855, 857, 858, 860, 861, 862, 863, 865, 866, 869, 1125]:
	chars = bytes(range(128, 256)).decode(f"cp{codepage}", errors="replace")
	print(f"\t{{{codepage}, {{{', '.join(f'0x{ord(c):04x}' for c in chars)}}}}},")
print("};")
