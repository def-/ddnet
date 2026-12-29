#!/usr/bin/env python3
"""
Links object files to a module, which can be loaded by src/dos/process.cpp while a program is running.

A module uses the functions and variables of the program that it does not contain itself. Their addresses
are written to a source file, which has to be part of the program. Exceptions are not supported.
"""

import argparse
import struct
import subprocess
import tempfile
import zlib

LINKER_SCRIPT = """
OUTPUT_FORMAT("coff-go32")
FORCE_COMMON_ALLOCATION
SECTIONS
{
	.text :
	{
		*(.text .text.* .gnu.linkonce.t*)
		*(.const* .ro* .gnu.linkonce.r*)
		_g_ModuleConstructors = .;
		*(SORT(.ctors.*))
		*(.ctors)
		_g_ModuleConstructorsEnd = .;
		_g_ModuleDestructors = .;
		*(SORT(.dtors.*))
		*(.dtors)
		_g_ModuleDestructorsEnd = .;
		*(.data .data.* .gnu.linkonce.d*)
		. = ALIGN(16);
		module_bss = .;
		*(.bss .bss.* .gnu.linkonce.b*)
		*(COMMON)
	}
	/DISCARD/ :
	{
		*(.gcc_exc* .eh_fram* .comment)
	}
}
"""

RELOCATION_ADDRESS = 6
RELOCATION_RELATIVE = 20
MANY_RELOCATIONS = 0x01000000


def read_object(data):
	_, num_sections, _, symbols_offset, num_symbols, optional_size, _ = struct.unpack_from("<HHLLLHH", data)
	if num_sections != 1:
		raise ValueError("The linked object must have one section")
	_, _, _, size, data_offset, relocations_offset, _, num_relocations, _, flags = struct.unpack_from("<8sLLLLLLHHL", data, 20 + optional_size)

	strings_offset = symbols_offset + num_symbols * 18
	symbols = {}
	i = 0
	while i < num_symbols:
		name, value, section, _, _, num_auxiliary = struct.unpack_from("<8sLhHBB", data, symbols_offset + i * 18)
		if name[:4] == b"\0\0\0\0":
			offset = strings_offset + struct.unpack_from("<L", name, 4)[0]
			name = data[offset : data.index(b"\0", offset)]
		symbols[i] = (name.rstrip(b"\0").decode(), value, section)
		i += 1 + num_auxiliary

	if flags & MANY_RELOCATIONS:
		num_relocations = struct.unpack_from("<L", data, relocations_offset)[0] - 1
		relocations_offset += 10
	relocations = [struct.unpack_from("<LLH", data, relocations_offset + j * 10) for j in range(num_relocations)]
	return data[data_offset : data_offset + size], symbols, relocations


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--compiler", required=True)
	parser.add_argument("--output", required=True)
	parser.add_argument("--imports", required=True, help="C++ source file with the addresses of the imports")
	parser.add_argument("inputs", nargs="+", help="object files and options for the linker")
	args = parser.parse_args()

	with tempfile.TemporaryDirectory() as directory:
		with open(f"{directory}/module.ld", "w", encoding="utf-8") as script:
			script.write(LINKER_SCRIPT)
		with open(f"{directory}/inputs", "w", encoding="utf-8") as response:
			response.write("\n".join(args.inputs))
		subprocess.run([args.compiler, "-nostdlib", "-r", "-Wl,--strip-debug,--wrap=__emutls_get_address", f"-Wl,-T,{directory}/module.ld", "-o", f"{directory}/module.o", f"@{directory}/inputs", "-lstdc++", "-lgcc"], check=True)
		with open(f"{directory}/module.o", "rb") as f:
			image, symbols, relocations = read_object(f.read())

	values = {name: value for name, value, section in symbols.values() if section > 0}
	# Transactional memory is not supported, in which case the optional functions for it are null pointers
	relocations = [relocation for relocation in relocations if not symbols[relocation[1]][0].startswith(("__ITM_", "__ZGT"))]
	imports = sorted({symbols[symbol][0] for _, symbol, _ in relocations if symbols[symbol][2] == 0})
	indices = {name: i for i, name in enumerate(imports)}
	unsupported = [name for name in imports if name.startswith(("__Z", "."))]
	if unsupported:
		raise ValueError("Missing in the object files: " + ", ".join(unsupported))

	addresses = []  # get the position of the module added
	imported = []  # get the address of an import added, relative to their own position if the highest bit is set
	for position, symbol, kind in relocations:
		name, _, section = symbols[symbol]
		if kind not in (RELOCATION_ADDRESS, RELOCATION_RELATIVE):
			raise ValueError(f"Unknown relocation {kind}")
		if section == 0:
			imported.append((position, indices[name] | (0x80000000 if kind == RELOCATION_RELATIVE else 0)))
		elif section < 0:
			raise ValueError(f"Absolute symbol {name}")
		elif kind == RELOCATION_ADDRESS:
			addresses.append(position)

	checksum = zlib.crc32("\n".join(imports).encode())
	with open(args.output, "wb") as f:
		f.write(struct.pack("<8L", 0x444F4D44, checksum, values["module_bss"], len(image), len(addresses), len(imported), values["_g_ModuleInfo"], 0))
		f.write(image[: values["module_bss"]])
		f.write(struct.pack(f"<{len(addresses)}L", *addresses))
		f.writelines(struct.pack("<2L", *entry) for entry in imported)

	with open(args.imports, "w", encoding="utf-8") as f:
		f.write('#include <cstdint>\n\nextern "C" {\n')
		# The program also allocates the thread-local variables of the module, which is why the function for it is wrapped above
		f.writelines(f'extern const char Import{i} asm("{name.replace("___wrap_", "_")}");\n' for i, name in enumerate(imports))
		f.write(f"extern const uint32_t g_ModuleImportsChecksum = {checksum}u;\n")
		f.write("extern const char *const g_apModuleImports[] = {\n")
		f.writelines(f"\t&Import{i},\n" for i in range(len(imports)))
		f.write("};\n}\n")


if __name__ == "__main__":
	main()
