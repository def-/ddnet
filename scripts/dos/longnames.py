#!/usr/bin/env python3
"""Copies files and folders with the short names used by libc/longnames.c, so they can be put on a FAT file system."""

import argparse
import os
import re
import shutil

DEVICES = {"AUX", "CON", "NUL", "PRN", "COM1", "COM2", "COM3", "COM4", "LPT1", "LPT2", "LPT3"}
DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def shorten(name):
	match = re.fullmatch(r"([\w!#$%&'()\-@^`{}~]{1,8})(\.[\w!#$%&'()\-@^`{}~]{1,3})?", name, re.ASCII)
	if match and not (match[2] and match[1].upper() in DEVICES):
		return name.upper()
	dot = name.rfind(".")
	if dot <= 0:
		dot = len(name)
	value = 2166136261
	for byte in name.encode():
		value = ((value ^ (byte + 32 if 65 <= byte <= 90 else byte)) * 16777619) % 2**32
	digits = ""
	for _ in range(5):
		digits += DIGITS[value % 36]
		value //= 36
	base = re.sub(r"[^A-Za-z0-9]", "", name[:dot])[:3]
	extension = re.sub(r"[^A-Za-z0-9]", "", name.encode()[len(name[:dot].encode()) :][1:4].decode(errors="ignore"))
	return (base + digits + ("." if dot < len(name) else "") + extension).upper()


def copy_folder(source, destination):
	os.makedirs(destination, exist_ok=True)
	lines = []
	names = {}
	for name in sorted(os.listdir(source)):
		if name == ".DS_Store":
			continue
		short_name = shorten(name)
		if short_name in names:
			raise ValueError(f"'{name}' and '{names[short_name]}' in '{source}' have the same short name {short_name}")
		names[short_name] = name
		if name.lower() != short_name.lower() or name != name.lower():
			lines.append(f"{short_name} {name}\r\n")
		if os.path.isdir(os.path.join(source, name)):
			copy_folder(os.path.join(source, name), os.path.join(destination, short_name))
		else:
			shutil.copy(os.path.join(source, name), os.path.join(destination, short_name))
	if lines:
		with open(os.path.join(destination, "LONGNAME.TXT"), "w", encoding="utf-8", newline="") as index:
			index.writelines(lines)


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("source")
	parser.add_argument("destination")
	args = parser.parse_args()
	copy_folder(args.source, args.destination)
