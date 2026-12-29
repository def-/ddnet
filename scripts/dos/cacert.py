#!/usr/bin/env python3
"""Prints the certificates of a PEM file in DER format as C++ string views."""

import base64
import re
import sys

with open(sys.argv[1], encoding="utf-8") as file:
	text = file.read()
for certificate in re.findall("-----BEGIN CERTIFICATE-----(.*?)-----END CERTIFICATE-----", text, re.DOTALL):
	print('"' + "".join(f"\\x{byte:02x}" for byte in base64.b64decode(certificate)) + '"sv,')
