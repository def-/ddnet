Building for DOS
================

The client and the server run on 32-bit DOS with a 486 or newer.
[`other/dos/readme.txt`](/other/dos/readme.txt) is the manual for players.

The cross compiler and all libraries are built by a Docker image.
This takes about 5 minutes on a fast computer and needs 5 GiB of free disk space:

```shell
docker build -t ddnet-dos -f scripts/dos/Dockerfile .
```

Then build the package `DDNet-*-dos.zip` in the folder `build-dos`:

```shell
docker run --rm -v "$PWD:$PWD" -w "$PWD" ddnet-dos sh -c '
	cmake -GNinja -S. -Bbuild-dos -DCMAKE_BUILD_TYPE=Release -DTOOLS=OFF -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/djgpp.toolchain &&
	ninja -C build-dos package_default'
```

Add `-DCLIENT=OFF` to only build the server.

Files have to be copied to DOS with short names.
`package_default` does this for all files, `scripts/dos/longnames.py` for any other folder.

Testing
=======

The easiest way is [DOSBox](https://www.dosbox.com/) with `memsize=63` in its configuration.
Unpack the package and run:

```shell
dosbox -c "mount c ." -c c: -c "cd DDNET" -c DDNET
```

DOSBox does not emulate a network card.
To test the network, install [FreeDOS](https://www.freedos.org/) in QEMU, copy the folder `DDNET` to its hard disk and start it with:

```shell
qemu-system-i386 -cpu pentium2 -m 64 -vga std -drive file=dos.img,format=raw \
	-audiodev sdl,id=sound -device sb16,audiodev=sound,iobase=0x220,irq=5,dma=1,dma16=5 \
	-netdev user,id=network -device rtl8139,netdev=network
```

QEMU does not check segment limits and runs much faster than old computers.
[Bochs](https://bochs.sourceforge.io/) checks the limits.

The unit tests also run on DOS.
Add `-DDOWNLOAD_GTEST=ON` to the CMake options and build the target `testrunner`.

How it works
============

-	The compiler is GCC with [DJGPP](https://www.delorie.com/djgpp/), CWSDPMI is the DOS extender.
	Its object files only support alignments of up to 16 bytes, so larger ones are changed in libstdc++ and SQLite.
-	`scripts/dos/libc` contains additions to the C library of DJGPP:
	-	`threads.c`: POSIX threads.
		They are cooperative because neither DOS nor the BIOS can be interrupted.
		A thread runs until it waits or calls `pthread_checkpoint_np`.
	-	`longnames.c`: Long file names.
		Files are stored with a short name which contains a hash of the long name.
		The file `LONGNAME.TXT` in each folder is only used for listing it.
	-	`malloc.c`: The allocator of Doug Lea, which gives memory back to the DOS extender.
	-	`nanotime.c`: A clock that uses the time stamp counter, or the timer chip on a 486.
	-	`random.c`: `/dev/urandom`.
	-	`math.c`: Functions that are missing in DJGPP or return wrong results.
-	`scripts/dos/libs` contains the build script and the patches for the libraries:
	SDL for graphics, sound and input, Watt-32 for the network, and Mbed TLS for HTTPS.
-	`src/engine/client/backend/software` renders the graphics.
	It can be used on other systems with the CMake option `-DSOFTWARE_RENDERER=ON`.
-	`-DLOW_MEMORY=ON` loads textures, map layers, fonts and sounds when they are used and limits servers to 16 players.
	It can be used on other systems as well.
-	DOS can only run one program, so the client loads the server from the file `server.mod` and runs it as a thread.
	`scripts/dos/module.py` creates this file.
	It contains the addresses of the functions of the client and only works with the client of the same build.
-	There is no Rust for DOS, `src/dos/rust_stubs.cpp` replaces it.
