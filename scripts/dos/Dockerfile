FROM debian:trixie

RUN apt-get update && apt-get install -y --no-install-recommends \
	bison build-essential ca-certificates cmake curl file flex git libgmp-dev libisl-dev libmpc-dev libmpfr-dev \
	libslang2-dev nasm ninja-build pkgconf python3 texinfo unzip xz-utils zlib1g-dev \
	&& rm -rf /var/lib/apt/lists/*

ENV TARGET=i586-pc-msdosdjgpp PREFIX=/opt/djgpp
ENV PATH=$PREFIX/bin:$PATH
WORKDIR /build

RUN curl -fsSLO --retry 5 --retry-all-errors https://ftp.gnu.org/gnu/binutils/binutils-2.45.tar.xz \
	&& curl -fsSLO --retry 5 --retry-all-errors https://ftp.gnu.org/gnu/gcc/gcc-14.2.0/gcc-14.2.0.tar.xz \
	&& curl -fsSLO --retry 5 --retry-all-errors https://ftp.fu-berlin.de/pc/languages/djgpp/current/v2/djcrx205.zip \
	&& curl -fsSLO --retry 5 --retry-all-errors https://ftp.fu-berlin.de/pc/languages/djgpp/current/v2/djlsr205.zip \
	&& curl -fsSLO --retry 5 --retry-all-errors https://ftp.fu-berlin.de/pc/languages/djgpp/current/v2misc/csdpmi7b.zip \
	&& curl -fsSLO --retry 5 --retry-all-errors https://gee.cs.oswego.edu/pub/misc/malloc.c \
	&& printf '%s\n' \
		'c50c0e7f9cb188980e2cc97e4537626b1672441815587f1eab69d2a1bfbef5d2  binutils-2.45.tar.xz' \
		'a7b39bc69cbf9e25826c5a60ab26477001f7c08d85cec04bc0e29cabed6f3cc9  gcc-14.2.0.tar.xz' \
		'22274ed8d5ee57cf7ccf161f5e1684fd1c0192068724a7d34e1bde168041ca60  djcrx205.zip' \
		'80690b6e44ff8bc6c6081fca1f4faeba1591c4490b76ef0ec8b35847baa5deea  djlsr205.zip' \
		'deacda0488e1cdd7c4a9f32fab45662b34c0ed6b2d7d4d13bc07041b62004a8c  csdpmi7b.zip' \
		'be7be56b40b4b31417e74e77687f9b96127ea6cae534cf236aee40a4c739508d  malloc.c' \
		| sha256sum -c \
	&& git init -q build-gcc && cd build-gcc \
	&& git fetch -q --depth 1 https://github.com/jwt27/build-gcc.git 9a41eab58311b0e5459757f2f0a98d2733e37a26 \
	&& git checkout -q FETCH_HEAD

RUN tar xf binutils-2.45.tar.xz && cd binutils-2.45 \
	&& cat ../build-gcc/patch/binutils-2.45/*.patch | patch -p1 \
	&& mkdir build && cd build \
	&& ../configure --target=$TARGET --prefix=$PREFIX --disable-nls --disable-werror --disable-gdb --disable-gprofng \
	&& make -j$(nproc) MAKEINFO=true && make install-strip MAKEINFO=true \
	&& cd /build && rm -rf binutils-2.45

RUN mkdir djgpp && cd djgpp && unzip -q ../djlsr205.zip && unzip -qo ../djcrx205.zip \
	&& mkdir -p $PREFIX/$TARGET/sys-include $PREFIX/$TARGET/lib \
	&& cp -R include/. $PREFIX/$TARGET/sys-include/ \
	&& cp lib/* $PREFIX/$TARGET/lib/ \
	&& gcc -O2 -w -std=gnu89 -o $PREFIX/$TARGET/bin/stubify src/stub/stubify.c \
	&& gcc -O2 -w -std=gnu89 -o $PREFIX/bin/$TARGET-stubedit src/stub/stubedit.c \
	&& unzip -qj ../csdpmi7b.zip bin/CWSDPMI.EXE -d $PREFIX/$TARGET/bin

RUN tar xf gcc-14.2.0.tar.xz && cd gcc-14.2.0 \
	&& cat ../build-gcc/patch/djgpp-gcc-14.2.0/*.patch | patch -p1 \
	&& sed -i 's/^#ifdef __MINGW32__$/#if defined(__MINGW32__) || defined(__DJGPP__)/' libgcc/gthr.h \
	&& grep -q __DJGPP__ libgcc/gthr.h \
	&& mkdir build && cd build \
	&& ../configure --target=$TARGET --prefix=$PREFIX --with-native-system-header-dir=$PREFIX/$TARGET/sys-include \
		--with-arch=i486 --with-tune=pentium --enable-languages=c,c++ --enable-threads=posix --enable-libstdcxx-time=yes \
		--enable-checking=release --with-system-zlib --disable-nls --disable-libssp --disable-libquadmath \
		--disable-libstdcxx-pch --disable-libstdcxx-filesystem-ts --disable-plugin \
	&& make -j$(nproc) MAKEINFO=true all-gcc && make MAKEINFO=true install-strip-gcc

COPY scripts/dos/libc libc
RUN cd $PREFIX/$TARGET/sys-include \
	&& sed -i 's/\r$//' errno.h math.h time.h unistd.h wchar.h \
	&& patch -p1 < /build/libc/headers.patch \
	&& cp /build/libc/include/* . \
	&& rm $PREFIX/lib/gcc/$TARGET/14.2.0/include-fixed/math.h /build/gcc-14.2.0/build/gcc/include-fixed/math.h

RUN cd djgpp && sed -i 's/\r$//' src/libc/ansi/time/ctime.c src/libc/compat/ioctl/ioctl.c \
		src/libc/go32/dpmiexcp.c src/libc/go32/exceptn.S src/libc/posix/dirent/readdir.c src/libc/posix/fcntl/fcntl.c \
	&& patch -p1 < ../libc/sources.patch \
	&& cd ../libc && cp ../malloc.c dlmalloc.c \
	&& $TARGET-gcc -O2 -Wall -Wextra -c atomic.c longnames.c malloc_failed.c math.c nanotime.c random.c strerror.c threads.c \
	&& $TARGET-gcc -O2 -fno-builtin -c malloc.c \
	&& $TARGET-gcc -O2 -c ../djgpp/src/libc/ansi/time/ctime.c ../djgpp/src/libc/compat/ioctl/ioctl.c \
		../djgpp/src/libc/go32/dpmiexcp.c ../djgpp/src/libc/go32/exceptn.S ../djgpp/src/libc/posix/dirent/readdir.c \
		../djgpp/src/libc/posix/fcntl/fcntl.c \
	&& cd $PREFIX/$TARGET/lib \
	&& $TARGET-ar d libm.a llrint.o lrint.o s_ceil.o s_floor.o s_rint.o \
	&& $TARGET-ar d libc.a \
		_creat.o _creat_n.o _rename.o calloc.o ceil.o delay.o findfirs.o findnext.o floor.o llrint.o lrint.o mkdir.o \
		nmalldbg.o nmalloc.o odflags.o putpath.o rmdir.o sdirlink.o sleep.o strerror.o uclock.o unlink.o usleep.o \
		xsymlink.o \
	&& $TARGET-ar rs libc.a /build/libc/*.o

RUN sed -i 's/_S_align = 64/_S_align = 16/' gcc-14.2.0/libstdc++-v3/include/bits/atomic_wait.h \
	&& cd gcc-14.2.0/build && make -j$(nproc) MAKEINFO=true all-target-libgcc all-target-libstdc++-v3 \
	&& make MAKEINFO=true install-strip-target-libgcc install-strip-target-libstdc++-v3 \
	&& cd /build && rm -rf djgpp gcc-14.2.0 libc *.c *.tar.xz *.zip

COPY cmake/toolchains/djgpp.toolchain scripts/dos/libs libs/
RUN bash libs/build.sh && rm -rf /build/*
