#!/bin/bash
set -e
LIBS=/build/libs
P=$PREFIX/$TARGET

download() {
	curl -fsSL --retry 5 --retry-all-errors "$2" -o "$1.archive"
	echo "$3  $1.archive" | sha256sum -c
	mkdir "$1"
	case $2 in
	*.zip) unzip -qj "$1.archive" -d "$1" ;;
	*) tar xf "$1.archive" -C "$1" --strip-components=1 ;;
	esac
	cd "$1"
}

checkout() {
	git init -q "$1"
	cd "$1"
	git fetch -q --depth 1 "$2" "$3"
	git checkout -q FETCH_HEAD
}

build() {
	cmake -GNinja -Bbuild -DCMAKE_TOOLCHAIN_FILE=$LIBS/djgpp.toolchain -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$P" \
		-DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF "$@"
	ninja -C build install
	cd ..
}

download zlib https://github.com/madler/zlib/archive/refs/tags/v1.4.tar.gz 4331355048e286908260fdbeaa0b8cf75ceaf2907c75855a093a6487c7032aaa
build -DZLIB_BUILD_TESTING=OFF -DZLIB_BUILD_SHARED=OFF

download png https://github.com/pnggroup/libpng/archive/refs/tags/v1.6.59.tar.gz 2540302a1844ad2b2b501977abecfa850f265f97b78f065a712ab4074a89f5b5
build -DPNG_SHARED=OFF -DPNG_TESTS=OFF -DPNG_TOOLS=OFF

download freetype https://github.com/freetype/freetype/archive/refs/tags/VER-2-15-0.tar.gz 87c7f1f8699b91e89f773f7dcfa505b044e1dae67f62a55d4e29c3afdcac4fb8
build -DFT_DISABLE_HARFBUZZ=ON -DFT_DISABLE_BZIP2=ON -DFT_DISABLE_BROTLI=ON -DFT_REQUIRE_PNG=ON -DFT_REQUIRE_ZLIB=ON

download ogg https://github.com/xiph/ogg/archive/refs/tags/v1.3.6.tar.gz 95b643da661155d79db9de2fca55daed3a8d491039829def246aacb3d9201c81
build -DINSTALL_DOCS=OFF

download opus https://github.com/xiph/opus/archive/refs/tags/v1.6.1.tar.gz bf0b97ec7a65890b8db90ef94c4d6c18de12584c3085031953a10986f5917745
build -DOPUS_BUILD_PROGRAMS=OFF -DOPUS_BUILD_TESTING=OFF -DOPUS_STACK_PROTECTOR=OFF

download opusfile https://github.com/xiph/opusfile/archive/refs/tags/v0.12.tar.gz a20a1dff1cdf0719d1e995112915e9966debf1470ee26bb31b2f510ccf00ef40
"$TARGET-gcc" -O2 -Iinclude -I"$P/include/opus" -c src/opusfile.c src/info.c src/stream.c src/internal.c
"$TARGET-ar" rcs "$P/lib/libopusfile.a" opusfile.o info.o stream.o internal.o
cp include/opusfile.h "$P/include/opus/"
cd ..

download wavpack https://github.com/dbry/WavPack/archive/refs/tags/5.9.0.tar.gz 2a53e50aefd8c9f04a0828a0e1ef77b6f4c17b0ef6964ad234ab295f313b7d6d
build -DWAVPACK_BUILD_PROGRAMS=OFF -DWAVPACK_ENABLE_THREADS=OFF -DWAVPACK_ENABLE_ASM=OFF -DWAVPACK_ENABLE_LEGACY=OFF -DWAVPACK_ENABLE_LIBCRYPTO=OFF \
	-DWAVPACK_BUILD_COOLEDIT_PLUGIN=OFF -DWAVPACK_BUILD_WINAMP_PLUGIN=OFF

download sqlite https://www.sqlite.org/2026/sqlite-amalgamation-3550000.zip c3408626159420e3096ff78825648787eb92e3e1250ecbae1ea096cfeb1fd782
sed -i -E 's/aligned\(128\)/aligned(16)/; /^#if SQLITE_THREADSAFE && !defined\(SQLITE_MUTEX_NOOP\)/{n;s/SQLITE_OS_UNIX/SQLITE_OS_UNIX || SQLITE_OS_OTHER/;}' sqlite3.c
"$TARGET-gcc" -O2 -DSQLITE_ENABLE_MULTITHREADED_CHECKS=1 -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION=1 -DSQLITE_OS_OTHER=1 -I. -c sqlite3.c $LIBS/sqlite_vfs.c
"$TARGET-ar" rcs "$P/lib/libsqlite3.a" sqlite3.o sqlite_vfs.o
cp sqlite3.h "$P/include/"
cd ..

checkout sdl https://github.com/libsdl-org/SDL.git d5392244d7c6948fb7a867d46a1bb900315b804b
patch -p1 < $LIBS/sdl.patch
python3 $LIBS/codepages.py > src/video/dos/SDL_doscodepages.h
build -DSDL_SHARED=OFF -DSDL_STATIC=ON -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF -DSDL_INSTALL_DOCS=OFF -DSDL_RENDER=OFF -DSDL_GPU=OFF -DSDL_DISKAUDIO=OFF

checkout watt32 https://github.com/gvanem/Watt-32.git 9dab1c237f5e3b2c3139aaf4248236cb6dec570c
for TOOL in mkmake mkdep bin2c; do
	gcc -O2 -w -o util/linux/$TOOL util/$TOOL.c -lslang
done
sed -i -E '/^  #define USE_(IPV6|GZIP|DYNIP_CLI|ECHO_DISC|DEBUG|BSD_FATAL|LANGUAGE|TFTP|RARP|TCP_MD5|PROFILER|IDNA)$/d' src/config.h
patch -p1 < $LIBS/watt32.patch
cd src
DJGPP_PREFIX=$TARGET sh ./configur.sh djgpp
cp /build/build-gcc/patch/watt32-djgpp-205/djgpp.err ../inc/sys/
cp /build/build-gcc/patch/watt32-djgpp-205/syserr.c build/djgpp/
make -j"$(nproc)" -f djgpp.mak
cd ..
mkdir -p "$P/watt32/lib"
cp -R inc "$P/watt32/"
cp lib/libwatt.a "$P/watt32/lib/"
cd ..

download mbedtls https://github.com/Mbed-TLS/mbedtls/releases/download/mbedtls-3.6.8/mbedtls-3.6.8.tar.bz2 bc54b818e87f49c0b3281dd85d24adaede0e63b4e822e3fbd49c005a38b9595b
patch -p1 < $LIBS/mbedtls.patch
cat $LIBS/mbedtls_config.h >> include/mbedtls/mbedtls_config.h
build -DENABLE_PROGRAMS=OFF -DENABLE_TESTING=OFF -DMBEDTLS_FATAL_WARNINGS=OFF -DCMAKE_C_FLAGS=-U__STRICT_ANSI__

download curl https://github.com/curl/curl/archive/refs/tags/curl-8_24_0.tar.gz 889729e3d720d3d50aecc11a7f28ad9a84d7eb32fa548e78f212640ac47f4932
build -DWATT_ROOT="$P/watt32" -DBUILD_CURL_EXE=OFF -DBUILD_LIBCURL_DOCS=OFF -DBUILD_MISC_DOCS=OFF -DBUILD_EXAMPLES=OFF -DENABLE_CURL_MANUAL=OFF \
	-DCURL_USE_MBEDTLS=ON -DCURL_USE_LIBPSL=OFF -DCURL_USE_LIBSSH2=OFF -DCURL_BROTLI=OFF -DCURL_ZSTD=OFF -DUSE_NGHTTP2=OFF -DUSE_LIBIDN2=OFF \
	-DENABLE_THREADED_RESOLVER=ON -DCURL_DISABLE_SOCKETPAIR=ON -DCURL_CA_BUNDLE=none -DCURL_CA_PATH=none \
	-DCURL_DISABLE_{DICT,FILE,FTP,GOPHER,IMAP,IPFS,LDAP,LDAPS,MQTT,NTLM,POP3,RTSP,SMB,SMTP,TELNET,TFTP,WEBSOCKETS}=ON
