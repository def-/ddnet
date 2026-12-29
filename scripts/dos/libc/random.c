#include <libc/stubs.h>

#include <cpuid.h>
#include <go32.h>
#include <pc.h>
#include <stdint.h>
#include <string.h>
#include <sys/fsext.h>
#include <sys/movedata.h>

#include "nanotime.h"

static uint32_t state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

static uint32_t rotate_right(uint32_t value, int bits)
{
	return value >> bits | value << (32 - bits);
}

static void compress(uint32_t result[8], const uint32_t block[16])
{
	static const uint32_t constants[64] = {
		0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
		0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
		0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
		0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
		0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
		0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
		0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
		0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
	uint32_t words[64], v[8];
	int i;
	memcpy(words, block, 64);
	for(i = 16; i < 64; i++)
	{
		const uint32_t s0 = rotate_right(words[i - 15], 7) ^ rotate_right(words[i - 15], 18) ^ (words[i - 15] >> 3);
		const uint32_t s1 = rotate_right(words[i - 2], 17) ^ rotate_right(words[i - 2], 19) ^ (words[i - 2] >> 10);
		words[i] = words[i - 16] + s0 + words[i - 7] + s1;
	}
	memcpy(v, state, 32);
	for(i = 0; i < 64; i++)
	{
		const uint32_t s1 = rotate_right(v[4], 6) ^ rotate_right(v[4], 11) ^ rotate_right(v[4], 25);
		const uint32_t s0 = rotate_right(v[0], 2) ^ rotate_right(v[0], 13) ^ rotate_right(v[0], 22);
		const uint32_t t1 = v[7] + s1 + ((v[4] & v[5]) ^ (~v[4] & v[6])) + constants[i] + words[i];
		const uint32_t t2 = s0 + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
		memmove(v + 1, v, 28);
		v[4] += t1;
		v[0] = t1 + t2;
	}
	for(i = 0; i < 8; i++)
		result[i] = state[i] + v[i];
}

static void collect_entropy(void)
{
	unsigned eax, ebx, ecx, edx;
	uint32_t block[16] = {0};
	int has_tsc = 0, has_rdrand = 0, i;
	if(__get_cpuid(1, &eax, &ebx, &ecx, &edx))
	{
		has_tsc = (edx & 0x10) != 0;
		has_rdrand = (ecx & bit_RDRND) != 0;
	}

	for(i = 0; i < 2048; i++)
	{
		const int refresh = inportb(0x61) & 0x10;
		uint32_t sample = 0;
		while((inportb(0x61) & 0x10) == refresh && sample < 10000)
			sample++;
		if(has_tsc)
			sample += (uint32_t)__builtin_ia32_rdtsc();
		if(has_rdrand)
		{
			uint32_t random;
			__asm__ __volatile__("rdrand %0" : "=r"(random) : : "cc");
			sample ^= random;
		}
		block[i % 16] = rotate_right(block[i % 16], 7) ^ sample;
		if(i % 16 == 15)
			compress(state, block);
	}

	for(i = 0; i < 0x10000; i += 64)
	{
		dosmemget(i, 64, block);
		compress(state, block);
	}
}

static void random_bytes(unsigned char *buffer, size_t size)
{
	static int initialized = 0;
	uint32_t block[16] = {0};
	uint64_t now;
	if(!initialized)
	{
		initialized = 1;
		collect_entropy();
	}
	now = __dos_nanoseconds();
	memcpy(block, &now, sizeof(now));
	compress(state, block);
	block[15] = 1;
	while(size)
	{
		uint32_t output[8];
		const size_t length = size < sizeof(output) ? size : sizeof(output);
		block[0]++;
		compress(output, block);
		memcpy(buffer, output, length);
		buffer += length;
		size -= length;
	}
	block[15] = 2;
	compress(state, block);
}

static int random_device(__FSEXT_Fnumber function, int *result, va_list args)
{
	if(function == __FSEXT_open)
	{
		const char *path = va_arg(args, const char *);
		if(strcmp(path, "/dev/urandom") != 0 && strcmp(path, "/dev/random") != 0)
			return 0;
		*result = __FSEXT_alloc_fd(random_device);
		return 1;
	}
	if(function == __FSEXT_read)
	{
		void *buffer;
		(void)va_arg(args, int);
		buffer = va_arg(args, void *);
		*result = va_arg(args, size_t);
		random_bytes(buffer, *result);
		return 1;
	}
	return 0;
}

void __dos_init_random(void)
{
	__FSEXT_add_open_handler(random_device);
}
