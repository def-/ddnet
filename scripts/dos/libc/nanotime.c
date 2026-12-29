#include <libc/stubs.h>

#include "nanotime.h"

#include <errno.h>
#include <go32.h>
#include <pc.h>
#include <sys/farptr.h>
#include <time.h>

#define PIT_FREQUENCY 1193182
#define BIOS_TICKS 0x46c
#define BIOS_TICKS_PER_DAY 0x1800b0

enum
{
	CLOCK_UNINITIALIZED,
	CLOCK_PIT,
	CLOCK_TSC,
};

static int clock_source;
static uint64_t clock_start;
static uint32_t clock_multiplier;

static uint64_t rdtsc(void)
{
	uint64_t value;
	__asm__ __volatile__("rdtsc" : "=A"(value));
	return value;
}

static int has_tsc(void)
{
	unsigned before, after, eax, ebx, ecx, edx;
	__asm__ __volatile__(
		"pushfl\n popl %0\n movl %0, %1\n xorl $0x200000, %1\n pushl %1\n popfl\n pushfl\n popl %1\n pushl %0\n popfl\n"
		: "=&r"(before), "=&r"(after));
	if(((before ^ after) & 0x200000) == 0)
		return 0;
	__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0));
	if(eax < 1)
		return 0;
	__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1));
	return (edx & 0x10) != 0;
}

static uint64_t measure_tsc(unsigned short pit_cycles)
{
	uint64_t start, end;
	unsigned long timeout = 10 * 1000 * 1000;
	const unsigned char old = inportb(0x61);
	outportb(0x61, (old & ~2) | 1);
	outportb(0x43, 0xb0);
	outportb(0x42, pit_cycles & 0xff);
	outportb(0x42, pit_cycles >> 8);
	start = rdtsc();
	while((inportb(0x61) & 0x20) == 0 && --timeout)
		;
	end = rdtsc();
	outportb(0x61, old);
	return timeout ? end - start : 0;
}

static uint64_t read_pit(void)
{
	static uint64_t last;
	static uint64_t days;
	static unsigned long last_ticks;
	unsigned long ticks, ticks_after;
	unsigned low, high;
	uint64_t now;

	if(last == 0)
	{
		outportb(0x43, 0x34);
		outportb(0x40, 0);
		outportb(0x40, 0);
	}
	ticks_after = _farpeekl(_dos_ds, BIOS_TICKS);
	do
	{
		ticks = ticks_after;
		outportb(0x43, 0);
		low = inportb(0x40);
		high = inportb(0x40);
		ticks_after = _farpeekl(_dos_ds, BIOS_TICKS);
	} while(ticks != ticks_after);

	if(ticks < last_ticks)
		days += BIOS_TICKS_PER_DAY;
	last_ticks = ticks;
	now = ((days + ticks) << 16) + (0xffff - (((high << 8 | low) - 1) & 0xffff));
	if(now < last)
		now += 0x10000;
	if(now < last)
		now = last;
	last = now;
	return now;
}

static void init_clock(void)
{
	if(has_tsc())
	{
		const unsigned short pit_cycles = PIT_FREQUENCY / 50;
		uint64_t cycles = UINT64_MAX;
		int i;
		for(i = 0; i < 3; i++)
		{
			const uint64_t measured = measure_tsc(pit_cycles);
			if(measured < cycles)
				cycles = measured;
		}
		if(cycles > 100 * 1000)
		{
			clock_multiplier = (uint32_t)((((uint64_t)pit_cycles * 1000000000 / PIT_FREQUENCY) << 24) / cycles);
			clock_start = rdtsc();
			clock_source = CLOCK_TSC;
			return;
		}
	}
	clock_start = read_pit();
	clock_source = CLOCK_PIT;
}

uint64_t __dos_nanoseconds(void)
{
	if(clock_source == CLOCK_TSC)
	{
		const uint64_t cycles = rdtsc() - clock_start;
		const uint64_t low = (uint64_t)(uint32_t)cycles * clock_multiplier;
		const uint64_t high = (cycles >> 32) * clock_multiplier;
		return (high << 8) + (low >> 24);
	}
	if(clock_source == CLOCK_PIT)
	{
		const uint64_t cycles = read_pit() - clock_start;
		return cycles * 838 + ((cycles * 1558) >> 14);
	}
	init_clock();
	return 0;
}

uclock_t uclock(void)
{
	const uint64_t nanoseconds = __dos_nanoseconds();
	return (uclock_t)(nanoseconds / 1000000000 * UCLOCKS_PER_SEC + nanoseconds % 1000000000 * UCLOCKS_PER_SEC / 1000000000);
}

int clock_getres(clockid_t clock, struct timespec *result)
{
	if(clock != CLOCK_REALTIME && clock != CLOCK_MONOTONIC)
	{
		errno = EINVAL;
		return -1;
	}
	if(result)
	{
		result->tv_sec = 0;
		result->tv_nsec = clock_source == CLOCK_PIT ? 1000 : 100;
	}
	return 0;
}

int clock_gettime(clockid_t clock, struct timespec *result)
{
	uint64_t nanoseconds = __dos_nanoseconds();
	if(clock == CLOCK_REALTIME)
	{
		static uint64_t offset;
		if(offset == 0)
		{
			struct timeval now;
			gettimeofday(&now, NULL);
			offset = (uint64_t)now.tv_sec * 1000000000 + (uint64_t)now.tv_usec * 1000 - nanoseconds;
		}
		nanoseconds += offset;
	}
	else if(clock != CLOCK_MONOTONIC)
	{
		errno = EINVAL;
		return -1;
	}
	result->tv_sec = nanoseconds / 1000000000;
	result->tv_nsec = nanoseconds % 1000000000;
	return 0;
}
