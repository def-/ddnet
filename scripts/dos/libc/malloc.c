#include <crt0.h>
#include <dpmi.h>
#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/nearptr.h>
#include <sys/segments.h>
#include <unistd.h>

#define MAX_BLOCKS 512
#define BLOCK_FAILED ((void *)-1)

void malloc_failed_np(void);

static __dpmi_meminfo blocks[MAX_BLOCKS];

static unsigned long block_address(int i)
{
	return blocks[i].address - __djgpp_base_address;
}

static int free_block(void *address, size_t size)
{
	unsigned long begin = (unsigned long)address, end = begin + size;
	size_t found = 0;
	int i, success = 1;
	for(i = 0; i < MAX_BLOCKS; i++)
	{
		if(blocks[i].size != 0 && block_address(i) >= begin && block_address(i) + blocks[i].size <= end)
			found += blocks[i].size;
	}
	if(found != size)
		return -1;
	for(i = 0; i < MAX_BLOCKS; i++)
	{
		if(blocks[i].size != 0 && block_address(i) >= begin && block_address(i) + blocks[i].size <= end)
		{
			blocks[i].size = 0;
			success &= __dpmi_free_memory(blocks[i].handle) == 0;
		}
	}
	return success ? 0 : -1;
}

static void *allocate_blocks(size_t size, size_t max_size)
{
	unsigned long begin = 0;
	size_t allocated = 0;
	while(allocated < size)
	{
		int i;
		for(i = 0; i < MAX_BLOCKS && blocks[i].size != 0; i++)
		{
		}
		if(i == MAX_BLOCKS)
			break;
		blocks[i].size = size - allocated < max_size ? size - allocated : max_size;
		if(__dpmi_allocate_memory(&blocks[i]) != 0)
		{
			blocks[i].size = 0;
			break;
		}
		if(allocated == 0)
		{
			begin = block_address(i);
		}
		else if(block_address(i) != begin + allocated)
		{
			__dpmi_free_memory(blocks[i].handle);
			blocks[i].size = 0;
			break;
		}
		allocated += blocks[i].size;
	}
	if(allocated == size)
		return (void *)begin;
	if(allocated > 0)
		free_block((void *)begin, allocated);
	return BLOCK_FAILED;
}

static void *allocate_block(size_t size)
{
	void *address;
	if(!(_crt0_startup_flags & _CRT0_FLAG_NEARPTR))
		return BLOCK_FAILED;
	address = allocate_blocks(size, 4096 * 1023);
	if(address == BLOCK_FAILED)
		address = allocate_blocks(size, size);
	return address;
}

static void *extend_heap(ptrdiff_t size)
{
	void *address = sbrk(size);
	if(_crt0_startup_flags & _CRT0_FLAG_NEARPTR)
		__dpmi_set_segment_limit(_my_cs(), 0xffffffff);
	return address;
}

#define ABORT_ON_ASSERT_FAILURE 0
#define HAVE_MMAP 1
#define HAVE_MREMAP 0
#define LACKS_SCHED_H
#define LACKS_SYS_MMAN_H
#define LACKS_SYS_PARAM_H
#define MALLOC_FAILURE_ACTION malloc_failed_np(), errno = ENOMEM;
#define MMAP_CLEARS 0
#define MORECORE extend_heap
#define MORECORE_CANNOT_TRIM
#define NO_MALLOC_STATS 1
#define malloc_getpagesize 4096

#define MMAP(size) allocate_block(size)
#define DIRECT_MMAP(size) allocate_block(size)
#define MUNMAP(address, size) free_block(address, size)

#include "dlmalloc.c"
