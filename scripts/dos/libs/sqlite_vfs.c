#include "sqlite3.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif

typedef struct dos_file dos_file;

typedef struct shared_file
{
	struct shared_file *next;
	int fd;
	int read_only;
	int num_files;
	int num_shared;
	dos_file *writer;
	int num_shm_files;
	int num_shm_regions;
	void **shm_regions;
	int shm_shared[SQLITE_SHM_NLOCK];
	char path[1];
} shared_file;

struct dos_file
{
	sqlite3_file base;
	int lock;
	int uses_shm;
	int delete_on_close;
	shared_file *shared;
};

static shared_file *shared_files;

static sqlite3_mutex *vfs_mutex(void)
{
	return sqlite3_mutex_alloc(SQLITE_MUTEX_STATIC_VFS1);
}

static int dos_close(sqlite3_file *base)
{
	dos_file *file = (dos_file *)base;
	sqlite3_mutex_enter(vfs_mutex());
	if(--file->shared->num_files == 0)
	{
		shared_file **link = &shared_files;
		while(*link != file->shared)
			link = &(*link)->next;
		*link = file->shared->next;
		close(file->shared->fd);
		if(file->delete_on_close)
			unlink(file->shared->path);
		sqlite3_free(file->shared);
	}
	sqlite3_mutex_leave(vfs_mutex());
	return SQLITE_OK;
}

static int seek(dos_file *file, sqlite3_int64 offset)
{
	return offset <= INT_MAX && lseek(file->shared->fd, (off_t)offset, SEEK_SET) >= 0;
}

static int read_file(dos_file *file, char *buffer, int amount, sqlite3_int64 offset)
{
	if(!seek(file, offset))
		return SQLITE_IOERR_READ;
	while(amount > 0)
	{
		const int num_read = read(file->shared->fd, buffer, amount);
		if(num_read < 0)
			return SQLITE_IOERR_READ;
		if(num_read == 0)
		{
			memset(buffer, 0, amount);
			return SQLITE_IOERR_SHORT_READ;
		}
		buffer += num_read;
		amount -= num_read;
	}
	return SQLITE_OK;
}

static int write_file(dos_file *file, const char *buffer, int amount, sqlite3_int64 offset)
{
	static const char zeros[512];
	off_t size = lseek(file->shared->fd, 0, SEEK_END);
	while(size >= 0 && size < offset)
	{
		const int length = offset - size < (int)sizeof(zeros) ? (int)(offset - size) : (int)sizeof(zeros);
		if(write(file->shared->fd, zeros, length) != length)
			return SQLITE_FULL;
		size += length;
	}
	if(!seek(file, offset))
		return SQLITE_IOERR_WRITE;
	return write(file->shared->fd, buffer, amount) == amount ? SQLITE_OK : SQLITE_FULL;
}

static int dos_read(sqlite3_file *base, void *buffer, int amount, sqlite3_int64 offset)
{
	int result;
	sqlite3_mutex_enter(vfs_mutex());
	result = read_file((dos_file *)base, buffer, amount, offset);
	sqlite3_mutex_leave(vfs_mutex());
	return result;
}

static int dos_write(sqlite3_file *base, const void *buffer, int amount, sqlite3_int64 offset)
{
	int result;
	sqlite3_mutex_enter(vfs_mutex());
	result = write_file((dos_file *)base, buffer, amount, offset);
	sqlite3_mutex_leave(vfs_mutex());
	return result;
}

static int dos_file_size(sqlite3_file *base, sqlite3_int64 *size)
{
	sqlite3_mutex_enter(vfs_mutex());
	*size = lseek(((dos_file *)base)->shared->fd, 0, SEEK_END);
	sqlite3_mutex_leave(vfs_mutex());
	return *size >= 0 ? SQLITE_OK : SQLITE_IOERR_FSTAT;
}

static int dos_truncate(sqlite3_file *base, sqlite3_int64 size)
{
	return ftruncate(((dos_file *)base)->shared->fd, (off_t)size) == 0 ? SQLITE_OK : SQLITE_IOERR_TRUNCATE;
}

static int dos_sync(sqlite3_file *base, int flags)
{
	(void)flags;
	return fsync(((dos_file *)base)->shared->fd) == 0 ? SQLITE_OK : SQLITE_IOERR_FSYNC;
}

static int dos_lock(sqlite3_file *base, int lock)
{
	dos_file *file = (dos_file *)base;
	shared_file *shared = file->shared;
	int result = SQLITE_OK;
	if(file->lock >= lock)
		return SQLITE_OK;
	sqlite3_mutex_enter(vfs_mutex());
	if(shared->writer && shared->writer != file && (lock > SQLITE_LOCK_SHARED || shared->writer->lock >= SQLITE_LOCK_PENDING))
		result = SQLITE_BUSY;
	else if(lock == SQLITE_LOCK_SHARED)
	{
		shared->num_shared++;
		file->lock = lock;
	}
	else
	{
		shared->writer = file;
		if(lock == SQLITE_LOCK_EXCLUSIVE && shared->num_shared > 1)
		{
			lock = SQLITE_LOCK_PENDING;
			result = SQLITE_BUSY;
		}
		file->lock = lock;
	}
	sqlite3_mutex_leave(vfs_mutex());
	return result;
}

static int dos_unlock(sqlite3_file *base, int lock)
{
	dos_file *file = (dos_file *)base;
	if(file->lock <= lock)
		return SQLITE_OK;
	sqlite3_mutex_enter(vfs_mutex());
	if(file->shared->writer == file)
		file->shared->writer = NULL;
	if(lock == SQLITE_LOCK_NONE)
		file->shared->num_shared--;
	file->lock = lock;
	sqlite3_mutex_leave(vfs_mutex());
	return SQLITE_OK;
}

static int dos_check_reserved_lock(sqlite3_file *base, int *result)
{
	*result = ((dos_file *)base)->shared->writer != NULL;
	return SQLITE_OK;
}

static int dos_file_control(sqlite3_file *base, int operation, void *argument)
{
	if(operation != SQLITE_FCNTL_LOCKSTATE)
		return SQLITE_NOTFOUND;
	*(int *)argument = ((dos_file *)base)->lock;
	return SQLITE_OK;
}

static int dos_sector_size(sqlite3_file *base)
{
	(void)base;
	return 512;
}

static int dos_device_characteristics(sqlite3_file *base)
{
	(void)base;
	return 0;
}

static int dos_shm_map(sqlite3_file *base, int region, int region_size, int extend, void volatile **result)
{
	dos_file *file = (dos_file *)base;
	shared_file *shared = file->shared;
	int error = SQLITE_OK;
	sqlite3_mutex_enter(vfs_mutex());
	if(!file->uses_shm)
	{
		file->uses_shm = 1;
		shared->num_shm_files++;
	}
	while(extend && error == SQLITE_OK && shared->num_shm_regions <= region)
	{
		void **regions = sqlite3_realloc(shared->shm_regions, (shared->num_shm_regions + 1) * sizeof(void *));
		if(regions)
		{
			shared->shm_regions = regions;
			regions[shared->num_shm_regions] = sqlite3_malloc(region_size);
		}
		if(!regions || !regions[shared->num_shm_regions])
			error = SQLITE_NOMEM;
		else
			memset(regions[shared->num_shm_regions++], 0, region_size);
	}
	*result = shared->num_shm_regions > region ? shared->shm_regions[region] : NULL;
	sqlite3_mutex_leave(vfs_mutex());
	return error;
}

static int dos_shm_lock(sqlite3_file *base, int offset, int count, int flags)
{
	int *shared = ((dos_file *)base)->shared->shm_shared;
	int result = SQLITE_OK;
	int i;
	sqlite3_mutex_enter(vfs_mutex());
	for(i = offset; i < offset + count && (flags & SQLITE_SHM_LOCK); i++)
	{
		if(shared[i] < 0 || (shared[i] > 0 && (flags & SQLITE_SHM_EXCLUSIVE)))
			result = SQLITE_BUSY;
	}
	for(i = offset; i < offset + count && result == SQLITE_OK; i++)
	{
		if(flags & SQLITE_SHM_EXCLUSIVE)
			shared[i] = flags & SQLITE_SHM_LOCK ? -1 : 0;
		else
			shared[i] += flags & SQLITE_SHM_LOCK ? 1 : -1;
	}
	sqlite3_mutex_leave(vfs_mutex());
	return result;
}

static void dos_shm_barrier(sqlite3_file *base)
{
	(void)base;
	sqlite3_mutex_enter(vfs_mutex());
	sqlite3_mutex_leave(vfs_mutex());
}

static int dos_shm_unmap(sqlite3_file *base, int delete_shm)
{
	dos_file *file = (dos_file *)base;
	(void)delete_shm;
	if(!file->uses_shm)
		return SQLITE_OK;
	sqlite3_mutex_enter(vfs_mutex());
	file->uses_shm = 0;
	if(--file->shared->num_shm_files == 0)
	{
		while(file->shared->num_shm_regions > 0)
			sqlite3_free(file->shared->shm_regions[--file->shared->num_shm_regions]);
		sqlite3_free(file->shared->shm_regions);
		file->shared->shm_regions = NULL;
	}
	sqlite3_mutex_leave(vfs_mutex());
	return SQLITE_OK;
}

static const sqlite3_io_methods io_methods = {
	2,
	dos_close,
	dos_read,
	dos_write,
	dos_truncate,
	dos_sync,
	dos_file_size,
	dos_lock,
	dos_unlock,
	dos_check_reserved_lock,
	dos_file_control,
	dos_sector_size,
	dos_device_characteristics,
	dos_shm_map,
	dos_shm_lock,
	dos_shm_barrier,
	dos_shm_unmap,
	0,
	0,
};

static shared_file *open_shared(const char *path, int flags)
{
	shared_file *shared;
	int open_flags = O_BINARY;
	for(shared = shared_files; shared; shared = shared->next)
	{
		if(sqlite3_stricmp(shared->path, path) == 0)
			return flags & SQLITE_OPEN_EXCLUSIVE ? NULL : shared;
	}
	shared = sqlite3_malloc(sizeof(*shared) + strlen(path));
	if(!shared)
		return NULL;
	memset(shared, 0, sizeof(*shared));
	strcpy(shared->path, path);
	if(flags & SQLITE_OPEN_CREATE)
		open_flags |= O_CREAT;
	if(flags & SQLITE_OPEN_EXCLUSIVE)
		open_flags |= O_EXCL;
	shared->fd = open(path, open_flags | O_RDWR, 0666);
	if(shared->fd < 0 && errno == EACCES)
	{
		shared->fd = open(path, O_BINARY | O_RDONLY);
		shared->read_only = 1;
	}
	if(shared->fd < 0)
	{
		sqlite3_free(shared);
		return NULL;
	}
	shared->next = shared_files;
	shared_files = shared;
	return shared;
}

static int dos_open(sqlite3_vfs *vfs, const char *path, sqlite3_file *base, int flags, int *out_flags)
{
	dos_file *file = (dos_file *)base;
	char temporary_path[32];
	(void)vfs;
	memset(file, 0, sizeof(*file));
	if(!path)
	{
		static unsigned counter;
		do
			sqlite3_snprintf(sizeof(temporary_path), temporary_path, "sq%06x.tmp", ++counter & 0xffffff);
		while(access(temporary_path, F_OK) == 0);
		path = temporary_path;
	}
	sqlite3_mutex_enter(vfs_mutex());
	file->shared = open_shared(path, flags);
	if(file->shared)
		file->shared->num_files++;
	sqlite3_mutex_leave(vfs_mutex());
	if(!file->shared)
		return SQLITE_CANTOPEN;
	if(file->shared->read_only)
		flags = (flags & ~(SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE)) | SQLITE_OPEN_READONLY;
	file->delete_on_close = (flags & SQLITE_OPEN_DELETEONCLOSE) != 0;
	if(out_flags)
		*out_flags = flags;
	file->base.pMethods = &io_methods;
	return SQLITE_OK;
}

static int dos_delete(sqlite3_vfs *vfs, const char *path, int sync_directory)
{
	(void)vfs;
	(void)sync_directory;
	if(unlink(path) == 0)
		return SQLITE_OK;
	return errno == ENOENT ? SQLITE_IOERR_DELETE_NOENT : SQLITE_IOERR_DELETE;
}

static int dos_access(sqlite3_vfs *vfs, const char *path, int flags, int *result)
{
	struct stat info;
	(void)vfs;
	if(flags == SQLITE_ACCESS_EXISTS)
		*result = stat(path, &info) == 0 && (!S_ISREG(info.st_mode) || info.st_size > 0);
	else
		*result = access(path, W_OK | R_OK) == 0;
	return SQLITE_OK;
}

static int dos_full_pathname(sqlite3_vfs *vfs, const char *path, int size, char *result)
{
	char directory[PATH_MAX];
	(void)vfs;
	if(path[0] == '/' || path[0] == '\\' || path[1] == ':')
		directory[0] = '\0';
	else if(!getcwd(directory, sizeof(directory)))
		return SQLITE_CANTOPEN;
	sqlite3_snprintf(size, result, "%s%s%s", directory, directory[0] ? "/" : "", path);
	return strlen(directory) + strlen(path) + 2 > (size_t)size ? SQLITE_CANTOPEN : SQLITE_OK;
}

static int dos_randomness(sqlite3_vfs *vfs, int size, char *result)
{
	int num_read = 0;
	const int fd = open("/dev/urandom", O_RDONLY);
	(void)vfs;
	if(fd >= 0)
	{
		num_read = read(fd, result, size);
		close(fd);
	}
	return num_read;
}

static int dos_sleep(sqlite3_vfs *vfs, int microseconds)
{
	(void)vfs;
	usleep(microseconds);
	return microseconds;
}

static int dos_current_time_int64(sqlite3_vfs *vfs, sqlite3_int64 *result)
{
	struct timeval now;
	(void)vfs;
	gettimeofday(&now, NULL);
	*result = (sqlite3_int64)now.tv_sec * 1000 + now.tv_usec / 1000 + 210866760000000LL;
	return SQLITE_OK;
}

static int dos_current_time(sqlite3_vfs *vfs, double *result)
{
	sqlite3_int64 milliseconds;
	dos_current_time_int64(vfs, &milliseconds);
	*result = milliseconds / 86400000.0;
	return SQLITE_OK;
}

static int dos_get_last_error(sqlite3_vfs *vfs, int size, char *buffer)
{
	(void)vfs;
	(void)size;
	(void)buffer;
	return errno;
}

int sqlite3_os_init(void)
{
	static sqlite3_vfs vfs = {
		2,
		sizeof(dos_file),
		PATH_MAX,
		NULL,
		"dos",
		NULL,
		dos_open,
		dos_delete,
		dos_access,
		dos_full_pathname,
		NULL,
		NULL,
		NULL,
		NULL,
		dos_randomness,
		dos_sleep,
		dos_current_time,
		dos_get_last_error,
		dos_current_time_int64,
	};
	return sqlite3_vfs_register(&vfs, 1);
}

int sqlite3_os_end(void)
{
	return SQLITE_OK;
}
