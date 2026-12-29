#include <libc/stubs.h>

#include <crt0.h>
#include <dir.h>
#include <dirent.h>
#include <dos.h>
#include <dpmi.h>
#include <errno.h>
#include <fcntl.h>
#include <go32.h>
#include <io.h>
#include <libc/dosio.h>
#include <libc/fd_props.h>
#include <libc/symlink.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/movedata.h>
#include <sys/stat.h>
#include <unistd.h>

#define INDEX_NAME "longname.txt"
#define SHORT_NAME_SIZE 13
#define LONG_NAME_SIZE 256
#define MAX_SHORT_PATH 128
#define REAL_MODE_STACK_SIZE 4096
#define MAX_HANDLES 255

enum
{
	NAME_LONG,
	NAME_MIXED_CASE,
	NAME_SHORT,
};

struct directory
{
	struct directory *next;
	char *text;
	unsigned text_size;
	unsigned *slots;
	unsigned num_slots;
	unsigned num_names;
	char path[1];
};

static struct directory *directories;

void __dos_init_random(void);

static void init_real_mode_stack(void)
{
	int selector;
	const int segment = __dpmi_allocate_dos_memory(REAL_MODE_STACK_SIZE / 16, &selector);
	if(segment != -1)
	{
		__dpmi_int_ss = segment;
		__dpmi_int_sp = REAL_MODE_STACK_SIZE;
	}
}

static void __attribute__((constructor)) init_longnames(void)
{
	init_real_mode_stack();
	__dos_init_random();
	_crt0_startup_flags |= _CRT0_FLAG_NO_LFN;
	_djstat_flags |= _STAT_INODE | _STAT_EXEC_EXT | _STAT_EXEC_MAGIC | _STAT_DIRSIZE | _STAT_ROOT_TIME;
}

int __opendir_flags = __OPENDIR_PRESERVE_CASE;

static char to_lower(char c)
{
	return c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c;
}

static char to_upper(char c)
{
	return c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c;
}

static int is_separator(char c)
{
	return c == '/' || c == '\\' || c == ':';
}

static const char *file_name(const char *path)
{
	const char *name = path + strlen(path);
	while(name > path && !is_separator(name[-1]))
		name--;
	return name;
}

static int is_alphanumeric(char c)
{
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

static uint32_t hash(const char *string, size_t length)
{
	uint32_t result = 2166136261u;
	size_t i;
	for(i = 0; i < length; i++)
		result = (result ^ (unsigned char)to_lower(string[i])) * 16777619u;
	return result;
}

static int is_device(const char *name, size_t length)
{
	static const char devices[][7] = {"aux", "con", "nul", "prn", "clock$", "com1", "com2", "com3", "com4", "lpt1", "lpt2", "lpt3"};
	size_t i;
	for(i = 0; i < sizeof(devices) / sizeof(devices[0]); i++)
	{
		if(strlen(devices[i]) == length && strnicmp(devices[i], name, length) == 0)
			return 1;
	}
	return 0;
}

static int classify(const char *name, size_t length)
{
	size_t base = length, extension = 0, i;
	int upper = 0;
	for(i = 0; i < length; i++)
	{
		if(name[i] == '.')
		{
			if(base != length)
				return NAME_LONG;
			base = i;
			extension = length - i - 1;
			if(extension == 0)
				return NAME_LONG;
		}
		else if(name[i] >= 'A' && name[i] <= 'Z')
			upper = 1;
		else if(!is_alphanumeric(name[i]) && !strchr("!#$%&'()-@^_`{}~", name[i]))
			return NAME_LONG;
	}
	if(base == 0 || base > 8 || extension > 3 || (extension && is_device(name, base)))
		return NAME_LONG;
	return upper ? NAME_MIXED_CASE : NAME_SHORT;
}

static size_t shorten(const char *name, size_t length, char *short_name)
{
	size_t result = 0, i, dot;
	uint32_t value;

	if(classify(name, length) != NAME_LONG)
	{
		for(i = 0; i < length; i++)
			short_name[i] = to_upper(name[i]);
		return length;
	}

	dot = length;
	while(dot > 0 && name[dot - 1] != '.')
		dot--;
	dot = dot > 1 ? dot - 1 : length;

	for(i = 0; i < dot && result < 3; i++)
	{
		if(is_alphanumeric(name[i]))
			short_name[result++] = to_upper(name[i]);
	}
	value = hash(name, length);
	for(i = 0; i < 5; i++)
	{
		short_name[result++] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"[value % 36];
		value /= 36;
	}
	length = length - dot > 4 ? dot + 4 : length;
	for(i = dot; i < length; i++)
	{
		if(i == dot || is_alphanumeric(name[i]))
			short_name[result++] = to_upper(name[i]);
	}
	return result;
}

static size_t shorten_path(const char *path, char *short_path)
{
	size_t result = 0;
	while(*path)
	{
		size_t length = 0;
		while(path[length] && !is_separator(path[length]))
			length++;
		if(result + SHORT_NAME_SIZE + 1 >= PATH_MAX)
			break;
		if((length == 1 && path[0] == '.') || (length == 2 && path[0] == '.' && path[1] == '.') ||
			(length == 1 && path[1] == ':') || (length < SHORT_NAME_SIZE && strcspn(path, "*?") < length))
		{
			memcpy(short_path + result, path, length);
			result += length;
		}
		else if(length)
			result += shorten(path, length, short_path + result);
		path += length;
		if(*path == ':')
			short_path[result++] = *path++;
		else if(*path)
		{
			short_path[result++] = '/';
			while(*path == '/' || *path == '\\')
				path++;
		}
	}
	if(result > 1 && short_path[result - 1] == '/' && short_path[result - 2] != ':')
		result--;
	short_path[result] = '\0';
	return result;
}

static int check_path(const char *path)
{
	char short_path[PATH_MAX];
	if(!path[0])
		errno = ENOENT;
	else if(strlen(path) >= FILENAME_MAX || shorten_path(path, short_path) >= MAX_SHORT_PATH)
		errno = ENAMETOOLONG;
	else
		return 1;
	return 0;
}

int __solve_symlinks(const char *path, char *real_path)
{
	if(!check_path(path))
		return 0;
	strcpy(real_path, path);
	return 1;
}

int __solve_dir_symlinks(const char *path, char *real_path)
{
	return __solve_symlinks(path, real_path);
}

int _put_path2(const char *path, int offset)
{
	char short_path[PATH_MAX];
	const size_t length = shorten_path(path, short_path);
	dosmemput(short_path, length + 1, __tb + offset);
	return offset + length;
}

int _put_path(const char *path)
{
	return _put_path2(path, 0);
}

static unsigned *find_slot(struct directory *directory, const char *short_name, size_t length)
{
	unsigned slot = hash(short_name, length) & (directory->num_slots - 1);
	while(directory->slots[slot])
	{
		const char *line = directory->text + directory->slots[slot] - 1;
		if(strnicmp(line, short_name, length) == 0 && line[length] == ' ')
			break;
		slot = (slot + 1) & (directory->num_slots - 1);
	}
	return &directory->slots[slot];
}

static void insert_line(struct directory *directory, unsigned start)
{
	const char *line = directory->text + start;
	const char *space = strchr(line, ' ');
	unsigned *slot;
	if(!space)
		return;
	if(directory->num_names * 2 >= directory->num_slots)
	{
		unsigned *old_slots = directory->slots;
		const unsigned old_num_slots = directory->num_slots;
		unsigned i;
		unsigned *slots = calloc(old_num_slots ? old_num_slots * 2 : 16, sizeof(unsigned));
		if(!slots)
			return;
		directory->slots = slots;
		directory->num_slots = old_num_slots ? old_num_slots * 2 : 16;
		for(i = 0; i < old_num_slots; i++)
		{
			if(old_slots[i])
			{
				const char *name = directory->text + old_slots[i] - 1;
				*find_slot(directory, name, strchr(name, ' ') - name) = old_slots[i];
			}
		}
		free(old_slots);
	}
	slot = find_slot(directory, line, space - line);
	if(!*slot)
		directory->num_names++;
	*slot = start + 1;
}

static struct directory *load_directory(const char *path)
{
	struct directory *directory;
	char index_path[PATH_MAX + SHORT_NAME_SIZE];
	int file;

	for(directory = directories; directory; directory = directory->next)
	{
		if(stricmp(directory->path, path) == 0)
			return directory;
	}

	directory = calloc(1, sizeof(*directory) + strlen(path));
	if(!directory)
		return NULL;
	strcpy(directory->path, path);
	directory->next = directories;
	directories = directory;

	strcpy(index_path, path);
	strcat(index_path, INDEX_NAME);
	file = _open(index_path, O_RDONLY);
	if(file >= 0)
	{
		const long size = lseek(file, 0, SEEK_END);
		if(size > 0 && lseek(file, 0, SEEK_SET) == 0 && (directory->text = malloc(size + 1)) != NULL)
		{
			unsigned start = 0, i;
			long num_read = 0;
			while(num_read < size)
			{
				const long bytes = _read(file, directory->text + num_read, size - num_read > 32768 ? 32768 : size - num_read);
				if(bytes <= 0)
					break;
				num_read += bytes;
			}
			directory->text_size = num_read + 1;
			directory->text[num_read] = '\n';
			for(i = 0; i < directory->text_size; i++)
			{
				if(directory->text[i] == '\r')
					directory->text[i] = '\0';
				else if(directory->text[i] == '\n')
				{
					directory->text[i] = '\0';
					insert_line(directory, start);
					start = i + 1;
				}
			}
		}
		_close(file);
	}
	return directory;
}

static void absolute_directory(const char *path, char *result)
{
	char short_path[PATH_MAX];
	shorten_path(path, short_path);
	_fixpath(short_path, result);
	if(result[strlen(result) - 1] != '/')
		strcat(result, "/");
}

static struct directory *directory_of(const char *path)
{
	char parent[PATH_MAX], directory[PATH_MAX];
	const int length = file_name(path) - path;
	const int saved_errno = errno;
	struct directory *result;
	if(length + 2 > PATH_MAX)
		return NULL;
	snprintf(parent, sizeof(parent), "%.*s.", length, path);
	absolute_directory(parent, directory);
	result = load_directory(directory);
	errno = saved_errno;
	return result;
}

static void forget_directory(const char *path)
{
	char path_prefix[PATH_MAX];
	struct directory *directory;
	absolute_directory(path, path_prefix);
	for(directory = directories; directory; directory = directory->next)
	{
		if(strnicmp(directory->path, path_prefix, strlen(path_prefix)) == 0)
			directory->path[0] = '\0';
	}
}

static const char *long_name(struct directory *directory, const char *short_name)
{
	const size_t length = strlen(short_name);
	unsigned slot;
	if(!directory || !directory->num_slots)
		return NULL;
	slot = *find_slot(directory, short_name, length);
	return slot ? directory->text + slot - 1 + length + 1 : NULL;
}

static void append_line(int file, const char *line, int length)
{
	const long size = lseek(file, 0, SEEK_END);
	char last = '\n';
	if(size > 0)
	{
		lseek(file, size - 1, SEEK_SET);
		_read(file, &last, 1);
	}
	if((last != '\n' && _write(file, "\r\n", 2) != 2) || _write(file, line, length) != length)
		ftruncate(file, size);
}

static void remember_name(const char *path)
{
	const char *name = file_name(path);
	const size_t length = strlen(name);
	const int saved_errno = errno;
	char line[SHORT_NAME_SIZE + LONG_NAME_SIZE + 3];
	char index_path[PATH_MAX + SHORT_NAME_SIZE];
	struct directory *directory;
	const char *existing;
	size_t short_length, line_length;
	char *text;
	int file;

	if(length >= LONG_NAME_SIZE || classify(name, length) == NAME_SHORT || (length > 4 && stricmp(name + length - 4, ".tmp") == 0))
		return;
	directory = directory_of(path);
	if(!directory)
		return;
	short_length = shorten(name, length, line);
	line[short_length] = '\0';
	existing = long_name(directory, line);
	if(existing && strcmp(existing, name) == 0)
		return;
	line[short_length] = ' ';
	strcpy(line + short_length + 1, name);
	line_length = short_length + 1 + length;

	text = realloc(directory->text, directory->text_size + line_length + 1);
	if(!text)
		return;
	directory->text = text;
	strcpy(text + directory->text_size, line);
	insert_line(directory, directory->text_size);
	directory->text_size += line_length + 1;

	strcpy(index_path, directory->path);
	strcat(index_path, INDEX_NAME);
	file = _open(index_path, O_RDWR);
	if(file < 0)
		file = _creat(index_path, 0);
	if(file >= 0)
	{
		strcpy(line + line_length, "\r\n");
		append_line(file, line, line_length + 2);
		_close(file);
	}
	errno = saved_errno;
}

static int dos_call(__dpmi_regs *regs)
{
	regs->x.ds = regs->x.es = __tb_segment;
	__dpmi_int(0x21, regs);
	if(regs->x.flags & 1)
	{
		errno = __doserr_to_errno(regs->x.ax);
		return -1;
	}
	return 0;
}

int _creat(const char *path, int attributes)
{
	__dpmi_regs regs;
	_put_path(path);
	regs.x.cx = attributes;
	if(_osmajor >= 7 && _osmajor < 10)
	{
		regs.x.ax = 0x6c00;
		regs.x.bx = 0x1002;
		regs.x.dx = 0x0012;
		regs.x.si = __tb_offset;
	}
	else
	{
		regs.h.ah = 0x3c;
		regs.x.dx = __tb_offset;
	}
	if(dos_call(&regs) != 0)
		return -1;
	__file_handle_set(regs.x.ax, O_BINARY);
	remember_name(path);
	return regs.x.ax;
}

int _creatnew(const char *path, int attributes, int flags)
{
	__dpmi_regs regs;
	_put_path(path);
	regs.x.cx = attributes;
	regs.x.ax = 0x6c00;
	regs.x.bx = 0x2002 | (flags & 0xfff0) | (_osmajor >= 7 && _osmajor < 10 ? 0x1000 : 0);
	regs.x.dx = 0x0010;
	regs.x.si = __tb_offset;
	if(dos_call(&regs) != 0)
		return -1;
	__file_handle_set(regs.x.ax, O_BINARY);
	remember_name(path);
	return regs.x.ax;
}

int mkdir(const char *path, mode_t mode)
{
	__dpmi_regs regs;
	(void)mode;
	if(!check_path(path))
		return -1;
	_put_path(path);
	regs.h.ah = 0x39;
	regs.x.dx = __tb_offset;
	if(dos_call(&regs) != 0)
	{
		if(errno == EACCES && access(path, D_OK) == 0)
			errno = EEXIST;
		return -1;
	}
	remember_name(path);
	return 0;
}

static int find_handles(const char *path, long *offsets)
{
	char name[FILENAME_MAX];
	int handle, found = 0;
	if(!_truename(path, name))
		name[0] = '\0';
	for(handle = 0; handle < MAX_HANDLES; handle++)
	{
		const char *handle_name = __get_fd_name(handle);
		offsets[handle] = handle_name && stricmp(handle_name, name) == 0 ? lseek(handle, 0, SEEK_CUR) : -1;
		found |= offsets[handle] != -1;
	}
	return found;
}

static void close_handle(int handle)
{
	__dpmi_regs regs;
	regs.h.ah = 0x3e;
	regs.x.bx = handle;
	dos_call(&regs);
}

static void reopen_handle(int handle, const char *path, long offset)
{
	__dpmi_regs regs;
	int new_handle;
	regs.x.ax = 0x3d00 | O_RDWR;
	regs.x.dx = __tb_offset;
	_put_path(path);
	if(dos_call(&regs) != 0)
	{
		regs.x.ax = 0x3d00 | O_RDONLY;
		if(dos_call(&regs) != 0)
			return;
	}
	new_handle = regs.x.ax;
	if(new_handle != handle)
	{
		regs.h.ah = 0x46;
		regs.x.bx = new_handle;
		regs.x.cx = handle;
		dos_call(&regs);
		close_handle(new_handle);
	}
	lseek(handle, offset, SEEK_SET);
}

/* DOS damages the file system if a file is moved while it is open */
static int move_file(const char *old_path, const char *new_path, const long *offsets, int flags)
{
	__dpmi_regs regs;
	int handle, result, saved_errno;

	for(handle = 0; handle < MAX_HANDLES; handle++)
	{
		if(offsets[handle] != -1)
			close_handle(handle);
	}

	regs.h.ah = 0x56;
	regs.x.dx = __tb_offset;
	regs.x.di = __tb_offset + PATH_MAX;
	_put_path(old_path);
	_put_path2(new_path, PATH_MAX);
	result = dos_call(&regs);
	saved_errno = errno;

	for(handle = 0; handle < MAX_HANDLES; handle++)
	{
		if(offsets[handle] == -1)
			continue;
		reopen_handle(handle, result == 0 ? new_path : old_path, offsets[handle]);
		if(result == 0)
		{
			free(__fd_properties[handle]->filename);
			__fd_properties[handle]->filename = _truename(new_path, NULL);
			__set_fd_flags(handle, flags);
		}
	}
	errno = saved_errno;
	return result;
}

int unlink(const char *path)
{
	long offsets[MAX_HANDLES];
	char temp_path[PATH_MAX + SHORT_NAME_SIZE];
	int i = 0;
	if(access(path, D_OK) == 0)
	{
		errno = EISDIR;
		return -1;
	}
	if(!find_handles(path, offsets))
		return remove(path);
	do
		snprintf(temp_path, sizeof(temp_path), "%.*s~del%d.tmp", (int)(file_name(path) - path), path, i++);
	while(access(temp_path, F_OK) == 0);
	return move_file(path, temp_path, offsets, FILE_DESC_TEMPORARY);
}

int _rename(const char *old_path, const char *new_path)
{
	long offsets[MAX_HANDLES];
	int first_try;
	find_handles(old_path, offsets);
	for(first_try = 1;; first_try = 0)
	{
		if(move_file(old_path, new_path, offsets, 0) == 0)
			break;
		if(!first_try || access(old_path, F_OK) != 0 || access(new_path, F_OK) != 0)
			return -1;
		{
			char old_short[PATH_MAX], new_short[PATH_MAX];
			shorten_path(old_path, old_short);
			shorten_path(new_path, new_short);
			if(stricmp(old_short, new_short) == 0)
				break;
		}
		if(unlink(new_path) != 0)
			return -1;
	}
	forget_directory(old_path);
	forget_directory(new_path);
	remember_name(new_path);
	return 0;
}

#define DIRECTORY_OFFSET LONG_NAME_SIZE
#define DOS_FFBLK_SIZE 44
typedef char check_ffblk_size[sizeof(((struct ffblk *)0)->ff_name) >= DIRECTORY_OFFSET + sizeof(struct directory *) ? 1 : -1];

static int find(__dpmi_regs *regs, struct ffblk *block, int offset, struct directory *directory)
{
	int i;
	const char *name;
	while(1)
	{
		__dpmi_regs dta;
		dta.h.ah = 0x1a;
		dta.x.dx = __tb_offset + offset;
		if(dos_call(&dta) != 0 || dos_call(regs) != 0)
			return -1;
		dosmemget(__tb + offset, DOS_FFBLK_SIZE, block);
		if(!directory || stricmp(block->ff_name, INDEX_NAME) != 0)
			break;
		regs->h.ah = 0x4f;
	}
	name = long_name(directory, block->ff_name);
	if(name)
		strlcpy(block->ff_name, name, LONG_NAME_SIZE);
	else
	{
		for(i = 0; block->ff_name[i]; i++)
			block->ff_name[i] = to_lower(block->ff_name[i]);
	}
	memcpy(block->ff_name + DIRECTORY_OFFSET, &directory, sizeof(directory));
	return 0;
}

int findfirst(const char *path, struct ffblk *block, int attributes)
{
	__dpmi_regs regs;
	struct directory *directory = strpbrk(path, "*?") ? directory_of(path) : NULL;
	_put_path(path);
	regs.h.ah = 0x4e;
	regs.x.dx = __tb_offset;
	regs.x.cx = attributes & 0xff;
	return find(&regs, block, PATH_MAX, directory);
}

int findnext(struct ffblk *block)
{
	__dpmi_regs regs;
	struct directory *directory;
	memcpy(&directory, block->ff_name + DIRECTORY_OFFSET, sizeof(directory));
	dosmemput(block, DOS_FFBLK_SIZE, __tb);
	regs.h.ah = 0x4f;
	return find(&regs, block, 0, directory);
}

int rmdir(const char *path)
{
	char pattern[PATH_MAX], index_path[PATH_MAX];
	struct ffblk block;
	int result;

	if(access(path, D_OK) != 0)
		return -1;
	absolute_directory(path, index_path);
	if(strlen(index_path) + SHORT_NAME_SIZE > PATH_MAX)
	{
		errno = ENAMETOOLONG;
		return -1;
	}
	strcpy(pattern, index_path);
	strcat(pattern, "*.*");
	for(result = findfirst(pattern, &block, FA_HIDDEN | FA_SYSTEM | FA_DIREC); result == 0; result = findnext(&block))
	{
		if(strcmp(block.ff_name, ".") != 0 && strcmp(block.ff_name, "..") != 0)
		{
			errno = ENOTEMPTY;
			return -1;
		}
	}
	forget_directory(path);
	strcat(index_path, INDEX_NAME);
	remove(index_path);
	return remove(path);
}
