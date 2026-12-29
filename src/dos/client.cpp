#include <crt0.h>
#include <dos.h>
#include <fcntl.h>
#include <sys/exceptn.h>
#include <sys/nearptr.h>
#include <unistd.h>

#include <cstdio>
#include <vector>

extern "C" int TWMain(int argc, const char **argv);

int _crt0_startup_flags = _CRT0_FLAG_NONMOVE_SBRK;
unsigned _stklen = 1024 * 1024;

static constexpr int MIN_FILES = 16;

static bool CanOpenFiles(int NumFiles)
{
	if(NumFiles == 0)
		return true;
	const int File = open("nul", O_RDONLY);
	if(File == -1)
		return false;
	const bool Result = CanOpenFiles(NumFiles - 1);
	close(File);
	return Result;
}

int main(int argc, const char **argv)
{
	if(_8087 == 0)
	{
		std::puts("DDNet requires a math coprocessor.");
		return 1;
	}
	if(!__djgpp_nearptr_enable())
	{
		std::puts("DDNet does not work with this DPMI server. Please use plain DOS with CWSDPMI.");
		return 1;
	}
	if(!CanOpenFiles(MIN_FILES))
	{
		std::puts("DDNet cannot open enough files. Add FILES=40 to CONFIG.SYS and reboot.");
		return 1;
	}
	__djgpp_set_ctrl_c(0);

	std::vector<const char *> vpArguments(argv, argv + argc);
	if(isatty(STDOUT_FILENO))
	{
		std::puts("DDNet is loading, please wait...");
		vpArguments.push_back("--silent");
	}
	return TWMain(vpArguments.size(), vpArguments.data());
}
