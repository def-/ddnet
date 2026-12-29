
#include "module.h"

#include <base/dbg.h>

#include <csignal>
#include <iterator>

using FFunction = void (*)();
using FSignalHandler = void (*)(int);

extern "C" {
extern const FFunction g_ModuleConstructors[];
extern const FFunction g_ModuleConstructorsEnd[];
extern const FFunction g_ModuleDestructors[];
extern const FFunction g_ModuleDestructorsEnd[];
}

int main(int argc, const char **argv);

static FFunction gs_apfnExitFunctions[256];
static size_t gs_NumExitFunctions = 0;
static FSignalHandler gs_pfnTerminateHandler = nullptr;

extern "C" int atexit(FFunction pfnFunction)
{
	dbg_assert(gs_NumExitFunctions < std::size(gs_apfnExitFunctions), "Too many exit functions");
	gs_apfnExitFunctions[gs_NumExitFunctions++] = pfnFunction;
	return 0;
}

extern "C" FSignalHandler signal(int Signal, FSignalHandler pfnHandler)
{
	if(Signal == SIGTERM)
		gs_pfnTerminateHandler = pfnHandler;
	return SIG_DFL;
}

static void Init()
{
	for(const FFunction *pFunction = g_ModuleConstructors; pFunction != g_ModuleConstructorsEnd; ++pFunction)
		(*pFunction)();
}

static void Stop()
{
	if(gs_pfnTerminateHandler != SIG_DFL)
		gs_pfnTerminateHandler(SIGTERM);
}

static void Shutdown()
{
	while(gs_NumExitFunctions > 0)
		gs_apfnExitFunctions[--gs_NumExitFunctions]();
	for(const FFunction *pFunction = g_ModuleDestructors; pFunction != g_ModuleDestructorsEnd; ++pFunction)
		(*pFunction)();
}

extern "C" const CModuleInfo g_ModuleInfo = {Init, main, Stop, Shutdown};
