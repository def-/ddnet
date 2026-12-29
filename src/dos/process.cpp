
#include "module.h"

#include <base/dbg.h>
#include <base/fs.h>
#include <base/io.h>
#include <base/log.h>
#include <base/mem.h>
#include <base/process.h>
#include <base/str.h>

#include <dpmi.h>
#include <pc.h>
#include <pthread.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

extern "C" {
extern const uint32_t g_ModuleImportsChecksum;
extern const char *const g_apModuleImports[];
}

namespace
{

	class CModuleHeader
	{
	public:
		static constexpr uint32_t MAGIC = 0x444F4D44;

		uint32_t m_Magic;
		uint32_t m_ImportsChecksum;
		uint32_t m_FileSize;
		uint32_t m_MemorySize;
		uint32_t m_NumAddresses;
		uint32_t m_NumImports;
		uint32_t m_InfoPosition;
		uint32_t m_Reserved;
	};

	class CModuleImport
	{
	public:
		static constexpr uint32_t RELATIVE = 0x80000000;

		uint32_t m_Position;
		uint32_t m_Index;
	};

	class CModule
	{
		static constexpr size_t ALIGNMENT = 16;
		static constexpr size_t STACK_SIZE = 1024 * 1024;

		std::unique_ptr<uint8_t[]> m_pMemory;
		const CModuleInfo *m_pInfo = nullptr;
		std::vector<std::string> m_vArguments;
		pthread_t m_Thread;
		volatile bool m_IsRunning = false;

		static void *Run(void *pUser)
		{
			CModule *pModule = static_cast<CModule *>(pUser);
			std::vector<const char *> vpArguments;
			for(const std::string &Argument : pModule->m_vArguments)
				vpArguments.push_back(Argument.c_str());
			vpArguments.push_back(nullptr);
			pModule->m_pInfo->m_pfnMain(vpArguments.size() - 1, vpArguments.data());
			pModule->m_IsRunning = false;
			return nullptr;
		}

	public:
		bool IsRunning() const { return m_IsRunning; }

		bool Load(const char *pFilename)
		{
			IOHANDLE File = io_open(pFilename, IOFLAG_READ);
			if(File == nullptr)
				return false;
			const auto &&Read = [File](void *pBuffer, size_t Size) { return io_read(File, pBuffer, Size) == Size; };
			CModuleHeader Header;
			bool Success = Read(&Header, sizeof(Header)) && Header.m_Magic == CModuleHeader::MAGIC && Header.m_ImportsChecksum == g_ModuleImportsChecksum;
			if(Success)
			{
				m_pMemory = std::make_unique<uint8_t[]>(Header.m_MemorySize + ALIGNMENT);
				const uintptr_t Address = (reinterpret_cast<uintptr_t>(m_pMemory.get()) + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
				uint8_t *pBase = reinterpret_cast<uint8_t *>(Address);
				const auto &&Add = [pBase](uint32_t Position, uint32_t Value) {
					uint32_t Sum;
					mem_copy(&Sum, &pBase[Position], sizeof(Sum));
					Sum += Value;
					mem_copy(&pBase[Position], &Sum, sizeof(Sum));
				};
				std::vector<uint32_t> vAddresses(Header.m_NumAddresses);
				std::vector<CModuleImport> vImports(Header.m_NumImports);
				Success = Read(pBase, Header.m_FileSize) &&
					  Read(vAddresses.data(), vAddresses.size() * sizeof(vAddresses[0])) &&
					  Read(vImports.data(), vImports.size() * sizeof(vImports[0]));
				if(Success)
				{
					for(const uint32_t Position : vAddresses)
						Add(Position, Address);
					for(const CModuleImport &Import : vImports)
					{
						const uintptr_t Target = reinterpret_cast<uintptr_t>(g_apModuleImports[Import.m_Index & ~CModuleImport::RELATIVE]);
						if((Import.m_Index & CModuleImport::RELATIVE) != 0)
						{
							const uint32_t Distance = Target - (Address + Import.m_Position + sizeof(uint32_t));
							mem_copy(&pBase[Import.m_Position], &Distance, sizeof(Distance));
						}
						else
						{
							Add(Import.m_Position, Target);
						}
					}
					m_pInfo = reinterpret_cast<const CModuleInfo *>(&pBase[Header.m_InfoPosition]);
				}
			}
			io_close(File);
			return Success;
		}

		bool Start(std::vector<std::string> &&vArguments)
		{
			m_vArguments = std::move(vArguments);
			m_pInfo->m_pfnInit();
			pthread_attr_t Attributes;
			pthread_attr_init(&Attributes);
			pthread_attr_setstacksize(&Attributes, STACK_SIZE);
			m_IsRunning = true;
			if(pthread_create(&m_Thread, &Attributes, Run, this) == 0)
				return true;
			m_IsRunning = false;
			m_pInfo->m_pfnShutdown();
			return false;
		}

		void Stop()
		{
			if(m_IsRunning)
				m_pInfo->m_pfnStop();
			pthread_join(m_Thread, nullptr);
			m_pInfo->m_pfnShutdown();
		}
	};

}

static std::unique_ptr<CModule> gs_pModule;
static constexpr PROCESS MODULE_PROCESS = 1;

static void ExecuteAfterExit(const char *pFile)
{
	const char *pName = fs_filename(pFile);
	char aBuf[IO_MAX_PATH_LENGTH];
	str_truncate(aBuf, sizeof(aBuf), pFile, pName - pFile);
	if(fs_chdir(aBuf) != 0)
		return;
	fs_split_file_extension(pName, aBuf, sizeof(aBuf));
	str_append(aBuf, "\r");
	while(kbhit())
		getkey();
	for(const char *pKey = aBuf; *pKey != '\0'; ++pKey)
	{
		__dpmi_regs Registers = {};
		Registers.h.ah = 0x05;
		Registers.h.cl = *pKey;
		__dpmi_int(0x16, &Registers);
	}
}

PROCESS process_execute(const char *file, EShellExecuteWindowState window_state, const char **arguments, const size_t num_arguments)
{
	if(str_endswith_nocase(file, ".exe"))
	{
		ExecuteAfterExit(file);
		return INVALID_PROCESS;
	}

	dbg_assert(gs_pModule == nullptr, "Only one module can run at the same time");
	std::unique_ptr<CModule> pModule = std::make_unique<CModule>();
	if(!pModule->Load(file))
	{
		log_error("module", "Unable to load '%s'", file);
		return INVALID_PROCESS;
	}
	std::vector<std::string> vArguments(arguments, arguments + num_arguments);
	vArguments.insert(vArguments.begin(), {file, "--silent"});
	if(!pModule->Start(std::move(vArguments)))
		return INVALID_PROCESS;
	gs_pModule = std::move(pModule);
	return MODULE_PROCESS;
}

int process_kill(PROCESS process)
{
	if(gs_pModule != nullptr)
	{
		gs_pModule->Stop();
		gs_pModule = nullptr;
	}
	return true;
}

bool process_is_alive(PROCESS process)
{
	return process != INVALID_PROCESS && gs_pModule != nullptr && gs_pModule->IsRunning();
}
