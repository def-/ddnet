#include "worker_threads.h"

#include <base/dbg.h>
#include <base/thread.h>
#include <base/time.h>

#include <algorithm>

using namespace std::chrono_literals;

static constexpr auto TIME_UNTIL_SLEEP = 50us;

void CWorkerThreads::CWork::Start(int NumItems, int ChunkSize, const FRange *pFunction)
{
	m_pFunction = pFunction;
	m_NumItems = NumItems;
	m_ChunkSize = ChunkSize;
	m_NumChunks = (NumItems - 1) / ChunkSize + 1;
	m_NumChunksDone = 0;
	m_Chunks = (uint64_t)m_NumChunks << 32;
}

bool CWorkerThreads::CWork::HasChunk() const
{
	const uint64_t Chunks = m_Chunks;
	return (uint32_t)Chunks < Chunks >> 32;
}

void CWorkerThreads::CWork::DoChunk(int Thread)
{
	const uint64_t Chunks = m_Chunks.fetch_add(1);
	const uint32_t Chunk = Chunks;
	if(Chunk >= Chunks >> 32)
		return;
	const int First = Chunk * m_ChunkSize;
	(*m_pFunction)(First, std::min(First + m_ChunkSize, m_NumItems), Thread);
	m_NumChunksDone++;
}

int CWorkerThreads::CWork::NumItemsLeft() const
{
	return std::max<int64_t>(m_NumItems - (int64_t)(uint32_t)m_Chunks * m_ChunkSize, 0);
}

void CWorkerThreads::CWork::Wait() const
{
	const auto StartWaiting = time_get_nanoseconds();
	while(m_NumChunksDone != m_NumChunks)
	{
		if(time_get_nanoseconds() - StartWaiting > TIME_UNTIL_SLEEP)
			thread_yield();
	}
}

CWorkerThreads::~CWorkerThreads()
{
	Init(0);
}

void CWorkerThreads::Init(int NumThreads)
{
	FinishBackground();
	m_Shutdown = true;
	for(size_t i = 0; i < m_vpThreads.size(); i++)
		m_WakeUp.Signal();
	for(void *pThread : m_vpThreads)
		thread_wait(pThread);
	m_vpThreads.clear();

	m_NumStarted = 0;
	m_Shutdown = false;
	for(int i = 0; i < NumThreads; i++)
		m_vpThreads.push_back(thread_init(ThreadMain, this, "worker"));
}

void CWorkerThreads::WakeUp()
{
	for(int i = std::min(m_NumSleeping.exchange(0), (int)m_vpThreads.size()); i > 0; i--)
		m_WakeUp.Signal();
}

void CWorkerThreads::Run(int NumItems, int ChunkSize, const FRange &Function)
{
	dbg_assert(ChunkSize > 0, "Invalid chunk size: %d", ChunkSize);
	if(NumItems <= 0)
		return;
	if(m_vpThreads.empty() || !m_Enabled || NumItems <= ChunkSize)
	{
		Function(0, NumItems, 0);
		return;
	}

	dbg_assert(!m_Running, "Already running");
	m_Running = true;
	m_Work.Start(NumItems, ChunkSize, &Function);
	WakeUp();
	while(m_Work.HasChunk())
		m_Work.DoChunk(0);
	m_Work.Wait();
	m_Running = false;
}

void CWorkerThreads::StartBackground(int NumItems, int ChunkSize, FRange &&Function)
{
	dbg_assert(ChunkSize > 0, "Invalid chunk size: %d", ChunkSize);
	dbg_assert(m_BackgroundFunction == nullptr, "Background work is not finished");
	if(NumItems <= 0)
		return;
	if(m_vpThreads.empty())
	{
		Function(0, NumItems, 0);
		return;
	}

	m_BackgroundFunction = std::move(Function);
	m_BackgroundWork.Start(NumItems, ChunkSize, &m_BackgroundFunction);
	WakeUp();
}

int CWorkerThreads::FinishBackground()
{
	if(m_BackgroundFunction == nullptr)
		return 0;

	const int NumItemsLeft = m_BackgroundWork.NumItemsLeft();
	while(m_BackgroundWork.HasChunk())
		m_BackgroundWork.DoChunk(0);
	m_BackgroundWork.Wait();
	m_BackgroundFunction = nullptr;
	return NumItemsLeft;
}

void CWorkerThreads::ThreadMain(void *pUser)
{
	CWorkerThreads *pThis = static_cast<CWorkerThreads *>(pUser);
	const int Thread = ++pThis->m_NumStarted;
	const auto &&HasWork = [pThis]() { return pThis->m_Work.HasChunk() || pThis->m_BackgroundWork.HasChunk(); };
	auto LastWork = time_get_nanoseconds();
	while(!pThis->m_Shutdown)
	{
		if(!HasWork())
		{
			if(time_get_nanoseconds() - LastWork < TIME_UNTIL_SLEEP)
				continue;
			pThis->m_NumSleeping++;
			if(!HasWork())
				pThis->m_WakeUp.Wait();
		}
		if(pThis->m_Work.HasChunk())
			pThis->m_Work.DoChunk(Thread);
		else if(pThis->m_BackgroundWork.HasChunk())
			pThis->m_BackgroundWork.DoChunk(Thread);
		LastWork = time_get_nanoseconds();
	}
}
