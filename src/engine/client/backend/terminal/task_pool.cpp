#include "task_pool.h"

#include <base/thread.h>

#include <algorithm>

CTaskPool::CTaskPool(int NumThreads)
{
	m_vWorkers.resize(std::max(NumThreads - 1, 0));
	for(size_t i = 0; i < m_vWorkers.size(); i++)
	{
		m_vWorkers[i].m_pPool = this;
		m_vWorkers[i].m_Index = i + 1;
		m_vWorkers[i].m_pThread = thread_init(ThreadFunction, &m_vWorkers[i], "raster worker");
	}
}

CTaskPool::~CTaskPool()
{
	m_Shutdown = true;
	for([[maybe_unused]] const CWorker &Worker : m_vWorkers)
		m_Start.Signal();
	for(const CWorker &Worker : m_vWorkers)
		thread_wait(Worker.m_pThread);
}

void CTaskPool::Run(int NumTasks, const FTask &Function)
{
	m_pFunction = &Function;
	m_NumTasks = NumTasks;
	m_NextTask = 0;
	const int NumWorkers = std::min<int>(m_vWorkers.size(), NumTasks - 1);
	for(int i = 0; i < NumWorkers; i++)
		m_Start.Signal();
	RunTasks(0);
	for(int i = 0; i < NumWorkers; i++)
		m_Done.Wait();
}

void CTaskPool::RunTasks(int Thread)
{
	for(int Task = m_NextTask++; Task < m_NumTasks; Task = m_NextTask++)
		(*m_pFunction)(Thread, Task);
}

void CTaskPool::ThreadFunction(void *pUser)
{
	const CWorker *pWorker = static_cast<const CWorker *>(pUser);
	CTaskPool *pPool = pWorker->m_pPool;
	while(true)
	{
		pPool->m_Start.Wait();
		if(pPool->m_Shutdown)
			return;
		pPool->RunTasks(pWorker->m_Index);
		pPool->m_Done.Signal();
	}
}
