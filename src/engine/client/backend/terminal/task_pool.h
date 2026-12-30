#ifndef ENGINE_CLIENT_BACKEND_TERMINAL_TASK_POOL_H
#define ENGINE_CLIENT_BACKEND_TERMINAL_TASK_POOL_H

#include <base/sphore.h>

#include <atomic>
#include <functional>
#include <vector>

// Distributes tasks to multiple threads and waits until all of them are done
class CTaskPool
{
public:
	typedef std::function<void(int Thread, int Task)> FTask;

	explicit CTaskPool(int NumThreads);
	~CTaskPool();
	CTaskPool(const CTaskPool &) = delete;

	int NumThreads() const { return m_vWorkers.size() + 1; }
	void Run(int NumTasks, const FTask &Function);

private:
	class CWorker
	{
	public:
		CTaskPool *m_pPool;
		int m_Index;
		void *m_pThread;
	};

	std::vector<CWorker> m_vWorkers;
	CSemaphore m_Start;
	CSemaphore m_Done;
	bool m_Shutdown = false;
	const FTask *m_pFunction = nullptr;
	int m_NumTasks = 0;
	std::atomic<int> m_NextTask = 0;

	static void ThreadFunction(void *pUser);
	void RunTasks(int Thread);
};

#endif
