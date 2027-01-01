#ifndef ENGINE_SHARED_WORKER_THREADS_H
#define ENGINE_SHARED_WORKER_THREADS_H

#include <base/sphore.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

class CWorkerThreads
{
public:
	using FRange = std::function<void(int First, int Last, int Thread)>;

	CWorkerThreads() = default;
	~CWorkerThreads();
	CWorkerThreads(const CWorkerThreads &) = delete;

	void Init(int NumThreads);

	int NumThreads() const { return m_vpThreads.size() + 1; }

	void SetEnabled(bool Enabled) { m_Enabled = Enabled; }

	void Run(int NumItems, int ChunkSize, const FRange &Function);

	void StartBackground(int NumItems, int ChunkSize, FRange &&Function);

	int FinishBackground();

private:
	class CWork
	{
	public:
		void Start(int NumItems, int ChunkSize, const FRange *pFunction);
		bool HasChunk() const;
		void DoChunk(int Thread);
		int NumItemsLeft() const;
		void Wait() const;

	private:
		std::atomic<uint64_t> m_Chunks = 0;
		std::atomic<int> m_NumChunksDone = 0;

		const FRange *m_pFunction = nullptr;
		int m_NumItems = 0;
		int m_ChunkSize = 0;
		int m_NumChunks = 0;
	};

	static void ThreadMain(void *pUser);
	void WakeUp();

	std::vector<void *> m_vpThreads;
	std::atomic<int> m_NumStarted = 0;
	std::atomic<bool> m_Shutdown = false;
	std::atomic<int> m_NumSleeping = 0;
	CSemaphore m_WakeUp;

	CWork m_Work;
	bool m_Running = false;
	bool m_Enabled = true;
	CWork m_BackgroundWork;
	FRange m_BackgroundFunction;
};

#endif
