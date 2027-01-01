#ifndef ENGINE_SHARED_PACKET_RECEIVER_H
#define ENGINE_SHARED_PACKET_RECEIVER_H

#include <base/types.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

class CReceivedPackets
{
public:
	class CPacket
	{
	public:
		NETADDR m_Addr;
		int m_Size;
		size_t m_Offset;
		int64_t m_Time;
	};

	std::vector<CPacket> m_vPackets;
	std::vector<unsigned char> m_vData;

	void Clear();
};

class CPacketReceiver
{
public:
	~CPacketReceiver();

	void Start(NETSOCKET Socket);
	void Stop();
	bool IsRunning() const { return m_pThread != nullptr; }

	void TakePackets(CReceivedPackets &Packets);

	void Wait(std::chrono::nanoseconds Duration);

private:
	bool HasPackets();
	static void ThreadMain(void *pUser);

	NETSOCKET m_Socket = nullptr;
	void *m_pThread = nullptr;
	std::atomic<bool> m_Shutdown = false;

	std::mutex m_Mutex;
	CReceivedPackets m_Packets;
};

#endif
