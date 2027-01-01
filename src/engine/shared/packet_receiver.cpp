#include "packet_receiver.h"

#include <base/dbg.h>
#include <base/detect.h>
#include <base/net.h>
#include <base/thread.h>
#include <base/time.h>

#include <algorithm>
#include <thread>

using namespace std::chrono_literals;

static constexpr size_t MAX_SIZE = 32 * 1024 * 1024;

void CReceivedPackets::Clear()
{
	m_vPackets.clear();
	m_vData.clear();
}

CPacketReceiver::~CPacketReceiver()
{
	Stop();
}

void CPacketReceiver::Start(NETSOCKET Socket)
{
	dbg_assert(!IsRunning(), "Already running");
	m_Socket = Socket;
	m_Shutdown = false;
	m_pThread = thread_init(ThreadMain, this, "receiver");
}

void CPacketReceiver::Stop()
{
	if(!IsRunning())
		return;
	m_Shutdown = true;
	thread_wait(m_pThread);
	m_pThread = nullptr;
}

void CPacketReceiver::TakePackets(CReceivedPackets &Packets)
{
	Packets.Clear();
	const std::unique_lock Lock(m_Mutex);
	std::swap(m_Packets, Packets);
}

void CPacketReceiver::Wait(std::chrono::nanoseconds Duration)
{
	const std::chrono::nanoseconds End = time_get_nanoseconds() + Duration;
	while(!HasPackets())
	{
		const std::chrono::nanoseconds TimeLeft = End - time_get_nanoseconds();
		if(TimeLeft <= 0ns)
			break;
		const std::chrono::nanoseconds WaitTime = std::min<std::chrono::nanoseconds>(TimeLeft, 1ms);
#if defined(CONF_FAMILY_WINDOWS)
		net_socket_read_wait(m_Socket, WaitTime);
#else
		std::this_thread::sleep_for(WaitTime);
#endif
	}
}

bool CPacketReceiver::HasPackets()
{
	const std::unique_lock Lock(m_Mutex);
	return !m_Packets.m_vPackets.empty();
}

void CPacketReceiver::ThreadMain(void *pUser)
{
	CPacketReceiver *pThis = static_cast<CPacketReceiver *>(pUser);
	while(!pThis->m_Shutdown)
	{
		net_socket_read_wait(pThis->m_Socket, 10ms);

		CReceivedPackets::CPacket Packet;
		unsigned char *pData;
		while((Packet.m_Size = net_udp_recv(pThis->m_Socket, &Packet.m_Addr, &pData)) > 0 && !pThis->m_Shutdown)
		{
			Packet.m_Time = time_get_impl();
			const std::unique_lock Lock(pThis->m_Mutex);
			CReceivedPackets &Packets = pThis->m_Packets;
			if(Packets.m_vPackets.size() * sizeof(Packet) + Packets.m_vData.size() + Packet.m_Size > MAX_SIZE)
				continue;
			Packet.m_Offset = Packets.m_vData.size();
			Packets.m_vData.insert(Packets.m_vData.end(), pData, pData + Packet.m_Size);
			Packets.m_vPackets.push_back(Packet);
		}
	}
}
