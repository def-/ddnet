/* (c) Magnus Auvinen. See licence.txt in the root of the distribution for more information. */
/* If you are missing that file, acquire a complete release at teeworlds.com.                */
#include "config.h"
#include "netban.h"
#include "network.h"

#include <base/dbg.h>
#include <base/hash_ctxt.h>
#include <base/log.h>
#include <base/math.h>
#include <base/net.h>
#include <base/secure.h>
#include <base/time.h>

#include <engine/shared/compression.h>
#include <engine/shared/packer.h>
#include <engine/shared/protocol.h>
#include <engine/shared/worker_threads.h>

#include <algorithm>
#include <limits>

const int g_DummyMapCrc = 0x6AF73DAF;
const unsigned char g_aDummyMapData[] = {
	0x44, 0x41, 0x54, 0x41, 0x04, 0x00, 0x00, 0x00, 0x10, 0x01, 0x00, 0x00,
	0xF4, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
	0x02, 0x00, 0x00, 0x00, 0xAC, 0x00, 0x00, 0x00, 0x1C, 0x00, 0x00, 0x00,
	0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
	0x05, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x24, 0x00, 0x00, 0x00, 0x68, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x0E, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00,
	0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x1C, 0x00, 0x00, 0x00,
	0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x3C, 0x00, 0x00, 0x00,
	0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
	0x01, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00,
	0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
	0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
	0x01, 0x00, 0x05, 0x00, 0x3C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00,
	0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00, 0xFF, 0x00, 0x00, 0x00,
	0xFF, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
	0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x00, 0x00, 0x00, 0x78, 0x9C, 0x63, 0x64,
	0x60, 0x60, 0x60, 0x44, 0xC2, 0x00, 0x00, 0x38, 0x00, 0x05, 0x78, 0x9C,
	0x63, 0x64, 0x60, 0x60, 0x60, 0x44, 0xC2, 0x00, 0x00, 0x38, 0x00, 0x05};

bool CNetServer::Open(NETADDR BindAddr, CNetBan *pNetBan, int MaxClients, int MaxClientsPerIp)
{
	// zero out the whole structure
	this->~CNetServer();
	new(this) CNetServer{};

	// open socket
	m_Socket = net_udp_create(BindAddr);
	if(!m_Socket)
		return false;

	m_Address = BindAddr;
	m_pNetBan = pNetBan;

	m_vSlots = std::vector<CSlot>(std::clamp(MaxClients, 1, (int)NET_MAX_CLIENTS));
	m_MaxClientsPerIp = MaxClientsPerIp;

	m_VConnNum = 0;
	m_VConnFirst = 0;

	secure_random_fill(m_aSecurityTokenSeed, sizeof(m_aSecurityTokenSeed));

	for(auto &Slot : m_vSlots)
		Slot.m_Connection.Init(m_Socket, true);
	for(size_t Slot = 0; Slot < m_vSlots.size(); Slot++)
		m_FreeSlots.insert(Slot);

	return true;
}

int CNetServer::SetCallbacks(NETFUNC_NEWCLIENT pfnNewClient, NETFUNC_DELCLIENT pfnDelClient, void *pUser)
{
	m_pfnNewClient = pfnNewClient;
	m_pfnDelClient = pfnDelClient;
	m_pUser = pUser;
	return 0;
}

int CNetServer::SetCallbacks(NETFUNC_NEWCLIENT pfnNewClient, NETFUNC_NEWCLIENT_NOAUTH pfnNewClientNoAuth, NETFUNC_CLIENTREJOIN pfnClientRejoin, NETFUNC_DELCLIENT pfnDelClient, void *pUser)
{
	m_pfnNewClient = pfnNewClient;
	m_pfnNewClientNoAuth = pfnNewClientNoAuth;
	m_pfnClientRejoin = pfnClientRejoin;
	m_pfnDelClient = pfnDelClient;
	m_pUser = pUser;
	return 0;
}

void CNetServer::Close()
{
	if(!m_Socket)
	{
		return;
	}
	m_Receiver.Stop();
	net_udp_close(m_Socket);
	m_Socket = nullptr;
}

void CNetServer::Drop(int ClientId, const char *pReason)
{
	// TODO: insert lots of checks here

	if(m_pfnDelClient)
		m_pfnDelClient(ClientId, pReason, m_pUser);

	OnSlotFreed(ClientId);
	m_vSlots[ClientId].m_Connection.Disconnect(pReason);
}

void CNetServer::Update()
{
	m_NumRecvPackets = 0;

	const int64_t Now = time_get();
	if(Now > m_BudgetStart + time_freq())
	{
		m_BudgetStart = Now;
		m_NumPreConnDecompress = 0;
		m_NumBanReplies = 0;
	}

	const bool ManyClients = MaxClients() > NET_DEFAULT_MAX_CLIENTS;
	if(ManyClients && Now < m_LastConnectionUpdate + time_freq() / 100)
		return;
	m_LastConnectionUpdate = Now;

	const int NumParts = ManyClients ? 4 : 1;
	int NumDropsLeft = ManyClients ? 8 : MaxClients();
	m_ConnectionUpdatePart = (m_ConnectionUpdatePart + 1) % NumParts;
	for(int i = MaxClients() * m_ConnectionUpdatePart / NumParts; i < MaxClients() * (m_ConnectionUpdatePart + 1) / NumParts; i++)
	{
		m_vSlots[i].m_Connection.Update();
		if(NumDropsLeft > 0 &&
			m_vSlots[i].m_Connection.State() == CNetConnection::EState::ERROR &&
			(!m_vSlots[i].m_Connection.m_TimeoutProtected ||
				!m_vSlots[i].m_Connection.m_TimeoutSituation))
		{
			Drop(i, m_vSlots[i].m_Connection.ErrorString());
			NumDropsLeft--;
		}
	}
}

void CNetServer::EndFlushBatch()
{
	m_FlushBatch = false;
	for(int ClientId = 0; ClientId < MaxClients(); ClientId++)
	{
		if(!m_aFlushPending[ClientId])
			continue;
		m_aFlushPending[ClientId] = false;
		if(m_vSlots[ClientId].m_Connection.State() == CNetConnection::EState::ONLINE)
			m_vSlots[ClientId].m_Connection.Flush();
	}
}

SECURITY_TOKEN CNetServer::GetGlobalToken()
{
	static const NETADDR NULL_ADDR = {0};
	return GetToken(NULL_ADDR);
}
SECURITY_TOKEN CNetServer::GetToken(const NETADDR &Addr)
{
	SHA256_CTX Sha256;
	sha256_init(&Sha256);
	sha256_update(&Sha256, (unsigned char *)m_aSecurityTokenSeed, sizeof(m_aSecurityTokenSeed));
	sha256_update(&Sha256, (unsigned char *)&Addr, 20); // omit port, bad idea!

	SECURITY_TOKEN SecurityToken = ToSecurityToken(sha256_finish(&Sha256).data);

	if(SecurityToken == NET_SECURITY_TOKEN_UNKNOWN ||
		SecurityToken == NET_SECURITY_TOKEN_UNSUPPORTED)
		SecurityToken = 1;

	return SecurityToken;
}

SECURITY_TOKEN CNetServer::GetVanillaToken(const NETADDR &Addr)
{
	// vanilla token/gametick shouldn't be negative
	return absolute(GetToken(Addr));
}

void CNetServer::SendControl(NETADDR &Addr, int ControlMsg, const void *pExtra, int ExtraSize, SECURITY_TOKEN SecurityToken)
{
	CNetBase::SendControlMsg(m_Socket, &Addr, 0, ControlMsg, pExtra, ExtraSize, SecurityToken);
}

const std::vector<int> &CNetServer::ClientsWithAddr(const NETADDR &Addr) const
{
	static const std::vector<int> s_vNoClients;
	NETADDR Ip = Addr;
	Ip.port = 0;
	const auto SlotsByIp = m_SlotsByIp.find(Ip);
	return SlotsByIp == m_SlotsByIp.end() ? s_vNoClients : SlotsByIp->second;
}

int CNetServer::NumClientsWithAddr(const NETADDR &Addr) const
{
	return std::ranges::count_if(ClientsWithAddr(Addr), [this](int Slot) {
		const CNetConnection &Connection = m_vSlots[Slot].m_Connection;
		return Connection.State() != CNetConnection::EState::ERROR || (Connection.m_TimeoutProtected && Connection.m_TimeoutSituation);
	});
}

bool CNetServer::HasTimedOutClientWithAddr(const NETADDR &Addr) const
{
	return std::ranges::any_of(ClientsWithAddr(Addr), [this](int Slot) {
		const CNetConnection &Connection = m_vSlots[Slot].m_Connection;
		return Connection.State() == CNetConnection::EState::ERROR && Connection.m_TimeoutProtected && Connection.m_TimeoutSituation;
	});
}

bool CNetServer::Connlimit(NETADDR Addr)
{
	int64_t Now = time_get();
	int Oldest = 0;

	for(int i = 0; i < NET_CONNLIMIT_IPS; ++i)
	{
		if(!net_addr_comp_noport(&m_aSpamConns[i].m_Addr, &Addr))
		{
			m_aSpamConns[i].m_LastSeen = Now;
			if(m_aSpamConns[i].m_Time > Now - time_freq() * g_Config.m_SvConnlimitTime)
			{
				if(m_aSpamConns[i].m_Conns >= g_Config.m_SvConnlimit)
					return true;
			}
			else
			{
				m_aSpamConns[i].m_Time = Now;
				m_aSpamConns[i].m_Conns = 0;
			}
			m_aSpamConns[i].m_Conns++;
			return false;
		}

		if(m_aSpamConns[i].m_LastSeen < m_aSpamConns[Oldest].m_LastSeen)
			Oldest = i;
	}

	m_aSpamConns[Oldest].m_Addr = Addr;
	m_aSpamConns[Oldest].m_Time = Now;
	m_aSpamConns[Oldest].m_LastSeen = Now;
	m_aSpamConns[Oldest].m_Conns = 1;
	return false;
}

int CNetServer::TryAcceptClient(NETADDR &Addr, SECURITY_TOKEN SecurityToken, int Slot, bool VanillaAuth, bool Sixup, SECURITY_TOKEN Token)
{
	if(Sixup && !g_Config.m_SvSixup)
	{
		const char aMsg[] = "0.7 connections are not accepted at this time";
		CNetBase::SendControlMsg(m_Socket, &Addr, 0, NET_CTRLMSG_CLOSE, aMsg, sizeof(aMsg), SecurityToken, Sixup);
		return -1; // failed to add client?
	}

	const bool Reconnect = Slot != -1;

	if(Connlimit(Addr))
	{
		if(!Reconnect)
		{
			const char aMsg[] = "Too many connections in a short time";
			CNetBase::SendControlMsg(m_Socket, &Addr, 0, NET_CTRLMSG_CLOSE, aMsg, sizeof(aMsg), SecurityToken, Sixup);
		}
		return -1; // failed to add client
	}

	if(Reconnect)
	{
		if(g_Config.m_Debug)
			dbg_msg("security", "client %d reconnect", Slot);
	}
	else
	{
		// check for sv_max_clients_per_ip
		if(NumClientsWithAddr(Addr) + 1 > m_MaxClientsPerIp + (HasTimedOutClientWithAddr(Addr) ? 1 : 0))
		{
			char aBuf[128];
			str_format(aBuf, sizeof(aBuf), "Only %d players with the same IP are allowed", m_MaxClientsPerIp);
			CNetBase::SendControlMsg(m_Socket, &Addr, 0, NET_CTRLMSG_CLOSE, aBuf, str_length(aBuf) + 1, SecurityToken, Sixup);
			return -1; // failed to add client
		}

		if(m_FreeSlots.empty())
		{
			const char aFullMsg[] = "This server is full";
			CNetBase::SendControlMsg(m_Socket, &Addr, 0, NET_CTRLMSG_CLOSE, aFullMsg, sizeof(aFullMsg), SecurityToken, Sixup);

			return -1; // failed to add client
		}
		Slot = *m_FreeSlots.begin();
		OnSlotUsed(Slot, Addr);
	}

	// init connection slot
	m_vSlots[Slot].m_Connection.DirectInit(Addr, SecurityToken, Token, Sixup);

	if(VanillaAuth)
	{
		// client sequence is unknown if the auth was done
		// connection-less
		m_vSlots[Slot].m_Connection.SetUnknownSeq();
		// correct sequence
		m_vSlots[Slot].m_Connection.SetSequence(6);
	}

	if(g_Config.m_Debug)
	{
		dbg_msg("security", "client accepted %s", m_vSlots[Slot].m_Connection.PeerAddressString(true).data());
	}

	if(Reconnect)
		m_pfnClientRejoin(Slot, m_pUser, Sixup, VanillaAuth);
	else if(VanillaAuth)
		m_pfnNewClientNoAuth(Slot, m_pUser);
	else
		m_pfnNewClient(Slot, m_pUser, Sixup);

	return Slot; // done
}

void CNetServer::SendMsgs(NETADDR &Addr, const CPacker **ppMsgs, int Num)
{
	dbg_assert(Num > 0 && Num <= NET_MAX_PACKET_CHUNKS, "Number of messages invalid: %d", Num);

	CNetPacketConstruct Construct;
	mem_zero(&Construct, sizeof(Construct));
	unsigned char *pChunkData = &Construct.m_aChunkData[Construct.m_DataSize];

	for(int i = 0; i < Num; i++)
	{
		const CPacker *pMsg = ppMsgs[i];
		CNetChunkHeader Header;
		Header.m_Flags = NET_CHUNKFLAG_VITAL;
		Header.m_Size = pMsg->Size();
		Header.m_Sequence = i + 1;
		pChunkData = Header.Pack(pChunkData);
		mem_copy(pChunkData, pMsg->Data(), pMsg->Size());
		pChunkData += pMsg->Size();
		Construct.m_NumChunks++;
	}

	Construct.m_DataSize = (int)(pChunkData - Construct.m_aChunkData);
	CNetBase::SendPacket(m_Socket, &Addr, &Construct, NET_SECURITY_TOKEN_UNSUPPORTED);
}

// connection-less msg packet without token-support
void CNetServer::OnPreConnMsg(NETADDR &Addr, CNetPacketConstruct &Packet, int Slot)
{
	bool IsCtrl = Packet.m_Flags & NET_PACKETFLAG_CONTROL;
	int CtrlMsg = Packet.m_aChunkData[0];
	const bool NewAuthOrRejoin = Slot == -1 || m_vSlots[Slot].m_Connection.SecurityToken() == NET_SECURITY_TOKEN_UNKNOWN ||
				     (IsCtrl && m_vSlots[Slot].m_Connection.SecurityToken() == NET_SECURITY_TOKEN_UNSUPPORTED);
	if(!NewAuthOrRejoin)
		return;

	if(IsCtrl && CtrlMsg == NET_CTRLMSG_CONNECT)
	{
		if(g_Config.m_SvVanillaAntiSpoof && g_Config.m_Password[0] == '\0')
		{
			const int64_t Now = time_get();
			if(Now > m_VConnFirst + time_freq())
			{
				m_VConnFirst = Now;
				m_VConnNum = 0;
			}
			m_VConnNum++;

			// The handshake below goes to an address that is not verified yet and is
			// larger than the connect asking for it.
			if(g_Config.m_SvVanConnRepliesPerSecond != 0 &&
				m_VConnNum > g_Config.m_SvVanConnRepliesPerSecond)
			{
				return;
			}

			// detect flooding
			const bool Flooding = g_Config.m_SvVanConnPerSecond != 0 &&
					      m_VConnNum > g_Config.m_SvVanConnPerSecond;
			if(g_Config.m_Debug && Flooding)
			{
				dbg_msg("security", "vanilla connection flooding detected");
			}

			if(Slot != -1)
			{
				if(g_Config.m_Debug)
					dbg_msg("security", "client %d wants to reconnect (vanilla)", Slot);

				// Invalidate token for this connection to accept token in `NETMSG_INPUT` later
				m_vSlots[Slot].m_Connection.m_SecurityToken = NET_SECURITY_TOKEN_UNKNOWN;
			}

			// simulate accept
			SendControl(Addr, NET_CTRLMSG_CONNECTACCEPT, nullptr, 0, NET_SECURITY_TOKEN_UNSUPPORTED);

			// Begin vanilla compatible token handshake
			// The idea is to pack a security token in the gametick
			// parameter of NETMSG_SNAPEMPTY. The Client then will
			// return the token/gametick in NETMSG_INPUT, allowing
			// us to validate the token.
			// https://github.com/eeeee/ddnet/commit/b8e40a244af4e242dc568aa34854c5754c75a39a

			// Before we can send NETMSG_SNAPEMPTY, the client needs
			// to load a map, otherwise it might crash. The map
			// should be as small as is possible and directly available
			// to the client. Therefore a dummy map is sent in the same
			// packet. To reduce the traffic we'll fallback to a default
			// map if there are too many connection attempts at once.

			// send mapchange + map data + con_ready + 3 x empty snap (with token)
			CPacker MapChangeMsg;
			MapChangeMsg.Reset();
			MapChangeMsg.AddInt((NETMSG_MAP_CHANGE << 1) | 1);
			if(Flooding)
			{
				// Fallback to dm1
				MapChangeMsg.AddString("dm1", 0);
				MapChangeMsg.AddInt(0xf2159e6e);
				MapChangeMsg.AddInt(5805);
			}
			else
			{
				// dummy map
				MapChangeMsg.AddString("dummy", 0);
				MapChangeMsg.AddInt(g_DummyMapCrc);
				MapChangeMsg.AddInt(sizeof(g_aDummyMapData));
			}

			CPacker MapDataMsg;
			MapDataMsg.Reset();
			MapDataMsg.AddInt((NETMSG_MAP_DATA << 1) | 1);
			if(Flooding)
			{
				// send empty map data to keep 0.6.4 support
				MapDataMsg.AddInt(1); // last chunk
				MapDataMsg.AddInt(0); // crc
				MapDataMsg.AddInt(0); // chunk index
				MapDataMsg.AddInt(0); // map size
				// no map data
			}
			else
			{
				// send dummy map data
				MapDataMsg.AddInt(1); // last chunk
				MapDataMsg.AddInt(g_DummyMapCrc); // crc
				MapDataMsg.AddInt(0); // chunk index
				MapDataMsg.AddInt(sizeof(g_aDummyMapData)); // map size
				MapDataMsg.AddRaw(g_aDummyMapData, sizeof(g_aDummyMapData)); // map data
			}

			CPacker ConReadyMsg;
			ConReadyMsg.Reset();
			ConReadyMsg.AddInt((NETMSG_CON_READY << 1) | 1);

			CPacker SnapEmptyMsg;
			SnapEmptyMsg.Reset();
			SnapEmptyMsg.AddInt((NETMSG_SNAPEMPTY << 1) | 1);
			SECURITY_TOKEN SecurityToken = GetVanillaToken(Addr);
			SnapEmptyMsg.AddInt(SecurityToken);
			SnapEmptyMsg.AddInt(SecurityToken + 1);

			// send all chunks/msgs in one packet
			const CPacker *apMsgs[] = {&MapChangeMsg, &MapDataMsg, &ConReadyMsg,
				&SnapEmptyMsg, &SnapEmptyMsg, &SnapEmptyMsg};
			SendMsgs(Addr, apMsgs, std::size(apMsgs));
		}
		else
		{
			// accept client directly
			SendControl(Addr, NET_CTRLMSG_CONNECTACCEPT, nullptr, 0, NET_SECURITY_TOKEN_UNSUPPORTED);

			TryAcceptClient(Addr, NET_SECURITY_TOKEN_UNSUPPORTED, Slot);
		}
	}
	else if(!IsCtrl && g_Config.m_SvVanillaAntiSpoof && g_Config.m_Password[0] == '\0')
	{
		// the chunk header is two bytes, three for vital chunks
		if(Packet.m_DataSize < 2)
		{
			return;
		}
		CNetChunkHeader Header;
		unsigned char *pData = Header.Unpack(Packet.m_aChunkData);
		const int Remaining = Packet.m_DataSize - (int)(pData - Packet.m_aChunkData);
		if(Remaining < 0)
		{
			return;
		}
		CUnpacker Unpacker;
		Unpacker.Reset(pData, std::min(Header.m_Size, Remaining));
		int Msg = Unpacker.GetInt() >> 1;

		if(Msg == NETMSG_INPUT)
		{
			SECURITY_TOKEN SecurityToken = Unpacker.GetInt();
			if(SecurityToken == GetVanillaToken(Addr))
			{
				if(g_Config.m_Debug)
					dbg_msg("security", "new client (vanilla handshake)");
				// try to accept client skipping auth state
				TryAcceptClient(Addr, NET_SECURITY_TOKEN_UNSUPPORTED, Slot, true);
			}
			else if(g_Config.m_Debug)
			{
				dbg_msg("security", "invalid token (vanilla handshake)");
			}
		}
		else
		{
			if(g_Config.m_Debug)
			{
				dbg_msg("security", "invalid preconn msg %d", Msg);
			}
		}
	}
}

void CNetServer::OnTokenCtrlMsg(NETADDR &Addr, int ControlMsg, const CNetPacketConstruct &Packet, int Slot)
{
	if(ControlMsg == NET_CTRLMSG_CONNECT)
	{
		// response connection request with token
		SECURITY_TOKEN Token = GetToken(Addr);
		SendControl(Addr, NET_CTRLMSG_CONNECTACCEPT, SECURITY_TOKEN_MAGIC, sizeof(SECURITY_TOKEN_MAGIC), Token);

		if(g_Config.m_Debug && Slot != -1)
			dbg_msg("security", "client %d wants to reconnect (ddnet)", Slot);
	}
	else if(ControlMsg == NET_CTRLMSG_ACCEPT)
	{
		SECURITY_TOKEN Token = ToSecurityToken(&Packet.m_aChunkData[1]);
		if(Token == GetToken(Addr))
		{
			// correct token
			// try to accept client
			if(g_Config.m_Debug)
				dbg_msg("security", "new client (ddnet token)");
			TryAcceptClient(Addr, Token, Slot);
		}
		else
		{
			// invalid token
			if(g_Config.m_Debug)
				dbg_msg("security", "invalid token");
		}
	}
}

int CNetServer::OnSixupCtrlMsg(NETADDR &Addr, CNetChunk *pChunk, int ControlMsg, const CNetPacketConstruct &Packet, SECURITY_TOKEN &ResponseToken, SECURITY_TOKEN Token, int Slot)
{
	if(Packet.m_DataSize < 1 + (int)sizeof(SECURITY_TOKEN))
		return 0; // silently ignore

	ResponseToken = ToSecurityToken(Packet.m_aChunkData + 1);

	if(ControlMsg == protocol7::NET_CTRLMSG_TOKEN)
	{
		if(g_Config.m_Debug && Slot != -1)
			dbg_msg("security", "client %d wants to reconnect (0.7)", Slot);

		if(Packet.m_DataSize >= (int)NET_TOKENREQUEST_DATASIZE)
		{
			SendTokenSixup(Addr, ResponseToken);
			return 0;
		}

		// Is this behaviour safe to rely on?
		pChunk->m_Flags = 0;
		pChunk->m_ClientId = -1;
		pChunk->m_Address = Addr;
		pChunk->m_DataSize = 0;
		return 1;
	}
	else if(ControlMsg == NET_CTRLMSG_CONNECT)
	{
		SECURITY_TOKEN MyToken = GetToken(Addr);
		unsigned char aToken[sizeof(SECURITY_TOKEN)];
		mem_copy(aToken, &MyToken, sizeof(aToken));

		CNetBase::SendControlMsg(m_Socket, &Addr, 0, NET_CTRLMSG_CONNECTACCEPT, aToken, sizeof(aToken), ResponseToken, true);
		if(Token == MyToken)
			TryAcceptClient(Addr, ResponseToken, Slot, false, true, Token);
	}

	return 0;
}

int CNetServer::GetClientSlot(const NETADDR &Addr)
{
	const auto SlotByAddr = m_SlotsByAddr.find(Addr);
	if(SlotByAddr == m_SlotsByAddr.end())
		return -1;

	const CNetConnection::EState State = m_vSlots[SlotByAddr->second].m_Connection.State();
	return State != CNetConnection::EState::OFFLINE && State != CNetConnection::EState::ERROR ? SlotByAddr->second : -1;
}

void CNetServer::OnSlotUsed(int Slot, const NETADDR &Addr)
{
	NETADDR Ip = Addr;
	Ip.port = 0;
	m_FreeSlots.erase(Slot);
	m_SlotsByAddr[Addr] = Slot;
	m_SlotsByIp[Ip].push_back(Slot);
}

void CNetServer::OnSlotFreed(int Slot)
{
	if(m_FreeSlots.contains(Slot))
		return;

	NETADDR Ip = *ClientAddr(Slot);
	const auto SlotByAddr = m_SlotsByAddr.find(Ip);
	if(SlotByAddr != m_SlotsByAddr.end() && SlotByAddr->second == Slot)
		m_SlotsByAddr.erase(SlotByAddr);

	Ip.port = 0;
	const auto SlotsByIp = m_SlotsByIp.find(Ip);
	std::erase(SlotsByIp->second, Slot);
	if(SlotsByIp->second.empty())
		m_SlotsByIp.erase(SlotsByIp);
	m_FreeSlots.insert(Slot);
}

static bool IsDDNetControlMsg(const CNetPacketConstruct *pPacket)
{
	if(!(pPacket->m_Flags & NET_PACKETFLAG_CONTROL) || pPacket->m_DataSize < 1)
	{
		return false;
	}
	if(pPacket->m_aChunkData[0] == NET_CTRLMSG_CONNECT && pPacket->m_DataSize >= (int)(1 + sizeof(SECURITY_TOKEN_MAGIC) + sizeof(SECURITY_TOKEN)) && mem_comp(&pPacket->m_aChunkData[1], SECURITY_TOKEN_MAGIC, sizeof(SECURITY_TOKEN_MAGIC)) == 0)
	{
		// DDNet CONNECT
		return true;
	}
	if(pPacket->m_aChunkData[0] == NET_CTRLMSG_ACCEPT && pPacket->m_DataSize >= 1 + (int)sizeof(SECURITY_TOKEN))
	{
		// DDNet ACCEPT
		return true;
	}
	return false;
}

void CNetServer::StartReceiver()
{
	constexpr int BufferSize = 8 * 1024 * 1024;
	if(!net_set_buffer_size(m_Socket, BufferSize))
	{
		log_warn("server", "The operating system does not allow large socket buffers, packets can get lost if there are many players. "
				   "Increase the limits to %d bytes, on Linux these are net.core.rmem_max and net.core.wmem_max.",
			BufferSize);
	}
	m_Receiver.Start(m_Socket);
}

void CNetServer::Wait(std::chrono::nanoseconds Duration)
{
	if(HasReceiver())
		m_Receiver.Wait(Duration);
	else
		net_socket_read_wait(m_Socket, Duration);
}

void CNetServer::HandleParallel(CWorkerThreads &WorkerThreads, const FCanHandleChunk &CanHandleChunk, const FHandleChunk &HandleChunk)
{
	m_vHasUnhandledPacket.assign(MaxClients() + 1, false);
	m_vNumReceivedChunks.assign(MaxClients() + 1, 0);
	m_vHasUnhandledPacket[MaxClients()] = true;

	m_Receiver.TakePackets(m_ReceivedPackets);
	m_NextReceivedPacket = 0;
	const std::vector<CReceivedPackets::CPacket> &vPackets = m_ReceivedPackets.m_vPackets;
	m_vReceivedPacketSlots.resize(vPackets.size());
	m_vIsReceivedPacketHandled.assign(vPackets.size(), false);
	WorkerThreads.Run(vPackets.size(), 64, [&](int First, int Last, int Thread) {
		for(int i = First; i < Last; i++)
		{
			const int Slot = GetClientSlot(vPackets[i].m_Addr);
			m_vReceivedPacketSlots[i] = Slot == -1 ? MaxClients() : Slot;
		}
	});

	const int MaxPackets = g_Config.m_SvMaxPacketsPerRecv == 0 ? std::numeric_limits<int>::max() : g_Config.m_SvMaxPacketsPerRecv;
	const int MaxClientChunks = MaxPackets / 8 + 1;
	m_RecvDeadline = time_get_impl() + time_freq() / 20;

	constexpr int NumGroups = 64;
	const int ChunkSize = vPackets.size() <= 64 ? NumGroups : 1;
	WorkerThreads.Run(NumGroups, ChunkSize, [&](int First, int Last, int Thread) {
		for(size_t i = 0; i < vPackets.size(); i++)
		{
			const int Slot = m_vReceivedPacketSlots[i];
			if(Slot % NumGroups < First || Slot % NumGroups >= Last)
				continue;
			const bool IsClient = Slot != MaxClients();
			unsigned char *pData = &m_ReceivedPackets.m_vData[vPackets[i].m_Offset];
			const int Flags = CNetBase::UnpackPacketFlags(pData, vPackets[i].m_Size).value_or(NET_PACKETFLAG_CONNLESS);
			m_vNumReceivedChunks[Slot] += IsClient && (Flags & NET_PACKETFLAG_CONNLESS) == 0 ? std::max<int>(pData[2], 1) : 1;
			const bool TooMany = m_vNumReceivedChunks[Slot] > (IsClient ? MaxClientChunks : MaxPackets);
			if(!TooMany && m_vHasUnhandledPacket[Slot])
				continue;
			if(TooMany || HandlePacketParallel(vPackets[i], Slot, CanHandleChunk, HandleChunk))
				m_vIsReceivedPacketHandled[i] = true;
			else
				m_vHasUnhandledPacket[Slot] = true;
		}
	});
}

bool CNetServer::HandlePacketParallel(const CReceivedPackets::CPacket &Packet, int Slot, const FCanHandleChunk &CanHandleChunk, const FHandleChunk &HandleChunk)
{
	CNetConnection &Connection = m_vSlots[Slot].m_Connection;
	if(Connection.State() != CNetConnection::EState::ONLINE ||
		Connection.m_Sixup ||
		Connection.SecurityToken() == NET_SECURITY_TOKEN_UNKNOWN)
	{
		return false;
	}

	NETADDR Addr = Packet.m_Addr;
	char aBanInfo[128];
	if(NetBan() && NetBan()->IsBanned(&Addr, aBanInfo, sizeof(aBanInfo)))
		return false;

	CNetPacketConstruct Construct;
	bool Sixup = false;
	SECURITY_TOKEN Token = NET_SECURITY_TOKEN_UNKNOWN;
	SECURITY_TOKEN ResponseToken;
	if(CNetBase::UnpackPacket(&m_ReceivedPackets.m_vData[Packet.m_Offset], Packet.m_Size, &Construct, Sixup, true, &Token, &ResponseToken, nullptr) != 0 ||
		Sixup ||
		(Construct.m_Flags & (NET_PACKETFLAG_CONNLESS | NET_PACKETFLAG_CONTROL)) != 0 ||
		Construct.m_NumChunks != 1 ||
		Construct.m_DataSize < 2)
	{
		return false;
	}

	CNetChunkHeader Header;
	const unsigned char *pData = Header.Unpack(Construct.m_aChunkData);
	if((Header.m_Flags & NET_CHUNKFLAG_VITAL) != 0 || pData + Header.m_Size > Construct.m_aChunkData + Construct.m_DataSize)
		return false;

	CNetChunk Chunk;
	Chunk.m_ClientId = Slot;
	Chunk.m_Address = Addr;
	Chunk.m_Flags = Header.m_Flags;
	Chunk.m_DataSize = Header.m_Size;
	Chunk.m_pData = pData;
	if(!CanHandleChunk(Chunk))
		return false;

	if(Connection.Feed(&Construct, &Addr, Token, ResponseToken) &&
		pData + Header.m_Size <= Construct.m_aChunkData + Construct.m_DataSize)
	{
		HandleChunk(Chunk, Packet.m_Time);
	}
	return true;
}

int CNetServer::RecvPacket(NETADDR *pAddr, unsigned char **ppData)
{
	if(!HasReceiver())
	{
		m_RecvTime = time_get();
		return net_udp_recv(m_Socket, pAddr, ppData);
	}

	while(m_NextReceivedPacket < m_ReceivedPackets.m_vPackets.size())
	{
		const size_t Index = m_NextReceivedPacket++;
		if(m_vIsReceivedPacketHandled[Index])
			continue;
		const CReceivedPackets::CPacket &Packet = m_ReceivedPackets.m_vPackets[Index];
		m_RecvTime = Packet.m_Time;
		*pAddr = Packet.m_Addr;
		*ppData = &m_ReceivedPackets.m_vData[Packet.m_Offset];
		return Packet.m_Size;
	}
	return 0;
}

/*
	TODO: chopp up this function into smaller working parts
*/
int CNetServer::Recv(CNetChunk *pChunk, SECURITY_TOKEN *pResponseToken)
{
	while(true)
	{
		// Unpack next chunk from stored packet if available
		if(m_PacketChunkUnpacker.UnpackNextChunk(pChunk))
		{
			// Only return the pending packet if the client is
			// still available, the caller might have dropped them
			// in response to the previous chunk.
			if(m_vSlots[pChunk->m_ClientId].m_Connection.State() != CNetConnection::EState::OFFLINE)
			{
				return 1;
			}
			else
			{
				m_PacketChunkUnpacker.Reset();
			}
		}

		// Stop draining the socket once this batch's budget is used up, otherwise traffic
		// arriving faster than it can be processed keeps this loop from ever returning.
		if(HasReceiver() ? time_get_impl() > m_RecvDeadline : g_Config.m_SvMaxPacketsPerRecv != 0 && m_NumRecvPackets >= g_Config.m_SvMaxPacketsPerRecv)
		{
			break;
		}

		// TODO: empty the recvinfo
		NETADDR Addr;
		unsigned char *pData;
		int Bytes = RecvPacket(&Addr, &pData);

		// no more packets for now
		if(Bytes <= 0)
			break;
		m_NumRecvPackets++;

		// check if we just should drop the packet
		char aBuf[128];
		if(NetBan() && NetBan()->IsBanned(&Addr, aBuf, sizeof(aBuf)))
		{
			// Banned, reply with a message. Rate limited, unlimited replies would
			// make a banned flooder cost more to handle than an unbanned one.
			if(g_Config.m_SvBanRepliesPerSecond == 0 || m_NumBanReplies < g_Config.m_SvBanRepliesPerSecond)
			{
				m_NumBanReplies++;
				CNetBase::SendControlMsg(m_Socket, &Addr, 0, NET_CTRLMSG_CLOSE, aBuf, str_length(aBuf) + 1, NET_SECURITY_TOKEN_UNSUPPORTED);
			}
			continue;
		}

		// Check size and unpack packet flags early so we can determine the sixup
		// state correctly for connection-oriented packets before unpacking them.
		std::optional<int> Flags = CNetBase::UnpackPacketFlags(pData, Bytes);
		if(!Flags)
		{
			continue;
		}

		SECURITY_TOKEN Token;
		int Slot = (*Flags & NET_PACKETFLAG_CONNLESS) == 0 ? GetClientSlot(Addr) : -1;
		bool Sixup = Slot != -1 && m_vSlots[Slot].m_Connection.m_Sixup;

		// Decompressing costs far more than everything else done per packet, so only do it
		// for packets that can still turn out to be authentic. In 0.7 the security token is
		// in the packet header and is compared first. In 0.6 it is inside the payload, so
		// packets from addresses without a connection can only be attributed after decoding;
		// the vanilla anti-spoof handshake is the only legitimate one and gets a budget.
		bool AllowDecompression;
		if(Slot == -1)
		{
			AllowDecompression =
				g_Config.m_SvVanillaAntiSpoof &&
				g_Config.m_Password[0] == '\0' &&
				(g_Config.m_SvPreConnDecompressPerSecond == 0 ||
					m_NumPreConnDecompress < g_Config.m_SvPreConnDecompressPerSecond);
		}
		else if(Sixup)
		{
			AllowDecompression =
				Bytes >= NET_PACKETHEADERSIZE + (int)sizeof(SECURITY_TOKEN) &&
				ToSecurityToken(pData + NET_PACKETHEADERSIZE) == m_vSlots[Slot].m_Connection.m_Token;
		}
		else
		{
			AllowDecompression = true;
		}

		bool Decompressed = false;
		const int UnpackResult = CNetBase::UnpackPacket(pData, Bytes, &m_RecvBuffer, Sixup, AllowDecompression, &Token, pResponseToken, &Decompressed);
		if(Slot == -1 && Decompressed)
		{
			m_NumPreConnDecompress++;
		}

		if(UnpackResult != 0)
		{
			continue;
		}

		if(m_RecvBuffer.m_Flags & NET_PACKETFLAG_CONNLESS)
		{
			if(Sixup && Token != GetToken(Addr) && Token != GetGlobalToken())
			{
				continue;
			}

			pChunk->m_Flags = NETSENDFLAG_CONNLESS;
			pChunk->m_ClientId = -1;
			pChunk->m_Address = Addr;
			pChunk->m_DataSize = m_RecvBuffer.m_DataSize;
			pChunk->m_pData = m_RecvBuffer.m_aChunkData;
			if(m_RecvBuffer.m_Flags & NET_PACKETFLAG_EXTENDED)
			{
				pChunk->m_Flags |= NETSENDFLAG_EXTENDED;
				mem_copy(pChunk->m_aExtraData, m_RecvBuffer.m_aExtraData, sizeof(pChunk->m_aExtraData));
			}
			return 1;
		}
		else // connection-oriented packet
		{
			const bool Control = (m_RecvBuffer.m_Flags & NET_PACKETFLAG_CONTROL) != 0;
			if(Sixup && Control)
			{
				// got 0.7 control msg
				if(OnSixupCtrlMsg(Addr, pChunk, m_RecvBuffer.m_aChunkData[0], m_RecvBuffer, *pResponseToken, Token, Slot) == 1)
					return 1;
			}
			else if(IsDDNetControlMsg(&m_RecvBuffer) && Control)
			{
				// got ddnet control msg
				OnTokenCtrlMsg(Addr, m_RecvBuffer.m_aChunkData[0], m_RecvBuffer, Slot);
			}
			else
			{
				// got connection-less ctrl or sys msg
				OnPreConnMsg(Addr, m_RecvBuffer, Slot);
			}

			if(Slot != -1 && m_vSlots[Slot].m_Connection.Feed(&m_RecvBuffer, &Addr, Token, *pResponseToken))
			{
				if(!Control && m_RecvBuffer.m_DataSize > 0 && m_RecvBuffer.m_NumChunks > 0)
				{
					m_PacketChunkUnpacker.FeedPacket(Addr, m_RecvBuffer, &m_vSlots[Slot].m_Connection, Slot);
				}
			}
		}
	}
	return 0;
}

int CNetServer::Send(CNetChunk *pChunk)
{
	pChunk->AssertSizeSanity();

	if(pChunk->m_Flags & NETSENDFLAG_CONNLESS)
	{
		// send connectionless packet
		CNetBase::SendPacketConnless(m_Socket, &pChunk->m_Address, pChunk->m_pData, pChunk->m_DataSize,
			pChunk->m_Flags & NETSENDFLAG_EXTENDED, pChunk->m_aExtraData);
	}
	else
	{
		int Flags = 0;
		dbg_assert(
			pChunk->m_ClientId >= 0 && pChunk->m_ClientId < MaxClients(),
			"Invalid pChunk->m_ClientId: %d",
			pChunk->m_ClientId);

		if(pChunk->m_Flags & NETSENDFLAG_VITAL)
			Flags = NET_CHUNKFLAG_VITAL;

		if(m_vSlots[pChunk->m_ClientId].m_Connection.QueueChunk(Flags, pChunk->m_DataSize, pChunk->m_pData) == 0)
		{
			if(pChunk->m_Flags & NETSENDFLAG_FLUSH)
			{
				if(m_FlushBatch)
					m_aFlushPending[pChunk->m_ClientId] = true;
				else
					m_vSlots[pChunk->m_ClientId].m_Connection.Flush();
			}
		}
	}
	return 0;
}

void CNetServer::SendTokenSixup(NETADDR &Addr, SECURITY_TOKEN Token)
{
	unsigned char aRequestTokenBuf[NET_TOKENREQUEST_DATASIZE] = {};
	WriteSecurityToken(aRequestTokenBuf, GetToken(Addr));
	const int Size = Token == NET_SECURITY_TOKEN_UNKNOWN ? sizeof(aRequestTokenBuf) : sizeof(SECURITY_TOKEN);
	CNetBase::SendControlMsg(m_Socket, &Addr, 0, protocol7::NET_CTRLMSG_TOKEN, aRequestTokenBuf, Size, Token, true);
}

void CNetServer::SetMaxClientsPerIp(int Max)
{
	m_MaxClientsPerIp = std::clamp<int>(Max, 1, NET_MAX_CLIENTS);
}

bool CNetServer::HasErrored(int ClientId)
{
	return m_vSlots[ClientId].m_Connection.State() == CNetConnection::EState::ERROR;
}

void CNetServer::ResumeOldConnection(int ClientId, int OrigId)
{
	OnSlotFreed(ClientId);
	OnSlotFreed(OrigId);
	OnSlotUsed(ClientId, *ClientAddr(OrigId));
	m_vSlots[ClientId].m_Connection.ResumeConnection(ClientAddr(OrigId), m_vSlots[OrigId].m_Connection.SeqSequence(), m_vSlots[OrigId].m_Connection.AckSequence(), m_vSlots[OrigId].m_Connection.SecurityToken(), m_vSlots[OrigId].m_Connection.ResendBuffer(), m_vSlots[OrigId].m_Connection.m_Sixup);
	m_vSlots[OrigId].m_Connection.Reset();
}

void CNetServer::IgnoreTimeouts(int ClientId)
{
	m_vSlots[ClientId].m_Connection.m_TimeoutProtected = true;
}

void CNetServer::ResetErrorString(int ClientId)
{
	m_vSlots[ClientId].m_Connection.ResetErrorString();
}

const char *CNetServer::ErrorString(int ClientId)
{
	return m_vSlots[ClientId].m_Connection.ErrorString();
}
