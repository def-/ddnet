#include "event_mask.h"

#include "gamecontext.h"

CEventMask::CEventMask() :
	m_VersionFlags(CGameContext::FLAG_SIX | CGameContext::FLAG_SIXUP)
{
}

CEventMask::CEventMask(const CInteractions &Interactions, int ExceptId, int VersionFlags) :
	m_Interactions(Interactions),
	m_ExceptId(ExceptId),
	m_VersionFlags(VersionFlags)
{
}

CEventMask CEventMask::AllExcept(int ExceptId)
{
	CEventMask Mask;
	Mask.m_ExceptId = ExceptId;
	return Mask;
}

CEventMask CEventMask::ExcludeClientVersionAndHigher(int Version) const
{
	CEventMask Mask = *this;
	Mask.m_MaxClientVersion = Version - 1;
	return Mask;
}

void CEventMask::Resolve(const CGameContext *pGameServer)
{
	const int MaxClients = pGameServer->Server()->MaxClients();
	if(MaxClients > MAX_CLIENTS)
		return;

	CClientMask ClientMask;
	for(int ClientId = 0; ClientId < MaxClients; ClientId++)
		ClientMask.set(ClientId, Test(pGameServer, ClientId));
	m_ClientMask = ClientMask;
}

bool CEventMask::Test(const CGameContext *pGameServer, int ClientId) const
{
	if(m_ClientMask.has_value())
		return m_ClientMask->test(ClientId);
	if(ClientId == m_ExceptId)
		return false;
	if(!(m_VersionFlags & (pGameServer->Server()->IsSixup(ClientId) ? CGameContext::FLAG_SIXUP : CGameContext::FLAG_SIX)))
		return false;
	if(pGameServer->GetClientVersion(ClientId) > m_MaxClientVersion)
		return false;
	return !m_Interactions.has_value() || m_Interactions->IsOwnerSuper(pGameServer) || m_Interactions->CanSee(pGameServer, ClientId);
}

int CEventMask::Layer(const CGameContext *pGameServer) const
{
	return m_Interactions.has_value() ? m_Interactions->Layer(pGameServer) : CInteractions::LAYER_EVERYONE;
}
