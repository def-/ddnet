/* (c) Magnus Auvinen. See licence.txt in the root of the distribution for more information. */
/* If you are missing that file, acquire a complete release at teeworlds.com.                */
#include "eventhandler.h"

#include "entity.h"
#include "gamecontext.h"
#include "player.h"

#include <base/mem.h>
#include <base/vmath.h>

#include <algorithm>
#include <span>

//////////////////////////////////////////////////
// Event handler
//////////////////////////////////////////////////
CEventHandler::CEventHandler()
{
	m_pGameServer = nullptr;
}

void CEventHandler::SetGameServer(CGameContext *pGameServer)
{
	m_pGameServer = pGameServer;
	const int MaxClients = GameServer()->Server()->MaxClients();
	m_KeepEvents = MaxClients > MAX_CLIENTS;
	m_vLastSnap.assign(MaxClients + 1, 0);
	m_MaxEvents = std::max<int>(MAX_EVENTS, MaxClients);
	m_vEvents.reserve(m_MaxEvents);
}

void *CEventHandler::Create(int Type, int Size, const CEventMask &Mask)
{
	if(m_vEvents.size() == m_MaxEvents)
		return nullptr;

	CEvent &Event = m_vEvents.emplace_back();
	Event.m_Type = Type;
	Event.m_Size = Size;
	Event.m_Mask = Mask;
	Event.m_Mask.Resolve(GameServer());
	return Event.m_aData;
}

void CEventHandler::Clear()
{
	if(m_KeepEvents)
	{
		m_vEvents.erase(m_vEvents.begin(), m_vEvents.begin() + m_NumOldEvents);
		m_NumOldEvents = m_vEvents.size();
		m_NumSnaps++;
		return;
	}
	m_vEvents.clear();
}

void CEventHandler::PreSnap()
{
	m_ViewGrid.Clear(m_vEvents.size());
	for(size_t i = 0; i < m_vEvents.size(); i++)
	{
		const CNetEvent_Common *pCommon = (const CNetEvent_Common *)m_vEvents[i].m_aData;
		m_ViewGrid.Add(vec2(pCommon->m_X, pCommon->m_Y), i, m_vEvents[i].m_Mask.Layer(GameServer()));
	}
	m_ViewGrid.Build();
}

void CEventHandler::Snap(int SnappingClient)
{
	int &LastSnap = m_vLastSnap[SnappingClient + 1];
	const size_t First = LastSnap == m_NumSnaps - 1 ? m_NumOldEvents : 0;
	LastSnap = m_NumSnaps;

	if(m_KeepEvents && SnappingClient != SERVER_DEMO_CLIENT)
	{
		const vec2 ViewPos = GameServer()->m_apPlayers[SnappingClient]->m_ViewPos;
		const vec2 Radius = GameServer()->m_PlayerSnapCache.DetailRadius(SnappingClient);
		CClosestItems Closest(GameServer()->m_PlayerSnapCache.MaxNewEntities(SnappingClient));
		int aLayers[CInteractions::MAX_VISIBLE_LAYERS];
		const size_t NumLayers = CInteractions::VisibleLayers(GameServer(), SnappingClient, aLayers);
		m_ViewGrid.FindClosest(ViewPos, Radius, std::span(aLayers, NumLayers), Closest, [&](int Index) { return (size_t)Index >= First && IsVisible(Index, SnappingClient); });
		for(const CClosestItems::CItem &Item : Closest.Items())
			SnapEvent(Item.m_Index, SnappingClient);
		return;
	}

	for(size_t i = First; i < m_vEvents.size(); i++)
	{
		if(IsVisible(i, SnappingClient))
			SnapEvent(i, SnappingClient);
	}
}

bool CEventHandler::IsVisible(size_t Index, int SnappingClient) const
{
	const CEvent &Event = m_vEvents[Index];
	const CNetEvent_Common *pCommon = (const CNetEvent_Common *)Event.m_aData;
	return !NetworkClipped(GameServer(), SnappingClient, vec2(pCommon->m_X, pCommon->m_Y)) &&
	       (SnappingClient == SERVER_DEMO_CLIENT || Event.m_Mask.Test(GameServer(), SnappingClient));
}

void CEventHandler::SnapEvent(size_t Index, int SnappingClient)
{
	const CEvent &Event = m_vEvents[Index];
	int Type = Event.m_Type;
	int Size = Event.m_Size;
	int aData[MAX_EVENT_SIZE / sizeof(int)];
	mem_copy(aData, Event.m_aData, sizeof(aData));
	const char *pData = (const char *)aData;

	if(GameServer()->Server()->IsSixup(SnappingClient))
		EventToSixup(&Type, &Size, &pData);

	if(Type == NETEVENTTYPE_DEATH && !GameServer()->Server()->Translate(((CNetEvent_Death *)aData)->m_ClientId, SnappingClient))
		return;

	GameServer()->Server()->SnapNewItem(Type, Index, pData, Size);
}

void CEventHandler::EventToSixup(int *pType, int *pSize, const char **ppData)
{
	static thread_local char s_aEventStore[128];
	if(*pType == NETEVENTTYPE_DAMAGEIND)
	{
		const CNetEvent_DamageInd *pEvent = (const CNetEvent_DamageInd *)(*ppData);
		protocol7::CNetEvent_Damage *pEvent7 = (protocol7::CNetEvent_Damage *)s_aEventStore;
		*pType = -protocol7::NETEVENTTYPE_DAMAGE;
		*pSize = sizeof(*pEvent7);

		pEvent7->m_X = pEvent->m_X;
		pEvent7->m_Y = pEvent->m_Y;

		// If ClientId is used in the future, translate it like death
		pEvent7->m_ClientId = 0;
		pEvent7->m_Angle = 0;

		// This will need some work, perhaps an event wrapper for damageind,
		// a scan of the event array to merge multiple damageinds
		// or a separate array of "damage ind" events that's added in while snapping
		pEvent7->m_HealthAmount = 1;

		pEvent7->m_ArmorAmount = 0;
		pEvent7->m_Self = 0;

		*ppData = s_aEventStore;
	}
	else if(*pType == NETEVENTTYPE_SOUNDGLOBAL) // No more global sounds for the server
	{
		const CNetEvent_SoundGlobal *pEvent = (const CNetEvent_SoundGlobal *)(*ppData);
		protocol7::CNetEvent_SoundWorld *pEvent7 = (protocol7::CNetEvent_SoundWorld *)s_aEventStore;

		*pType = -protocol7::NETEVENTTYPE_SOUNDWORLD;
		*pSize = sizeof(*pEvent7);

		pEvent7->m_SoundId = pEvent->m_SoundId;
		pEvent7->m_X = pEvent->m_X;
		pEvent7->m_Y = pEvent->m_Y;

		*ppData = s_aEventStore;
	}
}
