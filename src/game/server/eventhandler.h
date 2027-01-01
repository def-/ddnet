/* (c) Magnus Auvinen. See licence.txt in the root of the distribution for more information. */
/* If you are missing that file, acquire a complete release at teeworlds.com.                */
#ifndef GAME_SERVER_EVENTHANDLER_H
#define GAME_SERVER_EVENTHANDLER_H

#include "event_mask.h"

#include <engine/shared/protocol.h>

#include <game/position_grid.h>

#include <vector>

class CEventHandler
{
	enum
	{
		MAX_EVENTS = 128,
		MAX_EVENT_SIZE = 32,
	};

	class CEvent
	{
	public:
		int m_Type;
		int m_Size;
		CEventMask m_Mask;
		int m_aData[MAX_EVENT_SIZE / sizeof(int)];
	};
	std::vector<CEvent> m_vEvents;
	size_t m_MaxEvents = 0;

	class CGameContext *m_pGameServer;

	bool m_KeepEvents = false;
	size_t m_NumOldEvents = 0;
	int m_NumSnaps = 0;
	std::vector<int> m_vLastSnap;
	CLayeredViewGrid m_ViewGrid{128.0f};

	static void EventToSixup(int *pType, int *pSize, const char **ppData);
	bool IsVisible(size_t Index, int SnappingClient) const;
	void SnapEvent(size_t Index, int SnappingClient);

public:
	CGameContext *GameServer() const { return m_pGameServer; }
	void SetGameServer(CGameContext *pGameServer);

	CEventHandler();
	void *Create(int Type, int Size, const CEventMask &Mask);

	template<typename T>
	T *Create(const CEventMask &Mask)
	{
		static_assert(sizeof(T) <= MAX_EVENT_SIZE);
		return static_cast<T *>(Create(T::ms_MsgId, sizeof(T), Mask));
	}

	void Clear();
	void PreSnap();
	void Snap(int SnappingClient);
};

#endif
