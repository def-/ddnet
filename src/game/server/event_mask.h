#ifndef GAME_SERVER_EVENT_MASK_H
#define GAME_SERVER_EVENT_MASK_H

#include "interactions.h"

#include <engine/shared/protocol.h>

#include <limits>
#include <optional>

class CGameContext;

class CEventMask
{
	std::optional<CInteractions> m_Interactions;
	int m_ExceptId = -1;
	int m_VersionFlags;
	int m_MaxClientVersion = std::numeric_limits<int>::max();
	std::optional<CClientMask> m_ClientMask;

public:
	CEventMask();
	CEventMask(const CInteractions &Interactions, int ExceptId, int VersionFlags);
	static CEventMask AllExcept(int ExceptId);

	CEventMask ExcludeClientVersionAndHigher(int Version) const;

	void Resolve(const CGameContext *pGameServer);

	bool Test(const CGameContext *pGameServer, int ClientId) const;
	int Layer(const CGameContext *pGameServer) const;
};

#endif
