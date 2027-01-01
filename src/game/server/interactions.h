#ifndef GAME_SERVER_INTERACTIONS_H
#define GAME_SERVER_INTERACTIONS_H

#include <engine/shared/protocol.h>

#include <cstdint>

class CGameContext;
class CPlayer;
class CCharacter;

class CInteractions
{
	const CPlayer *GetPlayer(const CGameContext *pGameServer, int ClientId) const;
	const CCharacter *Character(const CGameContext *pGameServer, int ClientId) const;
	bool IsSolo(const CGameContext *pGameServer, int ClientId) const;
	int GetDDRaceTeam(const CGameContext *pGameServer, int ClientId) const;

	int m_OwnerId = -1;
	uint32_t m_UniqueOwnerId = 0;
	bool m_OwnerAlive = false;
	int m_DDRaceTeam = 0;
	bool m_Solo = false;
	bool m_NoHitOthers = false;
	bool m_NoHitSelf = false;

public:
	void Init(int OwnerId, uint32_t UniqueOwnerId);
	void FillOwnerConnected(
		bool OwnerAlive,
		int DDRaceTeam,
		bool Solo,
		bool NoHitOthers,
		bool NoHitSelf);
	void FillOwnerDisconnected();
	bool IsOwnerSuper(const CGameContext *pGameServer) const;
	bool CanSee(const CGameContext *pGameServer, int ClientId) const;
	bool CanHit(const CGameContext *pGameServer, int ClientId) const;

	static constexpr int LAYER_EVERYONE = -1;
	static constexpr int MAX_VISIBLE_LAYERS = 3;
	int Layer(const CGameContext *pGameServer) const;
	static int VisibleLayers(const CGameContext *pGameServer, int ClientId, int *pLayers);
	const CCharacter *OwnerCharacter(const CGameContext *pGameServer) const;
};

#endif
