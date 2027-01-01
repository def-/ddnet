#ifndef GAME_SERVER_PLAYER_SNAP_CACHE_H
#define GAME_SERVER_PLAYER_SNAP_CACHE_H

#include <base/vmath.h>

#include <engine/server.h>
#include <engine/shared/protocol.h>

#include <generated/protocol.h>

#include <atomic>
#include <deque>
#include <memory>
#include <vector>

class CCharacter;
class CGameContext;
class CPlayer;

class CPlayerSnapCache
{
public:
	static constexpr int MAX_CHARACTER_TICKS = SERVER_TICK_SPEED * 3 / 2;

	void Init(CGameContext *pGameServer);
	void PreSnap();
	bool SnapPlayers(int SnappingClient, bool RecordingDemo, CSnapPlayers *pPlayers);
	void Snap(int SnappingClient);
	void FinishSnapPlayers(int SnappingClient, const CSnapPlayers *pLast, CSnapPlayers *pPlayers) const;
	void SnapPlayersDelta(const CSnapPlayers *pFrom, const CSnapPlayers *pTo, bool Deleted, CSnapshotDeltaWriter *pWriter) const;
	vec2 DetailRadius(int SnappingClient) const;
	int MaxNewEntities(int SnappingClient) const;
	float Detail(int SnappingClient) const { return m_vViewers[SnappingClient].m_Detail; }
	int SpectatorCount(int ClientId) const { return m_vSpectatorCounts[ClientId]; }

private:
	class CCachedPlayer
	{
	public:
		CCharacter *m_pCharacter = nullptr;
		vec2 m_Pos;
		vec2 m_HookPos;
		int m_HookedPlayer = -1;
		int m_CharacterTick = -1;
		int m_DDNetCharacterTick = -1;
		int m_TargetTick = -1;
		bool m_Ingame = false;
		bool m_IsPaused = false;
		bool m_IsHooked = false;
	};

	class CCharacterItems
	{
	public:
		CNetObj_Character m_Character;
		CNetObj_DDNetCharacter m_DDNetCharacter;
	};
	static constexpr int NUM_CHARACTER_TICKS = MAX_CHARACTER_TICKS + CSnapPlayers::MAX_TICKS + 1;

	class CPlayerItems
	{
	public:
		CNetObj_ClientInfo m_ClientInfo;
		CNetObj_PlayerInfo m_PlayerInfo;
		CNetObj_DDNetPlayer m_DDNetPlayer;

		unsigned Crc() const;
	};
	enum
	{
		RECEIVER_OTHER,
		RECEIVER_AUTHED,
		RECEIVER_SELF,
		NUM_RECEIVERS,
	};
	class CCurrentItems
	{
	public:
		int m_aIndices[NUM_RECEIVERS] = {};
		unsigned m_aCrcs[NUM_RECEIVERS] = {};
	};
	class CReplacedItems
	{
	public:
		int m_Tick;
		int m_Index;
	};

	static constexpr float MIN_DETAIL = 0.01f;
	class CViewer
	{
	public:
		float m_Detail = 1.0f;
		bool m_HasSnapPlayers = false;
		int m_OtherReceiver = RECEIVER_OTHER;
		int m_SpectatorId = -1;
		vec2 m_ViewPos;
	};

	CGameContext *m_pGameServer = nullptr;
	std::vector<CCachedPlayer> m_vPlayers;
	std::unique_ptr<CCharacterItems[]> m_pCharacterItems;
	int m_LastTick = -1;
	std::vector<CCurrentItems> m_vCurrentItems;
	std::vector<uint8_t> m_vHasChangedItems;
	std::vector<std::atomic<int>> m_vSpectatorCounts;
	std::vector<CViewer> m_vViewers;

	std::vector<CPlayerItems> m_vItems;
	std::vector<int> m_vFreeItems;
	std::deque<CReplacedItems> m_ReplacedItems;

	CGameContext *GameServer() const { return m_pGameServer; }
	IServer *Server() const;
	void Update(int ClientId);
	CPlayerItems PlayerItems(int ClientId, int Receiver) const;
	bool HasChangedItems(int ClientId) const;
	void UpdateItems();
	void CountSpectated(const CPlayer *pSpectator);
	bool IsInView(const CPlayer *pSnappingPlayer, const CCachedPlayer &Player) const;
	CCharacterItems &CharacterItems(int Tick, int ClientId) const { return m_pCharacterItems[(Tick % NUM_CHARACTER_TICKS) * m_vPlayers.size() + ClientId]; }
	bool IsSameCharacter(const CSnapPlayers::CCharacter &Left, const CSnapPlayers::CCharacter &Right) const;
	bool IsSameDDNetCharacter(const CSnapPlayers::CCharacter &Left, const CSnapPlayers::CCharacter &Right) const;
	CNetObj_Character CharacterItem(const CSnapPlayers::CCharacter &Character) const;
	CNetObj_DDNetCharacter DDNetCharacterItem(const CSnapPlayers::CCharacter &Character) const;
	void FinishCharacters(int SnappingClient, const CSnapPlayers *pLast, CSnapPlayers *pPlayers) const;
};

#endif
