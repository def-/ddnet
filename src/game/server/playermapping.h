#ifndef GAME_SERVER_PLAYERMAPPING_H
#define GAME_SERVER_PLAYERMAPPING_H

#include <engine/shared/protocol.h>

#include <generated/protocol7.h>

#include <vector>

class CGameContext;
class CPlayer;

// The teeworlds 0.7 client and older ddnet clients
// only support up to 64 clients. And also only up to 64 client ids (0-63).
// The CPlayerMapping class manages a mapping of real server internal
// client ids in the range of 0-127 and the fake client ids send to clients
// in the range of 0-63 (or vanilla 0.6: ids 0-15)
//
// If a client does not support 128 slots the server will only show the 63 (64-1 for empty client for chat)
// closest players (that closest selection currently tries to minimize changes by only changing when really required)
// to the client. Because these 64 closest players are not
// guaranteed to have client ids in the range of 0-63 we need to maintain a
// fake client id list for every old client.
//
// Additionally there is the "See Others" feature which lets you cycle through a list of
// all players manually in pause or spectator mode by holding right shift (+spectate) or call vote menu.
//

class CPlayerMapping
{
public:
	class CSixupCfg
	{
	public:
		CSixupCfg() :
			m_SkipTimeoutedId(false),
			m_ClearSlots(false)
		{
		}
		bool m_SkipTimeoutedId;
		bool m_ClearSlots;
	};

	class CViewer
	{
	public:
		int m_ClientId;
		int m_MapId;
	};

private:
	class CGameContext *m_pGameServer;
	class CConfig *m_pConfig;
	class IServer *m_pServer;

	// Number of players per page for see others feature in +spectate
	// (128 - (64 - 2)) / 2 + 1 reserved slots for max 2 pages. We want to show some players still on screen, as we have enough slots with 64 slots
	static constexpr int ms_MaxNumSeeOthers = 34;
	// 16 - 2 - 1 is max for 16p clients, keep local char. MaxNumSeeOthers() will take care if reserved players take up more space.
	static constexpr int ms_MaxNumSeeOthersVanilla = 13;
	// Teams are messy. Dont highlight teams bigger than 10 tees in playermapping so that big teams wont break anything
	static constexpr int ms_MaxTeamSizePlayerMap = 10;
	// Dont reserve more than half of the 62 slots for players in teams, the rest is needed for the closest tees
	static constexpr int ms_MaxTotalTeamSizePlayerMap = 30;

	static constexpr int ms_MaxAddedPlayers = 32;
	static constexpr int ms_MaxReplacedPlayers = 4;
	static constexpr int ms_EmptyPlaces = 8;
	static constexpr float ms_InteractionDistance = 600.0f;

	std::vector<int> m_vTeamSizes;
	bool m_ReserveAnyTeamSlots;

	class CNearestSearch
	{
	public:
		enum class EMark : uint8_t
		{
			NONE,
			MAPPED,
			WANTED,
			KEEP,
		};
		std::vector<EMark> m_vMarks;
		class CCandidate
		{
		public:
			float m_Distance;
			int m_ClientId;
		};
		std::vector<CCandidate> m_vCandidates;
		std::vector<CCandidate> m_vMapped;
		std::vector<int> m_vWanted;
	};

	class CPlayerMap
	{
	public:
		void Init(int ClientId, CPlayerMapping *pPlayerMapping);
		void InitPlayer(CSixupCfg SixupCfg);
		CPlayerMapping *m_pPlayerMapping;
		CPlayer *Player() const;
		int m_ClientId;
		int m_NumReserved;
		bool m_UpdateTeamsState;
		bool m_SharesIds;
		bool m_aReserved[MAX_CLIENTS];
		bool IsReserved(int MapId) const;
		int m_aNextUseTick[MAX_CLIENTS];
		int m_aViewerIndex[MAX_CLIENTS];
		bool m_ResortReserved;
		int *m_pMap;
		int *m_pReverseMap;
		void Update();
		void UpdateNearest();
		bool FindNearest(CNearestSearch &Search);
		void ApplyNearest();
		int m_aNearest[MAX_CLIENTS];
		void UpdateOverhang(int ClientCount);
		void Add(int MapId, int ClientId, bool Reserved);
		int Remove(int MapId);
		void Clear();
		int MapId(int ClientId) const;
		void InsertNextEmptyOrReplace(int ClientId);
		int MapSize() const;
		// See others
		int m_SeeOthersPage;
		int m_TotalOverhang;
		int m_NumPages;
		int m_NumSeeOthers;
		char m_aSeeOthersName[MAX_NAME_LENGTH];
		std::vector<bool> m_vWasSeeOthers;
		int m_LastSeeOthersVoteTick;
		bool m_DoSeeOthersByVote;
		void DoSeeOthers();
		void CycleSeeOthers();
		void UpdateSeeOthers() const;
		void ResetSeeOthers();
		int MaxNumSeeOthers();
		class CTeamNumber
		{
		public:
			int m_Team;
			int m_Number;
		};
		std::vector<CTeamNumber> m_vTeamNumbers;
		void UpdateTeamNumbers(int *pNumbers);
		size_t m_NextFill;
		int m_NextTeamsStateTick;
		int m_aStrongWeakOrder[MAX_CLIENTS];
		void UpdateStrongWeakIds(const int *pMap);
	};
	std::vector<CPlayerMap> m_vMaps;
	void UpdatePlayerMap(int ClientId);

	bool m_UseNearest = false;
	int m_ClientCount;
	int m_NextClientCountTick;
	void TickNearest();
	void RemoveViewer(int ClientId, int ViewerIndex);
	std::vector<std::vector<CViewer>> m_vvViewers;
	std::vector<int> m_vPlayers;
	std::vector<int> m_vTeamPlayers;
	std::vector<int> m_vFirstTeamPlayer;

	std::vector<int> m_vTeamNumbers;

	std::vector<CNearestSearch> m_vSearches;
	enum class EUpdate : uint8_t
	{
		NONE,
		APPLY_NEAREST,
		ALL,
	};
	std::vector<EUpdate> m_vUpdates;

public:
	class CGameContext *GameServer() { return m_pGameServer; }
	class CConfig *Config() { return m_pConfig; }
	class IServer *Server() { return m_pServer; }

	void Init(CGameContext *pGameServer);
	void Tick();

	void InitPlayerMap(int ClientId, CSixupCfg SixupCfg = CSixupCfg()) { m_vMaps[ClientId].InitPlayer(SixupCfg); }
	void ClearPlayerMap(int ClientId) { m_vMaps[ClientId].Clear(); }
	void UpdateTeamsState(int ClientId) { m_vMaps[ClientId].m_UpdateTeamsState = true; }
	void ForceInsertPlayer(int Insert, int ClientId) { m_vMaps[ClientId].InsertNextEmptyOrReplace(Insert); }
	void OnClientDrop(int ClientId);

	const std::vector<CViewer> &Viewers(int ClientId) const { return m_vvViewers[ClientId]; }
	void OnTeamChange(int ClientId);
	int TeamNumber(int Team, int ClientId) const;
	void UpdateTeamNumbers(int ClientId, int *pNumbers) { m_vMaps[ClientId].UpdateTeamNumbers(pNumbers); }

	enum class ESeeOthersInd
	{
		NONE = -1,
		PLAYER = 0,
		BUTTON = 1,
	};
	int SeeOthersId(int ClientId) const;
	bool DoSeeOthers(int ClientId, int SelectedId, bool DoByVote = false);
	void ResetSeeOthers(int ClientId);
	int TotalOverhang(int ClientId) const;
	ESeeOthersInd SeeOthersInd(int ClientId, int MapId) const;
	const char *SeeOthersName(int ClientId);
	bool ReserveTeamSlots(int DDTeam, int ClientId) const;
};

#endif
