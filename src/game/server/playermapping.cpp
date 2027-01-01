#include "playermapping.h"

#include <base/net.h>

#include <engine/shared/config.h>
#include <engine/shared/worker_threads.h>

#include <game/server/entities/character.h>
#include <game/server/gamecontext.h>
#include <game/server/gamecontroller.h>
#include <game/server/player.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <numeric>

void CPlayerMapping::Init(CGameContext *pGameServer)
{
	m_pGameServer = pGameServer;
	m_pConfig = m_pGameServer->Config();
	m_pServer = m_pGameServer->Server();
	const int MaxClients = Server()->MaxClients();
	const int NumTeams = std::max<int>(MaxClients, MAX_CLIENTS) + 1;
	m_vTeamSizes.assign(NumTeams, 0);
	m_vTeamNumbers.assign(NumTeams, TEAM_FLOCK);
	m_ReserveAnyTeamSlots = true;

	m_UseNearest = MaxClients > MAX_CLIENTS;
	if(m_UseNearest)
	{
		m_ClientCount = 0;
		m_NextClientCountTick = 0;
		m_vPlayers.clear();
		m_vvViewers.assign(MaxClients, {});
		m_vFirstTeamPlayer.assign(NumTeams + 1, 0);
		m_vSearches.resize(Server()->WorkerThreads()->NumThreads());
		for(CNearestSearch &Search : m_vSearches)
			Search.m_vMarks.assign(MaxClients, CNearestSearch::EMark::NONE);
	}

	m_vMaps.resize(MaxClients);
	for(int i = 0; i < MaxClients; i++)
		m_vMaps[i].Init(i, this);
}

void CPlayerMapping::Tick()
{
	if(m_UseNearest)
	{
		TickNearest();
		return;
	}

	UpdatePlayerMap(-1);

	// Translate StrongWeakId to clamp it to 64 players
	bool NeedsLegacyMapping = false;
	for(int i = 0; i < Server()->MaxClients(); i++)
	{
		if(GameServer()->m_apPlayers[i] && !Server()->ClientSupportsServerMaxClients(i) && GameServer()->GetClientVersion(i) >= VERSION_DDNET_OLD)
		{
			NeedsLegacyMapping = true;
			break;
		}
	}
	if(!NeedsLegacyMapping)
		return; // or continue past this block — nothing to do on modern-only servers

	// Walk the character list ONCE per tick, not once per legacy client
	int aCharacterIds[MAX_CLIENTS];
	int NumCharacters = 0;
	CGameWorld::CEntityIterator Iterator(&GameServer()->m_World, CGameWorld::ENTTYPE_CHARACTER);
	while(CCharacter *pChar = static_cast<CCharacter *>(Iterator.Next()))
	{
		aCharacterIds[NumCharacters++] = pChar->GetPlayer()->GetCid();
	}

	for(int i = 0; i < Server()->MaxClients(); i++)
	{
		CPlayer *pPlayer = GameServer()->m_apPlayers[i];
		if(!pPlayer || Server()->ClientSupportsServerMaxClients(i) || GameServer()->GetClientVersion(i) < VERSION_DDNET_OLD)
			continue;

		int StrongWeakId = 0;
		for(int c = 0; c < NumCharacters; c++)
		{
			int Id = aCharacterIds[c];
			if(Server()->Translate(Id, i))
				pPlayer->m_aStrongWeakId[Id] = StrongWeakId++;
		}
	}
}

void CPlayerMapping::CPlayerMap::Init(int ClientId, CPlayerMapping *pPlayerMapping)
{
	m_ClientId = ClientId;
	m_pPlayerMapping = pPlayerMapping;
	m_pMap = m_pPlayerMapping->Server()->GetIdMap(m_ClientId);
	m_pReverseMap = m_pPlayerMapping->Server()->GetReverseIdMap(m_ClientId);
	m_ResortReserved = false;
	std::fill(std::begin(m_aReserved), std::end(m_aReserved), false);
	m_NumPages = 0;
	m_TotalOverhang = 0;
	m_NumReserved = 0;
	m_SharesIds = true;
	m_LastSeeOthersVoteTick = 0;
	m_DoSeeOthersByVote = false;
	m_vTeamNumbers.clear();
	m_NextFill = 0;
	m_NextTeamsStateTick = 0;
	std::fill(std::begin(m_aNextUseTick), std::end(m_aNextUseTick), 0);
	std::iota(std::begin(m_aStrongWeakOrder), std::end(m_aStrongWeakOrder), 0);
	if(m_pPlayerMapping->m_UseNearest)
		std::fill(m_pMap, m_pMap + MAX_CLIENTS, -1);
	ResetSeeOthers();
}

CPlayer *CPlayerMapping::CPlayerMap::Player() const
{
	return m_pPlayerMapping->GameServer()->m_apPlayers[m_ClientId];
}

void CPlayerMapping::CPlayerMap::InitPlayer(CSixupCfg SixupCfg)
{
	std::fill(std::begin(m_aReserved), std::end(m_aReserved), false);

	std::vector<int> vSameAddr = m_pPlayerMapping->Server()->ClientsWithSameAddr(m_ClientId);
	std::erase_if(vSameAddr, [this](int i) { return !m_pPlayerMapping->GameServer()->m_apPlayers[i] || (i != m_ClientId && !m_pPlayerMapping->m_vMaps[i].m_SharesIds); });
	std::array<bool, MAX_CLIENTS + 1> aUsedIds = {};
	for(int i : vSameAddr)
	{
		// For 0.7 timeout: Rejoin has to check ourselves because it's the id of the old connection that we want to skip
		// Do not access our own reverse map on initial initialization, as it's only initialized below
		if(i == m_ClientId && !SixupCfg.m_SkipTimeoutedId)
			continue;
		const int MapId = m_pPlayerMapping->m_vMaps[i].MapId(i);
		if(MapId != -1)
			aUsedIds[MapId] = true;
	}
	const int NextFreeId = std::find(aUsedIds.begin(), aUsedIds.end(), false) - aUsedIds.begin();

	// make sure no outdated data is stored, so we can start and insert new values
	// after a timeout remove all players from the previous map in correct order (important for 0.7 net msgs...)
	if(SixupCfg.m_ClearSlots)
	{
		m_UpdateTeamsState = true; // to get back all teams
		for(int i = 0; i < LEGACY_MAX_CLIENTS; i++)
		{
			if(m_pPlayerMapping->m_UseNearest && m_pMap[i] == -1 && i < MapSize())
				Player()->SendDisconnect(i);
			Remove(i);
		}
	}

	// Clear map, for 0.7 timeouts do this after we got our id back
	Clear();

	m_NumReserved = 0;
	const bool PlayerMappingRequired = !m_pPlayerMapping->Server()->ClientSupportsServerMaxClients(m_ClientId);
	if(PlayerMappingRequired)
	{
		m_NumReserved = 2;
		m_pMap[m_pPlayerMapping->Server()->GetMaxClients(m_ClientId) - 1] = -1; // player with empty name to say chat msgs
		m_pMap[m_pPlayerMapping->SeeOthersId(m_ClientId)] = -1; // see others in spec menu
		m_TotalOverhang = 0;

		if(m_pPlayerMapping->Server()->IsSixup(m_ClientId))
		{
			protocol7::CNetMsg_Sv_ClientInfo FakeInfo;
			FakeInfo.m_ClientId = m_pPlayerMapping->Server()->GetMaxClients(m_ClientId) - 1;
			FakeInfo.m_Local = 0;
			FakeInfo.m_Team = TEAM_BLUE; // `TEAM_BLUE` to hide from ddrace scoreboards
			FakeInfo.m_pName = " ";
			FakeInfo.m_pClan = "";
			FakeInfo.m_Country = -1;
			FakeInfo.m_Silent = 1;
			for(int p = 0; p < protocol7::NUM_SKINPARTS; p++)
			{
				FakeInfo.m_apSkinPartNames[p] = "standard";
				FakeInfo.m_aUseCustomColors[p] = 0;
				FakeInfo.m_aSkinPartColors[p] = 0;
			}
			m_pPlayerMapping->Server()->SendPackMsg(&FakeInfo, MSGFLAG_VITAL | MSGFLAG_NORECORD | MSGFLAG_NOTRANSLATE, m_ClientId);
			// see others
			UpdateSeeOthers();
		}
	}

	// Breaks with more than `MapSize` tees from the same ip, but not a problem on official servers.
	// Required for other player maps, even when this specific one doesn't need playermapping and supports max_clients
	const bool NextIdValid = NextFreeId < LEGACY_MAX_CLIENTS;
	m_SharesIds = !m_pPlayerMapping->m_UseNearest || (NextFreeId < MapSize() && NextIdValid);
	if(!m_SharesIds)
	{
		Add(0, m_ClientId, true);
		return;
	}
	if(NextFreeId < MapSize() && NextIdValid)
	{
		Add(NextFreeId, m_ClientId, true);
	}

	for(int i : vSameAddr)
	{
		if(i == m_ClientId)
			continue;

		// update us with other same ip player infos
		const int OtherId = m_pPlayerMapping->m_vMaps[i].MapId(i);
		if(PlayerMappingRequired && OtherId < MapSize())
		{
			Add(OtherId, i, true);
		}

		// update other same ip players with our info
		if(NextIdValid && NextFreeId < m_pPlayerMapping->m_vMaps[i].MapSize())
		{
			m_pPlayerMapping->m_vMaps[i].Add(NextFreeId, m_ClientId, true);
		}
	}
}

bool CPlayerMapping::CPlayerMap::IsReserved(int MapId) const
{
	return m_pMap[MapId] != -1 && m_aReserved[m_pPlayerMapping->m_UseNearest ? MapId : m_pMap[MapId]];
}

int CPlayerMapping::CPlayerMap::MapId(int ClientId) const
{
	return m_pPlayerMapping->Server()->IdInMap(ClientId, m_ClientId);
}

void CPlayerMapping::CPlayerMap::Add(int MapId, int ClientId, bool Reserved)
{
	dbg_assert(Player(), "invalid player map insertion: player does not exist");
	const bool UseNearest = m_pPlayerMapping->m_UseNearest;
	if(Reserved && !UseNearest)
		m_aReserved[ClientId] = true;
	if(MapId == -1 || ClientId == -1)
		return;
	if(m_pMap[MapId] == ClientId)
	{
		if(Reserved && UseNearest)
			m_aReserved[MapId] = true;
		return;
	}

	Remove(this->MapId(ClientId));

	int OldClientId = Remove(MapId);
	if((OldClientId == -1 && m_pPlayerMapping->GameServer()->GetDDRaceTeam(ClientId) > 0) || (OldClientId != -1 && m_pPlayerMapping->GameServer()->GetDDRaceTeam(OldClientId) != m_pPlayerMapping->GameServer()->GetDDRaceTeam(ClientId)))
		m_UpdateTeamsState = true;

	m_pMap[MapId] = ClientId;
	if(m_pReverseMap)
		m_pReverseMap[ClientId] = MapId;
	if(UseNearest)
		m_aReserved[MapId] = Reserved;
	if(IsReserved(MapId))
		m_ResortReserved = true;
	if(UseNearest)
	{
		std::vector<CViewer> &vViewers = m_pPlayerMapping->m_vvViewers[ClientId];
		m_aViewerIndex[MapId] = vViewers.size();
		vViewers.push_back({m_ClientId, MapId});
	}
	Player()->SendConnect(MapId, ClientId);
}

int CPlayerMapping::CPlayerMap::Remove(int MapId)
{
	dbg_assert(Player(), "invalid player map removal: player does not exist");
	if(MapId == -1)
		return -1;

	int ClientId = m_pMap[MapId];
	if(ClientId != -1)
	{
		if(m_pPlayerMapping->GameServer()->GetDDRaceTeam(ClientId) > 0)
			m_UpdateTeamsState = true;

		if(IsReserved(MapId))
			m_ResortReserved = true;

		Player()->SendDisconnect(MapId);
		m_pMap[MapId] = -1;
		if(m_pReverseMap)
			m_pReverseMap[ClientId] = -1;
		if(m_pPlayerMapping->m_UseNearest)
		{
			m_aReserved[MapId] = false;
			m_aNextUseTick[MapId] = m_pPlayerMapping->Server()->Tick() + m_pPlayerMapping->Config()->m_SvMapUpdateRate;
			m_pPlayerMapping->RemoveViewer(ClientId, m_aViewerIndex[MapId]);
		}
	}
	return ClientId;
}

void CPlayerMapping::CPlayerMap::Clear()
{
	for(int i = 0; i < MAX_CLIENTS; i++)
	{
		if(m_pMap[i] != -1)
			m_pPlayerMapping->RemoveViewer(m_pMap[i], m_aViewerIndex[i]);
		m_pMap[i] = -1;
	}
	if(m_pReverseMap)
		std::fill_n(m_pReverseMap, MAX_CLIENTS, -1);
	if(m_pPlayerMapping->m_UseNearest)
	{
		m_SeeOthersPage = -1;
		m_NumSeeOthers = 0;
		m_vWasSeeOthers.clear();
		std::fill(std::begin(m_aNextUseTick), std::end(m_aNextUseTick), 0);
	}
}

void CPlayerMapping::CPlayerMap::Update()
{
	if(!m_pPlayerMapping->Server()->ClientIngame(m_ClientId) || !Player())
		return;
	if(m_pPlayerMapping->Server()->ClientSupportsServerMaxClients(m_ClientId))
		return;

	if(m_DoSeeOthersByVote)
	{
		CCharacter *pChr = m_pPlayerMapping->GameServer()->GetPlayerChar(m_ClientId);
		if(pChr && !pChr->IsIdle())
		{
			ResetSeeOthers();
			m_DoSeeOthersByVote = false;
		}
	}

	if(m_pPlayerMapping->m_UseNearest)
	{
		UpdateNearest();
		return;
	}

	bool ResortReserved = m_ResortReserved;
	m_ResortReserved = false;

	for(int i = 0; i < m_pPlayerMapping->Server()->MaxClients(); i++)
	{
		if(i == m_ClientId)
			continue;

		CPlayer *pPlayer = m_pPlayerMapping->GameServer()->m_apPlayers[i];
		const int OldMapId = MapId(i);

		if(!m_pPlayerMapping->Server()->ClientIngame(i) || !pPlayer)
		{
			Remove(OldMapId);
			m_aReserved[i] = false;
			continue;
		}

		// If a team (not 0) has more than 10 players, do not reserve their slots because it can get messy quickly if a few huge teams form.
		// To keep teams state the same on main and dummy big teams do not get highlighted at all.
		int DDTeam = m_pPlayerMapping->GameServer()->GetDDRaceTeam(i);
		bool ReserveTeamSlots = m_pPlayerMapping->ReserveTeamSlots(DDTeam, m_ClientId);

		if(m_aReserved[i])
		{
			const NETADDR *pOwnAddr = m_pPlayerMapping->Server()->ClientAddr(m_ClientId);
			const NETADDR *pAddr = m_pPlayerMapping->Server()->ClientAddr(i);
			if(net_addr_comp_noport(pOwnAddr, pAddr) != 0)
			{
				if(ResortReserved || !ReserveTeamSlots) // condition to unset reserved slot
				{
					m_aReserved[i] = false;

					// reset our team to 0 when we are in a big team for example
					if(DDTeam != TEAM_FLOCK)
						m_UpdateTeamsState = true;
				}
			}
			continue;
		}
		else if(ResortReserved)
			continue;

		int Insert = -1;
		bool Reserved = false;
		if(DDTeam != TEAM_FLOCK && ReserveTeamSlots)
		{
			for(int j = 0; j < MapSize() - m_NumSeeOthers; j++)
			{
				if(!IsReserved(j))
				{
					Insert = j;
					Reserved = true;
					break;
				}
			}
		}
		else if(OldMapId != -1)
		{
			Insert = OldMapId;
		}
		else
		{
			for(int j = 0; j < MapSize() - m_NumSeeOthers; j++)
				if(m_pMap[j] == -1)
				{
					Insert = j;
					break;
				}
		}

		if(Insert != -1)
		{
			Add(Insert, i, Reserved);
		}
		else if(pPlayer->GetCharacter() && !pPlayer->GetCharacter()->NetworkClipped(m_ClientId))
		{
			InsertNextEmptyOrReplace(i);
		}
	}

	if(m_UpdateTeamsState)
	{
		m_pPlayerMapping->GameServer()->m_pController->Teams().SendTeamsState(m_ClientId);
		m_UpdateTeamsState = false;
	}
}

void CPlayerMapping::CPlayerMap::InsertNextEmptyOrReplace(int ClientId)
{
	if(ClientId == -1 || MapId(ClientId) != -1)
		return;

	// Fast path: find an empty slot or a slot occupied by a character-less player.
	for(int i = 0; i < MapSize() - m_NumSeeOthers; i++)
	{
		int MappedClientId = m_pMap[i];
		if(IsReserved(i))
			continue;

		if(MappedClientId == -1 || (!m_pPlayerMapping->GameServer()->GetPlayerChar(MappedClientId) || m_pPlayerMapping->GameServer()->GetPlayerChar(MappedClientId)->NetworkClipped(m_ClientId)))
		{
			Add(i, ClientId, false);
			return;
		}
	}

	// Overflow fallback: all visible non-reserved slots are occupied.
	// Replace the farthest non-reserved player if the new player is closer.
	CCharacter *pNewChar = m_pPlayerMapping->GameServer()->GetPlayerChar(ClientId);
	if(!pNewChar || !Player())
		return;

	vec2 ViewPos = Player()->m_ViewPos;
	float NewDist = distance_squared(ViewPos, pNewChar->GetPos());

	int ReplaceIndex = -1;
	float MaxDist = NewDist;

	for(int i = 0; i < MapSize() - m_NumSeeOthers; i++)
	{
		int MappedClientId = m_pMap[i];
		if(MappedClientId == -1 || IsReserved(i))
			continue;

		CCharacter *pMappedChar = m_pPlayerMapping->GameServer()->GetPlayerChar(MappedClientId);
		if(!pMappedChar)
			continue;

		float Dist = distance_squared(ViewPos, pMappedChar->GetPos());
		if(Dist > MaxDist)
		{
			MaxDist = Dist;
			ReplaceIndex = i;
		}
	}

	if(ReplaceIndex != -1)
	{
		Add(ReplaceIndex, ClientId, false);
	}
}

int CPlayerMapping::CPlayerMap::MapSize() const
{
	return m_pPlayerMapping->Server()->GetMaxClients(m_ClientId) - m_NumReserved;
}

bool CPlayerMapping::ReserveTeamSlots(int DDTeam, int ClientId) const
{
	const bool IsDDNet = m_pGameServer->GetClientVersion(ClientId) >= VERSION_DDNET_OLD;
	return !g_Config.m_SvSoloServer && m_ReserveAnyTeamSlots && DDTeam != TEAM_FLOCK && m_vTeamSizes[DDTeam] <= ms_MaxTeamSizePlayerMap && IsDDNet;
}

int CPlayerMapping::SeeOthersId(int ClientId) const
{
	return m_pServer->GetMaxClients(ClientId) - 2;
}

bool CPlayerMapping::DoSeeOthers(int ClientId, int SelectedId, bool DoByVote)
{
	if(Server()->ClientSupportsServerMaxClients(ClientId))
		return false;
	if(SelectedId == SeeOthersId(ClientId))
	{
		if(DoByVote)
		{
			// Less conservative rate limit than normal 3 seconds for voting. Let's settle for 1 second for now. Comparison: +spectate has 250ms.
			if(m_vMaps[ClientId].m_LastSeeOthersVoteTick > Server()->Tick() - Server()->TickSpeed())
				return true;
			m_vMaps[ClientId].m_LastSeeOthersVoteTick = Server()->Tick();
			m_vMaps[ClientId].m_DoSeeOthersByVote = true;
		}
		m_vMaps[ClientId].DoSeeOthers();
		return true;
	}
	return false;
}

void CPlayerMapping::ResetSeeOthers(int ClientId)
{
	m_vMaps[ClientId].ResetSeeOthers();
}

int CPlayerMapping::TotalOverhang(int ClientId) const
{
	return m_vMaps[ClientId].m_TotalOverhang;
}

void CPlayerMapping::UpdatePlayerMap(int ClientId)
{
	if(ClientId == -1)
	{
		bool Update = Server()->Tick() % Config()->m_SvMapUpdateRate == 0;
		int ClientCount = Server()->ClientCount();

		if(Update)
		{
			// Cache team sizes to avoid more loops
			std::fill(m_vTeamSizes.begin(), m_vTeamSizes.end(), 0);
			for(int i = 0; i < Server()->MaxClients(); i++)
			{
				CPlayer *pPlayer = GameServer()->m_apPlayers[i];
				if(!pPlayer)
					continue;
				int DDTeam = GameServer()->GetDDRaceTeam(i);
				m_vTeamSizes[DDTeam]++;
			}
			int NumReservableTeamPlayers = 0;
			for(size_t Team = TEAM_FLOCK + 1; Team < m_vTeamSizes.size(); Team++)
				if(m_vTeamSizes[Team] <= ms_MaxTeamSizePlayerMap)
					NumReservableTeamPlayers += m_vTeamSizes[Team];
			// Starvation is only possible when not every player fits into the legacy id map
			m_ReserveAnyTeamSlots = ClientCount <= LEGACY_MAX_CLIENTS - 2 || NumReservableTeamPlayers <= ms_MaxTotalTeamSizePlayerMap;
		}

		for(auto &Map : m_vMaps)
		{
			if(!Map.Player() || Server()->ClientSupportsServerMaxClients(Map.m_ClientId))
				continue;

			// Calculate overhang every tick, not only when the map updates
			Map.UpdateOverhang(ClientCount);

			if(Update)
			{
				Map.Update();
			}
		}
	}
	else
	{
		m_vMaps[ClientId].Update();
	}
}

void CPlayerMapping::CPlayerMap::UpdateOverhang(int ClientCount)
{
	const int Overhang = std::max(0, ClientCount - MapSize());
	if(Overhang == m_TotalOverhang)
		return;

	const int NumSeeOthers = MaxNumSeeOthers();
	if(!m_pPlayerMapping->m_UseNearest || (Overhang > 0) != (m_TotalOverhang > 0))
		m_UpdateTeamsState = true;
	m_TotalOverhang = Overhang;
	m_NumPages = NumSeeOthers > 0 ? std::max(1, (Overhang + NumSeeOthers - 1) / NumSeeOthers) : 1;
	if(m_TotalOverhang <= 0 && m_SeeOthersPage != -1)
		ResetSeeOthers();

	UpdateSeeOthers();
}

CPlayerMapping::ESeeOthersInd CPlayerMapping::SeeOthersInd(int ClientId, int MapId) const
{
	if(m_vMaps[ClientId].m_TotalOverhang && MapId == SeeOthersId(ClientId))
		return ESeeOthersInd::BUTTON;
	if(m_vMaps[ClientId].m_NumSeeOthers && MapId >= m_vMaps[ClientId].MapSize() - m_vMaps[ClientId].m_NumSeeOthers && MapId < m_vMaps[ClientId].MapSize())
		return ESeeOthersInd::PLAYER;
	return ESeeOthersInd::NONE;
}

const char *CPlayerMapping::SeeOthersName(int ClientId)
{
	int Page = m_vMaps[ClientId].m_SeeOthersPage + 1;
	if(m_vMaps[ClientId].m_NumPages > 1 && Page == m_vMaps[ClientId].m_NumPages)
	{
		str_format(m_vMaps[ClientId].m_aSeeOthersName, sizeof(m_vMaps[ClientId].m_aSeeOthersName), "⋅ %d/%d | Close", Page, Page);
	}
	else if(m_vMaps[ClientId].m_SeeOthersPage != -1)
	{
		if(m_vMaps[ClientId].m_TotalOverhang > m_vMaps[ClientId].MaxNumSeeOthers())
			str_format(m_vMaps[ClientId].m_aSeeOthersName, sizeof(m_vMaps[ClientId].m_aSeeOthersName), "⋅ %d/%d", Page, m_vMaps[ClientId].m_NumPages);
		else
			str_copy(m_vMaps[ClientId].m_aSeeOthersName, "⋅ Close");
	}
	else
	{
		str_format(m_vMaps[ClientId].m_aSeeOthersName, sizeof(m_vMaps[ClientId].m_aSeeOthersName), "⋅ %d others", m_vMaps[ClientId].m_TotalOverhang);
	}
	return m_vMaps[ClientId].m_aSeeOthersName;
}

void CPlayerMapping::CPlayerMap::CycleSeeOthers()
{
	if(m_TotalOverhang <= 0)
		return;

	m_vWasSeeOthers.resize(m_pPlayerMapping->Server()->MaxClients());
	for(int i = 0; i < m_pPlayerMapping->Server()->GetMaxClients(m_ClientId); i++)
		if(m_pMap[i] != -1)
			m_vWasSeeOthers[m_pMap[i]] = true;

	int Size = std::min(m_TotalOverhang, MaxNumSeeOthers());
	int Added = 0;
	int MapId = MapSize() - 1;
	for(int i = 0; i < m_pPlayerMapping->Server()->MaxClients(); i++)
	{
		if(!m_pPlayerMapping->GameServer()->m_apPlayers[i] || m_vWasSeeOthers[i])
			continue;
		if(m_pPlayerMapping->m_UseNearest && !m_pPlayerMapping->Server()->ClientIngame(i))
			continue;
		if(Added >= Size)
			break;

		Add(MapId, i, false);
		m_vWasSeeOthers[i] = true;
		Added++;
		MapId--;
	}

	m_NumSeeOthers = Added;
}

void CPlayerMapping::CPlayerMap::DoSeeOthers()
{
	if(m_TotalOverhang <= 0)
		return;

	// -1 (none) to 1 then 2, or even more if ms_MaxNumSeeOthers is lowered (currently 34 so there are only two pages at most)
	m_SeeOthersPage++;
	UpdateSeeOthers();

	CycleSeeOthers();

	// aggressively trigger reset now
	if(m_NumSeeOthers == 0)
	{
		// Reset these for the next cycle so we can get the fresh page we had before
		m_vWasSeeOthers.clear();
		CycleSeeOthers();
		ResetSeeOthers();
	}

	// instantly update so we dont have to wait for the map to be executed
	m_UpdateTeamsState = true;
	Update();
}

void CPlayerMapping::CPlayerMap::ResetSeeOthers()
{
	m_SeeOthersPage = -1;
	m_NumSeeOthers = 0;
	m_vWasSeeOthers.clear();
	m_UpdateTeamsState = true;
	UpdateSeeOthers();
}

int CPlayerMapping::CPlayerMap::MaxNumSeeOthers()
{
	const int Max = m_pPlayerMapping->Server()->GetMaxClients(m_ClientId) == VANILLA_MAX_CLIENTS ? ms_MaxNumSeeOthersVanilla : ms_MaxNumSeeOthers;

	// count non-reserved slots
	int NumSeeOthersSlots = 0;
	for(int i = MapSize() - 1; i >= 0; i--)
	{
		if(IsReserved(i))
			break;
		NumSeeOthersSlots++;
	}

	return std::min({Max, MapSize(), NumSeeOthersSlots});
}

void CPlayerMapping::CPlayerMap::UpdateSeeOthers() const
{
	if(!m_pPlayerMapping->Server()->IsSixup(m_ClientId))
		return;

	int SeeOthersId = m_pPlayerMapping->SeeOthersId(m_ClientId);
	protocol7::CNetMsg_Sv_ClientDrop ClientDropMsg;
	ClientDropMsg.m_ClientId = SeeOthersId;
	ClientDropMsg.m_pReason = "";
	ClientDropMsg.m_Silent = 1;

	protocol7::CNetMsg_Sv_ClientInfo NewClientInfoMsg;
	NewClientInfoMsg.m_ClientId = SeeOthersId;
	NewClientInfoMsg.m_Local = 0;
	NewClientInfoMsg.m_Team = TEAM_BLUE; // `TEAM_BLUE` to hide from ddrace scoreboards
	NewClientInfoMsg.m_pName = m_pPlayerMapping->SeeOthersName(m_ClientId);
	NewClientInfoMsg.m_pClan = "";
	NewClientInfoMsg.m_Country = -1;
	NewClientInfoMsg.m_Silent = 1;
	for(int p = 0; p < protocol7::NUM_SKINPARTS; p++)
	{
		bool Colored = p == protocol7::SKINPART_BODY || p == protocol7::SKINPART_FEET;
		NewClientInfoMsg.m_apSkinPartNames[p] = "standard";
		NewClientInfoMsg.m_aUseCustomColors[p] = (int)Colored;
		NewClientInfoMsg.m_aSkinPartColors[p] = Colored ? 5963600 : 0;
	}

	m_pPlayerMapping->Server()->SendPackMsg(&ClientDropMsg, MSGFLAG_VITAL | MSGFLAG_NORECORD | MSGFLAG_NOTRANSLATE, m_ClientId);
	m_pPlayerMapping->Server()->SendPackMsg(&NewClientInfoMsg, MSGFLAG_VITAL | MSGFLAG_NORECORD | MSGFLAG_NOTRANSLATE, m_ClientId);
}

void CPlayerMapping::TickNearest()
{
	const int UpdateRate = Config()->m_SvMapUpdateRate;
	const int FirstClientId = Server()->Tick() % UpdateRate;
	if(FirstClientId == 0)
	{
		const CTeamsCore &TeamsCore = GameServer()->m_pController->Teams().m_Core;
		m_vPlayers.clear();
		std::fill(m_vTeamSizes.begin(), m_vTeamSizes.end(), 0);
		for(int ClientId = 0; ClientId < Server()->MaxClients(); ClientId++)
		{
			if(!GameServer()->m_apPlayers[ClientId] || !Server()->ClientIngame(ClientId))
				continue;
			m_vPlayers.push_back(ClientId);
			m_vTeamSizes[TeamsCore.Team(ClientId)]++;
		}

		if(Server()->Tick() >= m_NextClientCountTick)
		{
			m_ClientCount = m_vPlayers.size();
			m_NextClientCountTick = Server()->Tick() + Server()->TickSpeed();
		}

		std::partial_sum(m_vTeamSizes.begin(), m_vTeamSizes.end(), m_vFirstTeamPlayer.begin() + 1);
		m_vTeamPlayers.resize(m_vPlayers.size());
		std::vector<int> &vNextTeamPlayer = m_vSearches[0].m_vWanted;
		vNextTeamPlayer.assign(m_vFirstTeamPlayer.begin(), m_vFirstTeamPlayer.end());
		for(const int ClientId : m_vPlayers)
			m_vTeamPlayers[vNextTeamPlayer[TeamsCore.Team(ClientId)]++] = ClientId;
	}

	const int NumClients = (Server()->MaxClients() - FirstClientId + UpdateRate - 1) / UpdateRate;
	m_vUpdates.resize(NumClients);
	Server()->WorkerThreads()->Run(NumClients, 32, [&](int First, int Last, int Thread) {
		for(int i = First; i < Last; i++)
		{
			const int ClientId = FirstClientId + i * UpdateRate;
			CPlayerMap &Map = m_vMaps[ClientId];
			if(!GameServer()->m_apPlayers[ClientId] || !Server()->ClientIngame(ClientId))
			{
				m_vUpdates[i] = EUpdate::NONE;
				continue;
			}
			const bool SendOverhang = Server()->IsSixup(ClientId) && Map.m_TotalOverhang != std::max(0, m_ClientCount - Map.MapSize());
			if(Map.m_DoSeeOthersByVote || SendOverhang)
			{
				m_vUpdates[i] = EUpdate::ALL;
				continue;
			}
			Map.UpdateOverhang(m_ClientCount);
			m_vUpdates[i] = Map.FindNearest(m_vSearches[Thread]) ? EUpdate::APPLY_NEAREST : EUpdate::NONE;
		}
	});
	for(int i = 0; i < NumClients; i++)
	{
		CPlayerMap &Map = m_vMaps[FirstClientId + i * UpdateRate];
		if(m_vUpdates[i] == EUpdate::ALL)
			Map.Update();
		else if(m_vUpdates[i] == EUpdate::APPLY_NEAREST)
			Map.ApplyNearest();
	}
}

void CPlayerMapping::CPlayerMap::UpdateNearest()
{
	UpdateOverhang(m_pPlayerMapping->m_ClientCount);
	if(FindNearest(m_pPlayerMapping->m_vSearches[0]))
		ApplyNearest();
}

bool CPlayerMapping::CPlayerMap::FindNearest(CNearestSearch &Search)
{
	using EMark = CNearestSearch::EMark;
	using CCandidate = CNearestSearch::CCandidate;
	const CGameContext *pGameServer = m_pPlayerMapping->GameServer();
	const CPlayer *pPlayer = Player();
	const CTeamsCore &TeamsCore = pGameServer->m_pController->Teams().m_Core;
	std::vector<EMark> &vMarks = Search.m_vMarks;
	std::vector<CCandidate> &vCandidates = Search.m_vCandidates;
	std::vector<int> &vWanted = Search.m_vWanted;
	const std::vector<int> &vPlayers = m_pPlayerMapping->m_vPlayers;

	if(MapId(m_ClientId) == -1)
		return false;

	const int FullSize = MapSize();
	const int Size = FullSize - m_NumSeeOthers;
	std::copy_n(m_pMap, MAX_CLIENTS, m_aNearest);
	int NumFree = Size;
	const CPlayerMap *pDummyMap = nullptr;
	for(int i = 0; i < FullSize; i++)
	{
		if(m_pMap[i] == -1)
			continue;
		const bool Fixed = m_aReserved[i] || i >= Size;
		vMarks[m_pMap[i]] = Fixed ? EMark::KEEP : EMark::MAPPED;
		if(m_aReserved[i] && i < Size)
			NumFree--;
		if(m_aReserved[i] && m_pMap[i] != m_ClientId)
			pDummyMap = &m_pPlayerMapping->m_vMaps[m_pMap[i]];
	}

	const int Tick = pGameServer->Server()->Tick();
	if(pDummyMap && Tick >= m_NextTeamsStateTick)
	{
		m_UpdateTeamsState = true;
		m_NextTeamsStateTick = Tick + pGameServer->Server()->TickSpeed();
	}

	const size_t MaxAdded = std::ceil(pGameServer->m_PlayerSnapCache.Detail(m_ClientId) * ms_MaxAddedPlayers);
	vWanted.clear();
	const auto &&IsIngame = [&](int ClientId) {
		return pGameServer->m_apPlayers[ClientId] && pGameServer->Server()->ClientIngame(ClientId);
	};
	const auto &&AddWanted = [&](int ClientId) {
		if(NumFree == 0 || !IsIngame(ClientId))
			return;
		if(vMarks[ClientId] == EMark::MAPPED)
		{
			vMarks[ClientId] = EMark::KEEP;
			NumFree--;
		}
		else if(vMarks[ClientId] == EMark::NONE && vWanted.size() < MaxAdded)
		{
			vMarks[ClientId] = EMark::WANTED;
			vWanted.push_back(ClientId);
			NumFree--;
		}
	};

	const bool Spectating = pPlayer->GetTeam() == TEAM_SPECTATORS || pPlayer->IsPaused();
	const int PlayerId = Spectating && pPlayer->SpectatorId() >= 0 ? pPlayer->SpectatorId() : m_ClientId;
	if(PlayerId != m_ClientId)
		AddWanted(PlayerId);

	const int Team = TeamsCore.Team(m_ClientId);
	if(m_pPlayerMapping->ReserveTeamSlots(Team, m_ClientId))
	{
		for(int i = m_pPlayerMapping->m_vFirstTeamPlayer[Team]; i < m_pPlayerMapping->m_vFirstTeamPlayer[Team + 1]; i++)
		{
			const int ClientId = m_pPlayerMapping->m_vTeamPlayers[i];
			if(TeamsCore.Team(ClientId) == Team)
				AddWanted(ClientId);
		}
	}

	const CGameWorld &World = pGameServer->m_World;
	const vec2 ViewPos = pPlayer->m_ViewPos;
	const int PlayerTeam = TeamsCore.Team(PlayerId);
	int ShowOthers = pPlayer->m_ShowOthers;
	if(PlayerTeam == TeamsCore.TeamSuper() || (Spectating && pPlayer->SpectatorId() == SPEC_FREEVIEW && !pPlayer->m_SpecTeam))
		ShowOthers = SHOW_OTHERS_ON;
	else if(Spectating && pPlayer->SpectatorId() == SPEC_FREEVIEW)
		ShowOthers = SHOW_OTHERS_ONLY_TEAM;
	const bool HidesTeams = ShowOthers == SHOW_OTHERS_OFF || ShowOthers == SHOW_OTHERS_ONLY_TEAM;
	const auto &&IsHidden = [&](int ClientId) {
		return HidesTeams && !TeamsCore.CanInteract(PlayerId, ClientId) && (ShowOthers == SHOW_OTHERS_OFF || TeamsCore.Team(ClientId) != PlayerTeam);
	};
	const bool CanInteract = World.Character(PlayerId) && !World.m_Core.IsAlone(PlayerId);
	const auto &&IsInteracting = [&](vec2 Pos, int ClientId) {
		return CanInteract && World.m_Core.IsSameLayer(PlayerId, ClientId) && distance_squared(Pos, ViewPos) < ms_InteractionDistance * ms_InteractionDistance;
	};
	const auto &&KeepClosest = [](std::vector<CCandidate> &vPlayersInView, size_t NumPlayers) {
		if(vPlayersInView.size() <= NumPlayers)
			return;
		std::nth_element(vPlayersInView.begin(), vPlayersInView.begin() + NumPlayers, vPlayersInView.end(), [](const CCandidate &Left, const CCandidate &Right) { return Left.m_Distance < Right.m_Distance; });
		vPlayersInView.resize(NumPlayers);
	};

	int NumInteracting = 0;
	vCandidates.clear();
	const auto &&AddCandidate = [&](vec2 Pos, int ClientId) {
		if((vMarks[ClientId] != EMark::NONE && vMarks[ClientId] != EMark::MAPPED) || IsHidden(ClientId))
			return;
		float Distance = distance_squared(Pos, ViewPos);
		if(vMarks[ClientId] == EMark::MAPPED)
			Distance *= 0.7f;
		if(IsInteracting(Pos, ClientId))
		{
			Distance -= 1e8f;
			NumInteracting++;
		}
		vCandidates.push_back({Distance, ClientId});
	};
	if(PlayerTeam != TEAM_FLOCK)
	{
		for(int i = m_pPlayerMapping->m_vFirstTeamPlayer[PlayerTeam]; i < m_pPlayerMapping->m_vFirstTeamPlayer[PlayerTeam + 1]; i++)
		{
			const int ClientId = m_pPlayerMapping->m_vTeamPlayers[i];
			const CCharacter *pCharacter = World.Character(ClientId);
			if(pCharacter && TeamsCore.Team(ClientId) == PlayerTeam && !NetworkClipped(pGameServer, m_ClientId, pCharacter->m_Pos))
				AddCandidate(pCharacter->m_Pos, ClientId);
		}
	}
	for(int View = 0; View < CGameWorld::NUM_VIEWS && NumInteracting < NumFree; View++)
	{
		if(HidesTeams && (PlayerTeam != TEAM_FLOCK || View == CGameWorld::VIEW_TEAMS))
			continue;
		if(ShowOthers == SHOW_OTHERS_OFF && (TeamsCore.GetSolo(PlayerId) || View == CGameWorld::VIEW_FLOCK_SOLO))
			continue;
		World.ForEachCharacterInView(View, ViewPos, pPlayer->m_NetworkClipRadius, [&](vec2 Pos, int ClientId) {
			if(PlayerTeam == TEAM_FLOCK || TeamsCore.Team(ClientId) != PlayerTeam)
				AddCandidate(Pos, ClientId);
		});
	}

	std::vector<CCandidate> &vMapped = Search.m_vMapped;
	vMapped.clear();
	for(int i = 0; i < Size; i++)
	{
		const int ClientId = m_pMap[i];
		if(ClientId == -1 || vMarks[ClientId] != EMark::MAPPED || IsHidden(ClientId) || !World.Character(ClientId))
			continue;
		const vec2 Pos = World.Character(ClientId)->m_Pos;
		const bool IsInView = absolute(Pos.x - ViewPos.x) <= pPlayer->m_NetworkClipRadius.x && absolute(Pos.y - ViewPos.y) <= pPlayer->m_NetworkClipRadius.y;
		if(IsInView && !IsInteracting(Pos, ClientId))
			vMapped.push_back({distance_squared(Pos, ViewPos), ClientId});
	}
	KeepClosest(vMapped, std::max(NumFree - NumInteracting - ms_MaxReplacedPlayers, 0));
	for(const CCandidate &Mapped : vMapped)
		AddWanted(Mapped.m_ClientId);
	std::erase_if(vCandidates, [&](const CCandidate &Candidate) { return vMarks[Candidate.m_ClientId] == EMark::KEEP; });

	KeepClosest(vCandidates, NumFree);
	std::erase_if(vCandidates, [&](const CCandidate &Candidate) {
		const bool Mapped = vMarks[Candidate.m_ClientId] == EMark::MAPPED;
		if(Mapped)
			AddWanted(Candidate.m_ClientId);
		return Mapped;
	});
	KeepClosest(vCandidates, MaxAdded - vWanted.size());
	for(const CCandidate &Candidate : vCandidates)
		AddWanted(Candidate.m_ClientId);

	const auto &&IsUsable = [&](int MapId) { return m_aNearest[MapId] == -1 && Tick >= m_aNextUseTick[MapId]; };

	size_t NumAdded = 0;
	for(size_t i = 0; pDummyMap && i < vWanted.size(); i++)
	{
		const int MapId = pDummyMap->MapId(vWanted[i]);
		if(MapId == -1 || MapId >= Size || !IsUsable(MapId))
			continue;
		m_aNearest[MapId] = vWanted[i];
		std::swap(vWanted[i], vWanted[NumAdded]);
		NumAdded++;
	}
	for(const bool AnyPlace : {false, true})
	{
		for(int i = 0; i < Size && NumAdded < vWanted.size(); i++)
		{
			if(!IsUsable(i) || (!AnyPlace && pDummyMap && pDummyMap->m_pMap[i] != -1))
				continue;
			m_aNearest[i] = vWanted[NumAdded];
			NumAdded++;
		}
	}
	int NumEmpty = std::count(m_aNearest, m_aNearest + Size, -1);
	const int NumMissing = vWanted.size() - NumAdded;
	const int MinEmpty = NumMissing + (vPlayers.size() > (size_t)Size ? Size / ms_EmptyPlaces : 0);

	const auto &&Fill = [&](int MapId, int ClientId) {
		if(vMarks[ClientId] != EMark::NONE || !IsIngame(ClientId))
			return;
		vMarks[ClientId] = EMark::KEEP;
		m_aNearest[MapId] = ClientId;
		NumAdded++;
		NumEmpty--;
	};
	for(int i = 0; pDummyMap && i < Size && NumEmpty > MinEmpty && NumAdded < MaxAdded; i++)
	{
		if(IsUsable(i) && pDummyMap->m_pMap[i] != -1)
			Fill(i, pDummyMap->m_pMap[i]);
	}
	size_t NumChecked = 0;
	const size_t MaxChecked = std::min<size_t>(vPlayers.size(), MAX_CLIENTS);
	for(int i = 0; i < Size && NumEmpty > MinEmpty && NumAdded < MaxAdded && NumChecked < MaxChecked; i++)
	{
		while(IsUsable(i) && NumChecked < MaxChecked)
		{
			Fill(i, vPlayers[(m_ClientId + m_NextFill) % vPlayers.size()]);
			m_NextFill++;
			NumChecked++;
		}
	}

	for(int i = 0; i < Size && NumEmpty < MinEmpty; i++)
	{
		const int OldClientId = m_aNearest[i];
		if(OldClientId == -1 || vMarks[OldClientId] != EMark::MAPPED)
			continue;
		vMarks[OldClientId] = EMark::NONE;
		m_aNearest[i] = -1;
		NumEmpty++;
	}

	for(int i = 0; i < FullSize; i++)
	{
		if(m_aNearest[i] != -1)
			vMarks[m_aNearest[i]] = EMark::NONE;
	}
	for(const int ClientId : vWanted)
		vMarks[ClientId] = EMark::NONE;

	UpdateStrongWeakIds(m_aNearest);
	return m_UpdateTeamsState || !std::equal(m_aNearest, m_aNearest + FullSize, m_pMap);
}

void CPlayerMapping::CPlayerMap::ApplyNearest()
{
	const int Size = MapSize();
	for(int i = 0; i < Size; i++)
	{
		if(m_aNearest[i] == -1)
			Remove(i);
		else if(m_aNearest[i] != m_pMap[i])
			Add(i, m_aNearest[i], false);
	}

	if(m_UpdateTeamsState)
	{
		m_pPlayerMapping->GameServer()->m_pController->Teams().SendTeamsState(m_ClientId);
		m_UpdateTeamsState = false;
	}
}

void CPlayerMapping::CPlayerMap::UpdateStrongWeakIds(const int *pMap)
{
	const CGameWorld &World = m_pPlayerMapping->GameServer()->m_World;
	uint64_t aInsertOrders[MAX_CLIENTS] = {};
	for(int i = 0; i < MapSize(); i++)
	{
		if(pMap[i] != -1)
			aInsertOrders[i] = World.InsertOrder(pMap[i]) + 1;
	}

	for(int i = 0; i < MAX_CLIENTS; i++)
	{
		const int MapId = m_aStrongWeakOrder[i];
		int Index = i;
		for(; Index > 0 && aInsertOrders[m_aStrongWeakOrder[Index - 1]] < aInsertOrders[MapId]; Index--)
			m_aStrongWeakOrder[Index] = m_aStrongWeakOrder[Index - 1];
		m_aStrongWeakOrder[Index] = MapId;
	}
	for(int StrongWeakId = 0; StrongWeakId < MAX_CLIENTS; StrongWeakId++)
		Player()->m_aStrongWeakId[m_aStrongWeakOrder[StrongWeakId]] = StrongWeakId;
}

void CPlayerMapping::CPlayerMap::UpdateTeamNumbers(int *pNumbers)
{
	const CTeamsCore &TeamsCore = m_pPlayerMapping->GameServer()->m_pController->Teams().m_Core;
	const int NumTeams = m_pPlayerMapping->GameServer()->m_pController->Teams().ClientNumTeams(m_ClientId);
	const int NumSlots = MapSize();

	std::bitset<NUM_DDRACE_TEAMS> UsedNumbers;
	UsedNumbers.set(TEAM_FLOCK);
	std::vector<int> &vNumbers = m_pPlayerMapping->m_vTeamNumbers;
	for(int i = 0; i < NumSlots; i++)
	{
		if(m_pMap[i] == -1)
			continue;
		const int Team = TeamsCore.Team(m_pMap[i]);
		vNumbers[Team] = Team == TeamsCore.TeamSuper() ? NumTeams - 1 : (Team < NumTeams - 1 ? Team : -1);
		if(vNumbers[Team] != -1)
			UsedNumbers.set(vNumbers[Team]);
	}

	std::erase_if(m_vTeamNumbers, [&](const CTeamNumber &TeamNumber) {
		return UsedNumbers.test(TeamNumber.m_Number) || vNumbers[TeamNumber.m_Team] != -1;
	});
	for(const CTeamNumber &TeamNumber : m_vTeamNumbers)
	{
		UsedNumbers.set(TeamNumber.m_Number);
		vNumbers[TeamNumber.m_Team] = TeamNumber.m_Number;
	}

	int Number = NumTeams - 2;
	for(int i = 0; i < NumSlots; i++)
	{
		if(m_pMap[i] == -1)
			continue;
		const int Team = TeamsCore.Team(m_pMap[i]);
		if(vNumbers[Team] == -1)
		{
			while(Number > TEAM_FLOCK && UsedNumbers.test(Number))
				Number--;
			vNumbers[Team] = Number;
			if(Number != TEAM_FLOCK)
				m_vTeamNumbers.push_back({Team, Number--});
		}
		pNumbers[i] = vNumbers[Team];
	}
}

int CPlayerMapping::TeamNumber(int Team, int ClientId) const
{
	const int NumTeams = m_pGameServer->m_pController->Teams().ClientNumTeams(ClientId);
	if(Team == m_pGameServer->TeamSuper())
		return NumTeams - 1;
	if(Team < NumTeams - 1)
		return Team;
	for(const CPlayerMap::CTeamNumber &TeamNumber : m_vMaps[ClientId].m_vTeamNumbers)
	{
		if(TeamNumber.m_Team == Team)
			return TeamNumber.m_Number;
	}
	return TEAM_FLOCK;
}

void CPlayerMapping::OnTeamChange(int ClientId)
{
	for(const CViewer &Viewer : m_vvViewers[ClientId])
		m_vMaps[Viewer.m_ClientId].m_UpdateTeamsState = true;
}

void CPlayerMapping::OnClientDrop(int ClientId)
{
	if(!m_UseNearest)
		return;

	m_vMaps[ClientId].Clear();
	const std::vector<CViewer> vViewers = m_vvViewers[ClientId];
	for(const CViewer &Viewer : vViewers)
		m_vMaps[Viewer.m_ClientId].Remove(Viewer.m_MapId);
}

void CPlayerMapping::RemoveViewer(int ClientId, int ViewerIndex)
{
	if(!m_UseNearest)
		return;

	std::vector<CViewer> &vViewers = m_vvViewers[ClientId];
	const CViewer Last = vViewers.back();
	vViewers[ViewerIndex] = Last;
	m_vMaps[Last.m_ClientId].m_aViewerIndex[Last.m_MapId] = ViewerIndex;
	vViewers.pop_back();
}
