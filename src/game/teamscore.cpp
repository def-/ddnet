/* (c) Shereef Marzouk. See "licence DDRace.txt" and the readme.txt in the root of the distribution for more information. */
#include "teamscore.h"

#include <base/dbg.h>

#include <engine/shared/config.h>

#include <algorithm>

CTeamsCore::CTeamsCore()
{
	Reset(MAX_CLIENTS);
}

bool CTeamsCore::SameTeam(int ClientId1, int ClientId2) const
{
	return Team(ClientId1) == TeamSuper() || Team(ClientId2) == TeamSuper() || Team(ClientId1) == Team(ClientId2);
}

void CTeamsCore::Team(int ClientId, int Team)
{
	dbg_assert(Team >= TEAM_FLOCK && Team < std::max<int>(m_NumDDRaceTeams, NUM_DDRACE_TEAMS), "Invalid Team: %d", Team);
	m_vClients[ClientId].m_Team = Team;
}

bool CTeamsCore::CanKeepHook(int ClientId1, int ClientId2) const
{
	if(Team(ClientId1) == TeamSuper() || Team(ClientId2) == TeamSuper() || ClientId1 == ClientId2)
		return true;
	return Team(ClientId1) == Team(ClientId2);
}

bool CTeamsCore::CanCollide(int ClientId1, int ClientId2) const
{
	const CClient &Client1 = m_vClients[ClientId1];
	const CClient &Client2 = m_vClients[ClientId2];
	if(Client1.m_Team == TeamSuper() || Client2.m_Team == TeamSuper() || ClientId1 == ClientId2)
		return true;
	if(Client1.m_Solo || Client2.m_Solo || Client1.m_Crowded || Client2.m_Crowded)
		return false;
	return Client1.m_Team == Client2.m_Team;
}

bool CTeamsCore::CanInteract(int ClientId1, int ClientId2) const
{
	const CClient &Client1 = m_vClients[ClientId1];
	const CClient &Client2 = m_vClients[ClientId2];
	if(Client1.m_Team == TeamSuper() || Client2.m_Team == TeamSuper() || ClientId1 == ClientId2)
		return true;
	if(Client1.m_Solo || Client2.m_Solo)
		return false;
	return Client1.m_Team == Client2.m_Team;
}

void CTeamsCore::Reset(int MaxClients)
{
	const int NumClients = std::max<int>(MaxClients, MAX_CLIENTS);
	m_NumDDRaceTeams = NumClients + 1;

	m_vClients.assign(NumClients, CClient());
	if(g_Config.m_SvTeam == SV_TEAM_FORCED_SOLO)
	{
		for(int ClientId = 0; ClientId < NumClients; ClientId++)
			m_vClients[ClientId].m_Team = ClientId;
	}
}

void CTeamsCore::SetSolo(int ClientId, bool Value)
{
	dbg_assert(ClientId >= 0 && ClientId < (int)m_vClients.size(), "Invalid client id");
	m_vClients[ClientId].m_Solo = Value;
}

bool CTeamsCore::GetSolo(int ClientId) const
{
	if(ClientId < 0 || ClientId >= (int)m_vClients.size())
		return false;
	return m_vClients[ClientId].m_Solo;
}
