/* (c) Shereef Marzouk. See "licence DDRace.txt" and the readme.txt in the root of the distribution for more information. */
#ifndef GAME_TEAMSCORE_H
#define GAME_TEAMSCORE_H

#include <engine/shared/protocol.h>

#include <vector>

enum
{
	TEAM_FLOCK = 0,
	TEAM_SUPER = MAX_CLIENTS,
	NUM_DDRACE_TEAMS = TEAM_SUPER + 1,
	SERVER_MAX_DDRACE_TEAMS = SERVER_MAX_CLIENTS + 1,
	LEGACY_TEAM_SUPER = LEGACY_MAX_CLIENTS,
	VANILLA_TEAM_SUPER = VANILLA_MAX_CLIENTS
};

// do not change the values of the following enum
enum
{
	SV_TEAM_FORBIDDEN = 0, // teams are disabled on the map
	SV_TEAM_ALLOWED = 1, // teams are enabled on the map, but optional
	SV_TEAM_MANDATORY = 2, // map must be played with a team
	SV_TEAM_FORCED_SOLO = 3 // map forces a random team for each individual player
};

class CTeamsCore
{
	class CClient
	{
	public:
		int m_Team = TEAM_FLOCK;
		bool m_Solo = false;
		bool m_Crowded = false;
	};
	std::vector<CClient> m_vClients;

public:
	int m_NumDDRaceTeams;

	CTeamsCore();

	int TeamSuper() const
	{
		return m_NumDDRaceTeams - 1;
	}

	bool SameTeam(int ClientId1, int ClientId2) const;

	bool CanKeepHook(int ClientId1, int ClientId2) const;
	bool CanCollide(int ClientId1, int ClientId2) const;
	bool CanInteract(int ClientId1, int ClientId2) const;

	int Team(int ClientId) const { return m_vClients[ClientId].m_Team; }
	void Team(int ClientId, int Team);

	void Reset(int MaxClients);
	void SetSolo(int ClientId, bool Value);
	bool GetSolo(int ClientId) const;

	void SetCrowded(int ClientId, bool Value) { m_vClients[ClientId].m_Crowded = Value; }
	bool IsCrowded(int ClientId) const { return m_vClients[ClientId].m_Crowded; }
};

#endif
