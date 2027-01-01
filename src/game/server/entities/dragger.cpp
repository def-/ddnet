/* (c) Shereef Marzouk. See "licence DDRace.txt" and the readme.txt in the root of the distribution for more information. */
#include "dragger.h"

#include "character.h"
#include "dragger_beam.h"

#include <engine/server.h>
#include <engine/shared/config.h>

#include <generated/protocol.h>

#include <game/mapitems.h>
#include <game/server/gamecontext.h>
#include <game/server/player.h>
#include <game/server/teams.h>

#include <set>

CDragger::CDragger(CGameWorld *pGameWorld, vec2 Pos, float Strength, bool IgnoreWalls, int Layer, int Number) :
	CEntity(pGameWorld, CGameWorld::ENTTYPE_LASER, true)
{
	m_Core = vec2(0.0f, 0.0f);
	m_Pos = Pos;
	m_Strength = Strength;
	m_IgnoreWalls = IgnoreWalls;
	m_Layer = Layer;
	m_Number = Number;
	m_EvalTick = Server()->Tick();

	GameWorld()->InsertEntity(this);
}

void CDragger::Tick()
{
	if(Server()->Tick() % (int)(Server()->TickSpeed() * 0.15f) == 0)
	{
		m_EvalTick = Server()->Tick();
		GameServer()->Collision()->MoverSpeed(m_Pos.x, m_Pos.y, &m_Core);
		m_Pos += m_Core;

		// Adopt the new position for all outgoing laser beams
		for(const auto &[TargetId, pDraggerBeam] : m_DraggerBeams)
		{
			pDraggerBeam->SetPos(m_Pos);
		}

		LookForPlayersToDrag();
	}
}

void CDragger::LookForPlayersToDrag()
{
	// The closest player (within range) in a team is selected as the target
	std::map<int, int> ClosestTargetIdInTeam;
	std::set<int> CanStillBeTeamTarget;
	std::set<int> TargetIds;
	std::map<int, int> MinDistInTeam;

	for(CCharacter *pTarget : GameServer()->m_World.CharactersInRange(m_Pos, g_Config.m_SvDraggerRange - CCharacterCore::PhysicalSize(), -1))
	{
		const int &TargetTeam = pTarget->Team();

		// Do not create a dragger beam for super player
		if(TargetTeam == GameServer()->TeamSuper())
		{
			continue;
		}
		// If the dragger is disabled for the target's team, no dragger beam will be generated
		if(m_Layer == LAYER_SWITCH && m_Number > 0 &&
			!Switchers()[m_Number].m_vStatus[TargetTeam])
		{
			continue;
		}

		// Dragger beams can be created only for reachable, alive players
		if(pTarget->IsAlive() && !GameServer()->Collision()->IsLaserBlocked(m_Pos, pTarget->m_Pos, m_IgnoreWalls, m_aObstacles))
		{
			const int &TargetClientId = pTarget->GetPlayer()->GetCid();
			// Solo players are dragged independently from the rest of the team
			if(pTarget->Teams()->m_Core.GetSolo(TargetClientId))
			{
				TargetIds.insert(TargetClientId);
			}
			else
			{
				int Distance = distance(pTarget->m_Pos, m_Pos);
				if(MinDistInTeam[TargetTeam] == 0 || MinDistInTeam[TargetTeam] > Distance)
				{
					MinDistInTeam[TargetTeam] = Distance;
					ClosestTargetIdInTeam[TargetTeam] = TargetClientId;
				}
				CanStillBeTeamTarget.insert(TargetClientId);
			}
		}
	}

	// Set the closest player for each team as a target if the team does not have a target player yet
	std::erase_if(m_TargetIdInTeam, [&](const auto &Target) { return !CanStillBeTeamTarget.contains(Target.second); });
	m_TargetIdInTeam.insert(ClosestTargetIdInTeam.begin(), ClosestTargetIdInTeam.end());
	for(const auto &[Team, TargetId] : m_TargetIdInTeam)
	{
		TargetIds.insert(TargetId);
	}

	for(const int TargetId : TargetIds)
	{
		// Create Dragger Beams which have not been created yet
		if(!m_DraggerBeams.contains(TargetId))
		{
			CDraggerBeam *pDraggerBeam = new CDraggerBeam(&GameServer()->m_World, this, m_Pos, m_Strength, m_IgnoreWalls, TargetId, m_Layer, m_Number);
			m_DraggerBeams[TargetId] = pDraggerBeam;
			// The generated dragger beam is placed in the first position in the tick sequence and would therefore
			// no longer be executed automatically in this tick. To execute the dragger beam nevertheless already
			// this tick we call it manually (we do this to keep the old game logic)
			pDraggerBeam->Tick();
		}
	}
	// Remove dragger beams that have not yet been deleted
	for(auto It = m_DraggerBeams.begin(); It != m_DraggerBeams.end();)
	{
		const auto [TargetId, pDraggerBeam] = *It++;
		if(!TargetIds.contains(TargetId))
			pDraggerBeam->Reset();
	}
}

void CDragger::RemoveDraggerBeam(int ClientId)
{
	m_DraggerBeams.erase(ClientId);
}

std::optional<int> CDragger::DraggerBeamUsingDraggerId(int SnappingClientId)
{
	// At most one dragger beam uses the dragger id for a given snapping client,
	// in which case the dragger itself must not be snapped
	CCharacter *pSnapChar = GameServer()->GetPlayerChar(SnappingClientId);
	if(!pSnapChar)
		return std::nullopt;

	const int SnapTeam = pSnapChar->Team();
	if(SnapTeam == GameServer()->TeamSuper())
		return std::nullopt;

	const auto Target = m_TargetIdInTeam.find(SnapTeam);
	const int TargetClientId = pSnapChar->Teams()->m_Core.GetSolo(SnappingClientId) || Target == m_TargetIdInTeam.end() ?
					   SnappingClientId :
					   Target->second;
	if(!m_DraggerBeams.contains(TargetClientId))
		return std::nullopt;

	CCharacter *pTargetChar = GameServer()->GetPlayerChar(TargetClientId);
	if(!pTargetChar || pTargetChar->Team() != SnapTeam)
		return std::nullopt;

	return TargetClientId;
}

bool CDragger::WillDraggerBeamUseDraggerId(int TargetClientId, int SnappingClientId)
{
	return DraggerBeamUsingDraggerId(SnappingClientId) == TargetClientId;
}

void CDragger::Reset()
{
	m_MarkedForDestroy = true;
}

void CDragger::Snap(int SnappingClient)
{
	// Only players with the dragger in their field of view or who want to see everything will receive the snap
	if(NetworkClipped(SnappingClient) || !GetId().has_value())
		return;

	// Send the dragger in its resting position if the player would not otherwise see a dragger beam within its own team
	if(DraggerBeamUsingDraggerId(SnappingClient).has_value())
		return;

	int SnappingClientVersion = GameServer()->GetClientVersion(SnappingClient);

	int Subtype = (m_IgnoreWalls ? 1 : 0) | (std::clamp(round_to_int(m_Strength - 1.f), 0, 2) << 1);

	int StartTick;
	if(SnappingClientVersion >= VERSION_DDNET_ENTITY_NETOBJS)
	{
		StartTick = -1;
	}
	else
	{
		// Emulate turned off blinking dragger for old clients
		CCharacter *pChar = GameServer()->GetPlayerChar(SnappingClient);
		if(SnappingClient != SERVER_DEMO_CLIENT &&
			(GameServer()->m_apPlayers[SnappingClient]->GetTeam() == TEAM_SPECTATORS ||
				GameServer()->m_apPlayers[SnappingClient]->IsPaused()) &&
			GameServer()->m_apPlayers[SnappingClient]->SpectatorId() != SPEC_FREEVIEW)
			pChar = GameServer()->GetPlayerChar(GameServer()->m_apPlayers[SnappingClient]->SpectatorId());

		int Tick = (Server()->Tick() % Server()->TickSpeed()) % 11;
		if(pChar && m_Layer == LAYER_SWITCH && m_Number > 0 &&
			!Switchers()[m_Number].m_vStatus[pChar->Team()] && !Tick)
			return;

		StartTick = m_EvalTick;
		if(StartTick < Server()->Tick() - 4)
			StartTick = Server()->Tick() - 4;
		else if(StartTick > Server()->Tick())
			StartTick = Server()->Tick();
	}

	GameServer()->SnapLaserObject(CSnapContext(SnappingClientVersion, Server()->IsSixup(SnappingClient), SnappingClient), GetId().value(),
		m_Pos, m_Pos, StartTick, -1, LASERTYPE_DRAGGER, Subtype, m_Number);
}

void CDragger::SwapClients(int Client1, int Client2)
{
	std::swap(m_DraggerBeams[Client1], m_DraggerBeams[Client2]);
	std::erase_if(m_DraggerBeams, [](const auto &DraggerBeam) { return DraggerBeam.second == nullptr; });
	for(auto &[Team, TargetId] : m_TargetIdInTeam)
	{
		TargetId = TargetId == Client1 ? Client2 : (TargetId == Client2 ? Client1 : TargetId);
	}
}
