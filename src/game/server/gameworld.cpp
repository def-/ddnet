/* (c) Magnus Auvinen. See licence.txt in the root of the distribution for more information. */
/* If you are missing that file, acquire a complete release at teeworlds.com.                */

#include "gameworld.h"

#include "entities/character.h"
#include "entity.h"
#include "gamecontext.h"
#include "gamecontroller.h"
#include "player.h"

#include <engine/shared/config.h>
#include <engine/shared/snapshot.h>
#include <engine/shared/worker_threads.h>

#include <game/collision.h>

#include <algorithm>
#include <bitset>
#include <set>
#include <span>
#include <utility>

static constexpr int CHARACTERS_PER_CHUNK = 64;

class CTickMove
{
public:
	int m_ClientId;
	CCharacter *m_pCharacter;
	CCharacter::CMove m_Move;
	vec2 m_Min;
	vec2 m_Max;
	bool m_IsAlone;
	bool m_IsFar;
	bool m_CanCollide;
	int m_Thread;
	int m_FirstCollider;
	int m_NumColliders;
	bool m_NeedsUpdate;
	bool m_HasSound;
};

class CGameWorld::CTickThread
{
public:
	std::vector<int> m_vNearClientIds;
	std::vector<int> m_vColliders;
	std::vector<int> m_vTeleportingClientIds;
	vec2 m_MaxMoveSize;
	std::vector<std::pair<int, CCharacter::CTickEffects::CArea>> m_vTargets;
	std::vector<std::pair<int, CCharacter::CTickEffects::CArea>> m_vHooks;
};

//////////////////////////////////////////////////
// game world
//////////////////////////////////////////////////

CGameWorld::CEntityIterator::CEntityIterator(CGameWorld *pWorld, CEntity *pFirstEntity) :
	m_pWorld(pWorld),
	m_pNext(pFirstEntity)
{
	m_pWorld->m_vpEntityIterators.push_back(this);
}

CGameWorld::CEntityIterator::CEntityIterator(CGameWorld *pWorld, int EntityType) :
	m_pWorld(pWorld)
{
	dbg_assert(EntityType >= 0 && EntityType < NUM_ENTTYPES, "Invalid EntityType: %d", EntityType);
	m_pNext = m_pWorld->m_apFirstEntityTypes[EntityType];
	m_pWorld->m_vpEntityIterators.push_back(this);
}

CGameWorld::CEntityIterator::~CEntityIterator()
{
	dbg_assert(m_pWorld->m_vpEntityIterators.back() == this, "Inconsistent entity iterator removal");
	m_pWorld->m_vpEntityIterators.pop_back();
}

void CGameWorld::CEntityIterator::AllowEntityRemoval()
{
	m_AllowEntityRemoval = true;
}

CEntity *CGameWorld::CEntityIterator::Next()
{
	CEntity *pResult = m_pNext;
	if(m_pNext != nullptr)
	{
		m_pNext = m_pNext->m_pNextTypeEntity;
	}
	return pResult;
}

CGameWorld::CGameWorld()
{
	m_pGameServer = nullptr;
	m_pConfig = nullptr;
	m_pServer = nullptr;

	m_Paused = false;
	m_ResetRequested = false;
	std::fill(std::begin(m_apFirstEntityTypes), std::end(m_apFirstEntityTypes), nullptr);
}

CGameWorld::~CGameWorld()
{
	// delete all entities
	for(auto &pFirstEntityType : m_apFirstEntityTypes)
		while(pFirstEntityType)
			delete pFirstEntityType; // NOLINT(clang-analyzer-cplusplus.NewDelete)
}

void CGameWorld::SetGameServer(CGameContext *pGameServer)
{
	m_pGameServer = pGameServer;
	m_pConfig = m_pGameServer->Config();
	m_pServer = m_pGameServer->Server();
}

void CGameWorld::Init(CCollision *pCollision, CTuningParams *pTuningList)
{
	const int MaxClients = Server()->MaxClients();
	m_Core.InitCharacters(MaxClients);
	m_Core.InitSwitchers(pCollision->m_HighestSwitchNumber, std::max<int>(MaxClients, MAX_CLIENTS) + 1);
	m_pTuningList = pTuningList;

	m_UseGrid = MaxClients > MAX_CLIENTS;
	if(m_UseGrid)
	{
		m_vpCharacters.resize(MaxClients);
		m_CharacterGrid.Init(MaxClients);
		m_LayerGrid.Init(MaxClients);
		m_vInsertOrder.resize(MaxClients);
		m_vCharacterOrder.reserve(MaxClients);
		m_vTickThreads.resize(Server()->WorkerThreads()->NumThreads());
		m_TickGroups.Init(MaxClients);
		m_vIsTeamAffected = std::vector<std::atomic<bool>>(MaxClients + 1);
	}
}

void CGameWorld::UpdateCharacter(int ClientId)
{
	if(!m_UseGrid)
		return;

	m_Core.UpdateCharacter(ClientId);
	const int Layer = m_Core.Layer(ClientId);
	if(m_vpCharacters[ClientId] && Layer != CPositionGrid::NO_LAYER)
	{
		const vec2 Pos = m_vpCharacters[ClientId]->m_Pos;
		m_CharacterGrid.Update(ClientId, 0, Pos);
		m_LayerGrid.Update(ClientId, Layer, Pos);
	}
}

bool CGameWorld::NeedsUpdate(int ClientId) const
{
	return m_Core.NeedsUpdate(ClientId) || m_LayerGrid.NeedsUpdate(ClientId, m_Core.Layer(ClientId), m_vpCharacters[ClientId]->m_Pos);
}

void CGameWorld::FindCharacters(vec2 Pos0, vec2 Pos1, float Radius, std::vector<int> &vClientIds) const
{
	m_CharacterGrid.Find(Pos0, Pos1, Radius, 0, vClientIds);
}

void CGameWorld::FindColliding(int ClientId, vec2 Pos0, vec2 Pos1, float Radius, std::vector<int> &vClientIds) const
{
	const CTeamsCore &Teams = m_pGameServer->m_pController->Teams().m_Core;
	int Layer = m_LayerGrid.Layer(ClientId);
	if(Layer == CPositionGrid::NO_LAYER)
		Layer = Teams.Team(ClientId) == Teams.TeamSuper() ? (int)CWorldCore::LAYER_SUPER : CWorldCore::LAYER_TEAMS + Teams.Team(ClientId);

	if(Layer == CWorldCore::LAYER_SUPER)
	{
		FindCharacters(Pos0, Pos1, Radius, vClientIds);
		return;
	}
	if(Layer == CWorldCore::LAYER_SOLO)
		vClientIds.push_back(ClientId);
	else
		m_LayerGrid.Find(Pos0, Pos1, Radius, Layer, vClientIds);
	if(m_Core.HasSuper())
		m_LayerGrid.Find(Pos0, Pos1, Radius, CWorldCore::LAYER_SUPER, vClientIds);
}

template<typename F>
void CGameWorld::ForEachNear(int Type, vec2 Pos0, vec2 Pos1, float Radius, int CollideWith, F &&Function)
{
	if(m_UseGrid && Type == ENTTYPE_PICKUP && !m_PickupsChanged)
	{
		static thread_local std::vector<int> s_vNearPickups;
		s_vNearPickups.clear();
		const vec2 MaxDistance = vec2(1.0f, 1.0f) * (Radius + m_Pickups.m_MaxRadius + 1.0f);
		m_Pickups.m_Grid.ForEach(vec2(std::min(Pos0.x, Pos1.x), std::min(Pos0.y, Pos1.y)) - MaxDistance, vec2(std::max(Pos0.x, Pos1.x), std::max(Pos0.y, Pos1.y)) + MaxDistance, [&](const CViewGrid::CItem &Item) {
			s_vNearPickups.push_back(Item.m_Index);
			return true;
		});
		std::sort(s_vNearPickups.begin(), s_vNearPickups.end());
		for(const int Index : s_vNearPickups)
		{
			if(!Function(m_Pickups.m_vpEntities[Index]))
				return;
		}
		return;
	}

	if(!m_UseGrid || Type != ENTTYPE_CHARACTER)
	{
		for(CEntity *pEntity = m_apFirstEntityTypes[Type]; pEntity; pEntity = pEntity->m_pNextTypeEntity)
		{
			if(!Function(pEntity))
				return;
		}
		return;
	}

	static thread_local std::vector<int> s_vNearClientIds;
	s_vNearClientIds.clear();
	const float MaxDistance = Radius + CCharacterCore::PhysicalSize();
	if(CollideWith == -1)
		FindCharacters(Pos0, Pos1, MaxDistance, s_vNearClientIds);
	else
		FindColliding(CollideWith, Pos0, Pos1, MaxDistance, s_vNearClientIds);
	std::sort(s_vNearClientIds.begin(), s_vNearClientIds.end(), [this](int ClientId1, int ClientId2) {
		return m_vInsertOrder[ClientId1] > m_vInsertOrder[ClientId2];
	});
	for(const int ClientId : s_vNearClientIds)
	{
		if(!Function(m_vpCharacters[ClientId]))
			return;
	}
}

int CGameWorld::FindEntities(vec2 Pos, float Radius, CEntity **ppEnts, int Max, int Type)
{
	int Num = 0;
	ForEachNear(Type, Pos, Pos, Radius, -1, [&](CEntity *pEnt) {
		if(distance(pEnt->m_Pos, Pos) < Radius + pEnt->m_ProximityRadius)
		{
			if(ppEnts)
				ppEnts[Num] = pEnt;
			Num++;
		}
		return Num != Max;
	});

	return Num;
}

std::vector<CCharacter *> CGameWorld::CharactersInRange(vec2 Pos, float Radius, int CollideWith)
{
	std::vector<CCharacter *> vpCharacters;
	ForEachNear(ENTTYPE_CHARACTER, Pos, Pos, Radius, CollideWith, [&](CEntity *pEnt) {
		if(distance(pEnt->m_Pos, Pos) < Radius + pEnt->m_ProximityRadius)
			vpCharacters.push_back(static_cast<CCharacter *>(pEnt));
		return true;
	});
	return vpCharacters;
}

void CGameWorld::InsertEntity(CEntity *pEnt)
{
#ifdef CONF_DEBUG
	for(CEntity *pCur = m_apFirstEntityTypes[pEnt->m_ObjType]; pCur; pCur = pCur->m_pNextTypeEntity)
		dbg_assert(pCur != pEnt, "err");
#endif

	// insert it
	if(m_apFirstEntityTypes[pEnt->m_ObjType])
		m_apFirstEntityTypes[pEnt->m_ObjType]->m_pPrevTypeEntity = pEnt;
	pEnt->m_pNextTypeEntity = m_apFirstEntityTypes[pEnt->m_ObjType];
	pEnt->m_pPrevTypeEntity = nullptr;
	m_apFirstEntityTypes[pEnt->m_ObjType] = pEnt;

	if(pEnt->m_ObjType == ENTTYPE_PICKUP)
		OnPickupsChanged();
	if(m_UseGrid && pEnt->m_ObjType == ENTTYPE_CHARACTER)
	{
		CCharacter *pCharacter = static_cast<CCharacter *>(pEnt);
		const int ClientId = pCharacter->GetPlayer()->GetCid();
		m_vpCharacters[ClientId] = pCharacter;
		m_vInsertOrder[ClientId] = m_NumInserted++;
		m_vCharacterOrder.push_back(ClientId);
		UpdateCharacter(ClientId);
	}
}

void CGameWorld::RemoveEntity(CEntity *pEnt)
{
	// not in the list
	if(!pEnt->m_pNextTypeEntity && !pEnt->m_pPrevTypeEntity && m_apFirstEntityTypes[pEnt->m_ObjType] != pEnt)
		return;

	for(CEntityIterator *pEntityIterator : m_vpEntityIterators)
	{
		dbg_assert(pEntityIterator->m_AllowEntityRemoval, "Removing entities not allowed with current iterator");
	}

	// remove
	if(pEnt->m_pPrevTypeEntity)
		pEnt->m_pPrevTypeEntity->m_pNextTypeEntity = pEnt->m_pNextTypeEntity;
	else
		m_apFirstEntityTypes[pEnt->m_ObjType] = pEnt->m_pNextTypeEntity;
	if(pEnt->m_pNextTypeEntity)
		pEnt->m_pNextTypeEntity->m_pPrevTypeEntity = pEnt->m_pPrevTypeEntity;

	// keep list traversing valid
	for(CEntityIterator *pEntityIterator : m_vpEntityIterators)
	{
		if(pEntityIterator->m_pNext == pEnt)
		{
			pEntityIterator->m_pNext = pEnt->m_pNextTypeEntity;
		}
	}

	pEnt->m_pNextTypeEntity = nullptr;
	pEnt->m_pPrevTypeEntity = nullptr;

	if(pEnt->m_ObjType == ENTTYPE_PICKUP)
		OnPickupsChanged();
	if(m_UseGrid && pEnt->m_ObjType == ENTTYPE_CHARACTER)
	{
		const int ClientId = static_cast<CCharacter *>(pEnt)->GetPlayer()->GetCid();
		m_vpCharacters[ClientId] = nullptr;
		m_vCharacterOrder.erase(std::find(m_vCharacterOrder.begin(), m_vCharacterOrder.end(), ClientId));
		m_CharacterGrid.Remove(ClientId);
		m_LayerGrid.Remove(ClientId);
	}
}

//
void CGameWorld::PreSnap()
{
	constexpr float MaxShortRadius = 64.0f;
	for(CEntityView *pView : {&m_ShortEntities, &m_LongEntities})
	{
		pView->m_vpEntities.clear();
		pView->m_vItems.clear();
		pView->m_MaxRadius = 0.0f;
	}
	m_vpShortLivedEntities.assign(CSnapshot::MAX_ID + 1, nullptr);
	m_ShortLivedGrid.Clear(CSnapshot::MAX_ID + 1);
	m_MaxShortLivedRadius = 0.0f;
	m_vFirstOwnedEntity.assign(m_vpCharacters.size(), -1);
	m_vNextOwnedEntity.resize(CSnapshot::MAX_ID + 1);

	for(int i = 0; i < NUM_ENTTYPES; i++)
	{
		if(i == ENTTYPE_CHARACTER)
			continue;
		CEntityIterator Iterator(this, i);
		while(CEntity *pEntity = Iterator.Next())
		{
			vec2 From, To;
			pEntity->SnapLine(&From, &To);
			const vec2 Center = (From + To) / 2.0f;
			const float Radius = std::max(absolute(To.x - From.x), absolute(To.y - From.y)) / 2.0f;
			if(!pEntity->IsShortLived())
			{
				CEntityView &View = Radius <= MaxShortRadius ? m_ShortEntities : m_LongEntities;
				View.m_vItems.push_back({Center, (int)View.m_vpEntities.size()});
				View.m_vpEntities.push_back(pEntity);
				View.m_MaxRadius = std::max(View.m_MaxRadius, Radius);
				continue;
			}

			if(!pEntity->GetId())
				continue;
			const int Id = *pEntity->GetId();
			m_vpShortLivedEntities[Id] = pEntity;
			m_ShortLivedGrid.Add(Center, Id, pEntity->SnapLayer());
			m_MaxShortLivedRadius = std::max(m_MaxShortLivedRadius, Radius);
			const int OwnerId = pEntity->GetOwnerId();
			if(OwnerId >= 0)
			{
				m_vNextOwnedEntity[Id] = m_vFirstOwnedEntity[OwnerId];
				m_vFirstOwnedEntity[OwnerId] = Id;
			}
		}
	}
	m_ShortEntities.m_Grid.Build(m_ShortEntities.m_vItems);
	m_LongEntities.m_Grid.Build(m_LongEntities.m_vItems);
	m_ShortLivedGrid.Build();
}

void CGameWorld::SnapEntitiesInView(int SnappingClient)
{
	const CPlayer *pPlayer = GameServer()->m_apPlayers[SnappingClient];
	for(const CEntityView *pView : {&m_ShortEntities, &m_LongEntities})
	{
		const vec2 Radius = pView->Radius(pPlayer->m_NetworkClipRadius);
		pView->m_Grid.ForEach(pPlayer->m_ViewPos - Radius, pPlayer->m_ViewPos + Radius, [&](const CViewGrid::CItem &Item) {
			pView->m_vpEntities[Item.m_Index]->Snap(SnappingClient);
			return true;
		});
	}
	SnapShortLivedEntities(SnappingClient);
}

void CGameWorld::SnapShortLivedEntities(int SnappingClient)
{
	std::bitset<CSnapshot::MAX_ID + 1> OldIds;
	const CSnapshot *pLastSnapshot = Server()->LastSnapshot(SnappingClient);
	for(int i = pLastSnapshot->NumItems() - 1; i >= 0 && pLastSnapshot->GetItem(i)->InternalType() != NETOBJTYPE_CLIENTINFO; i--)
	{
		const int Id = pLastSnapshot->GetItem(i)->Id();
		if(!m_vpShortLivedEntities[Id] || OldIds.test(Id))
			continue;
		OldIds.set(Id);
		m_vpShortLivedEntities[Id]->Snap(SnappingClient);
	}

	const CPlayer *pPlayer = GameServer()->m_apPlayers[SnappingClient];
	const CPlayerSnapCache &SnapCache = GameServer()->m_PlayerSnapCache;
	CClosestItems NewEntities(SnapCache.MaxNewEntities(SnappingClient));
	for(int Id = m_vFirstOwnedEntity[SnappingClient]; Id != -1; Id = m_vNextOwnedEntity[Id])
	{
		if(!OldIds.test(Id))
			NewEntities.Add(0.0f, Id);
		OldIds.set(Id);
	}
	const vec2 DetailRadius = SnapCache.DetailRadius(SnappingClient);
	const vec2 Radius = vec2(1.0f, 1.0f) * (std::max(DetailRadius.x, DetailRadius.y) + m_MaxShortLivedRadius + 1.0f);
	int aLayers[CInteractions::MAX_VISIBLE_LAYERS];
	const size_t NumLayers = CInteractions::VisibleLayers(GameServer(), SnappingClient, aLayers);
	m_ShortLivedGrid.FindClosest(pPlayer->m_ViewPos, Radius, std::span(aLayers, NumLayers), NewEntities, [&](int Id) {
		return !OldIds.test(Id) && m_vpShortLivedEntities[Id]->CanSnap(SnappingClient);
	});
	for(const CClosestItems::CItem &Item : NewEntities.Items())
		m_vpShortLivedEntities[Item.m_Index]->Snap(SnappingClient);
}

void CGameWorld::Snap(int SnappingClient)
{
	if(m_UseGrid && SnappingClient != SERVER_DEMO_CLIENT)
	{
		SnapEntitiesInView(SnappingClient);
		return;
	}

	CEntityIterator CharacterIterator(this, m_apFirstEntityTypes[ENTTYPE_CHARACTER]);
	while(CCharacter *pCharacter = static_cast<CCharacter *>(CharacterIterator.Next()))
	{
		if(pCharacter->GetPlayer()->GetCid() < MAX_CLIENTS)
			pCharacter->Snap(SnappingClient);
	}

	for(int i = 0; i < NUM_ENTTYPES; i++)
	{
		if(i == ENTTYPE_CHARACTER)
			continue;

		CEntityIterator Iterator(this, m_apFirstEntityTypes[i]);
		while(CEntity *pEnt = Iterator.Next())
		{
			pEnt->Snap(SnappingClient);
		}
	}
}

void CGameWorld::Reset()
{
	// reset all entities
	for(CEntity *pFirstEntity : m_apFirstEntityTypes)
	{
		CEntityIterator Iterator(this, pFirstEntity);
		Iterator.AllowEntityRemoval();
		while(CEntity *pEnt = Iterator.Next())
		{
			pEnt->Reset();
		}
	}
	RemoveEntities();

	GameServer()->m_pController->OnReset();
	RemoveEntities();

	m_ResetRequested = false;

	GameServer()->CreateAllEntities(false);
}

void CGameWorld::RemoveEntitiesFromPlayer(int PlayerId)
{
	RemoveEntitiesFromPlayers(&PlayerId, 1);
}

void CGameWorld::RemoveEntitiesFromPlayers(int PlayerIds[], int NumPlayers)
{
	for(const int Type : {ENTTYPE_PROJECTILE, ENTTYPE_LASER})
	{
		CEntityIterator Iterator(this, Type);
		Iterator.AllowEntityRemoval();
		while(CEntity *pEnt = Iterator.Next())
		{
			for(int i = 0; i < NumPlayers; i++)
			{
				if(pEnt->GetOwnerId() == PlayerIds[i])
				{
					RemoveEntity(pEnt);
					pEnt->Destroy();
					break;
				}
			}
		}
	}
}

void CGameWorld::RemoveEntities()
{
	for(int i = 0; i < ENTTYPE_CHARACTER; i++)
	{
		CEntityIterator Iterator(this, i);
		Iterator.AllowEntityRemoval();
		while(CEntity *pEnt = Iterator.Next())
		{
			if(pEnt->m_MarkedForDestroy)
			{
				RemoveEntity(pEnt);
				pEnt->Destroy();
			}
		}
	}
}

void CGameWorld::UpdatePickups()
{
	if(!m_PickupsChanged)
		return;
	m_Pickups.m_vpEntities.clear();
	m_Pickups.m_vItems.clear();
	m_Pickups.m_MaxRadius = 0.0f;
	for(CEntity *pEntity = m_apFirstEntityTypes[ENTTYPE_PICKUP]; pEntity; pEntity = pEntity->m_pNextTypeEntity)
	{
		m_Pickups.m_vItems.push_back({pEntity->m_Pos, (int)m_Pickups.m_vpEntities.size()});
		m_Pickups.m_vpEntities.push_back(pEntity);
		m_Pickups.m_MaxRadius = std::max(m_Pickups.m_MaxRadius, pEntity->m_ProximityRadius);
	}
	m_Pickups.m_Grid.Build(m_Pickups.m_vItems);
	m_PickupsChanged = false;
}

void CGameWorld::TickEntitiesWithoutEffects(int Type)
{
	m_vpTickEntities.clear();
	for(CEntity *pEntity = m_apFirstEntityTypes[Type]; pEntity; pEntity = pEntity->m_pNextTypeEntity)
		m_vpTickEntities.push_back(pEntity);
	Server()->WorkerThreads()->Run(m_vpTickEntities.size(), 32, [&](int First, int Last, int Thread) {
		for(int i = First; i < Last; i++)
			m_vpTickEntities[i]->m_IsTicked = m_vpTickEntities[i]->TickWithoutEffects();
	});
}

void CGameWorld::Tick()
{
	if(m_ResetRequested)
		Reset();

	if(m_UseGrid)
		UpdateCharacters();

	if(!m_Paused)
	{
		// update all objects
		for(int i = 0; i < NUM_ENTTYPES; i++)
		{
			if(m_UseGrid && i == ENTTYPE_CHARACTER)
				UpdatePickups();
			if(m_UseGrid && !g_Config.m_SvNoWeakHook && i == ENTTYPE_CHARACTER)
			{
				TickCharacters();
				continue;
			}
			if(m_UseGrid && (i == ENTTYPE_PROJECTILE || i == ENTTYPE_PICKUP))
				TickEntitiesWithoutEffects(i);

			// It's important to call PreTick() and Tick() after each other.
			// If we call PreTick() before, and Tick() after other entities have been processed, it causes physics changes such as a stronger shotgun or grenade.
			if(g_Config.m_SvNoWeakHook && i == ENTTYPE_CHARACTER)
			{
				CEntityIterator Iterator(this, m_apFirstEntityTypes[ENTTYPE_CHARACTER]);
				Iterator.AllowEntityRemoval();
				while(CCharacter *pCharacter = static_cast<CCharacter *>(Iterator.Next()))
				{
					const int ClientId = pCharacter->GetPlayer()->GetCid();
					pCharacter->PreTick();
					UpdateCharacter(ClientId);
				}
			}

			CEntityIterator Iterator(this, m_apFirstEntityTypes[i]);
			Iterator.AllowEntityRemoval();
			while(CEntity *pEnt = Iterator.Next())
			{
				if(pEnt->m_IsTicked)
				{
					pEnt->m_IsTicked = false;
					continue;
				}
				const int ClientId = i == ENTTYPE_CHARACTER ? static_cast<CCharacter *>(pEnt)->GetPlayer()->GetCid() : -1;
				pEnt->Tick();
				if(ClientId != -1)
					UpdateCharacter(ClientId);
			}
		}

		for(int i = 0; i < NUM_ENTTYPES; i++)
		{
			if(m_UseGrid && i == ENTTYPE_CHARACTER)
			{
				TickDeferredCharacters();
				continue;
			}

			CEntityIterator Iterator(this, i);
			Iterator.AllowEntityRemoval();
			while(CEntity *pEnt = Iterator.Next())
			{
				pEnt->TickDeferred();
			}
		}
	}
	else
	{
		// update all objects
		for(CEntity *pFirstEntity : m_apFirstEntityTypes)
		{
			CEntityIterator Iterator(this, pFirstEntity);
			Iterator.AllowEntityRemoval();
			while(CEntity *pEnt = Iterator.Next())
			{
				pEnt->TickPaused();
			}
		}
	}

	RemoveEntities();

	// find the characters' strong/weak id
	if(m_UseGrid)
	{
		UpdateCharacterView();
		return;
	}

	int StrongWeakId = 0;
	CEntityIterator Iterator(this, m_apFirstEntityTypes[ENTTYPE_CHARACTER]);
	while(CCharacter *pChar = static_cast<CCharacter *>(Iterator.Next()))
	{
		pChar->m_StrongWeakId = StrongWeakId;
		StrongWeakId++;
	}
}

void CGameWorld::UpdateCharacterView()
{
	const int NumCharacters = m_vCharacterOrder.size();
	m_vViewedCharacters.resize(NumCharacters);
	Server()->WorkerThreads()->Run(NumCharacters, CHARACTERS_PER_CHUNK, [&](int First, int Last, int Thread) {
		for(int i = First; i < Last; i++)
		{
			const int ClientId = m_vCharacterOrder[i];
			CCharacter *pCharacter = m_vpCharacters[ClientId];
			pCharacter->m_StrongWeakId = NumCharacters - 1 - i;
			const CTeamsCore &Teams = pCharacter->Teams()->m_Core;
			int View = VIEW_TEAMS;
			if(Teams.Team(ClientId) == Teams.TeamSuper())
				View = VIEW_FLOCK;
			else if(Teams.Team(ClientId) == TEAM_FLOCK)
				View = Teams.GetSolo(ClientId) ? VIEW_FLOCK_SOLO : VIEW_FLOCK;
			m_vViewedCharacters[i] = {View, {pCharacter->m_Pos, ClientId}};
		}
	});
	Server()->WorkerThreads()->Run(NUM_VIEWS, 1, [&](int First, int Last, int Thread) {
		for(int View = First; View < Last; View++)
		{
			std::vector<CViewGrid::CItem> &vItems = m_aCharacterViews[View].m_vItems;
			vItems.clear();
			for(const CViewedCharacter &Character : m_vViewedCharacters)
			{
				if(Character.m_View == View)
					vItems.push_back(Character.m_Item);
			}
			m_aCharacterViews[View].m_Grid.Build(vItems);
		}
	});
	m_NumInsertedInView = m_NumInserted;
}

vec2 CGameWorld::ReduceViewRadius(int View, vec2 Pos, vec2 Radius) const
{
	const CViewGrid &Grid = m_aCharacterViews[View].m_Grid;
	for(vec2 Reduced = Radius / 64.0f; Reduced.x < Radius.x; Reduced *= 2.0f)
	{
		if(Grid.Count(Pos - Reduced, Pos + Reduced) < 2 * MAX_CLIENTS)
			continue;
		int NumCharacters = 0;
		Grid.ForEach(Pos - Reduced, Pos + Reduced, [&](const CViewGrid::CItem &Item) {
			NumCharacters++;
			return NumCharacters <= MAX_CLIENTS;
		});
		if(NumCharacters > MAX_CLIENTS)
			return Reduced;
	}
	return Radius;
}

void CGameWorld::UpdateCrowded(int ClientId)
{
	constexpr int MinCrowd = MAX_CLIENTS;
	constexpr int MaxLeft = MinCrowd / 8;
	constexpr vec2 Radius(CCharacter::CollisionRadius(), CCharacter::CollisionRadius());
	CTeamsCore &Teams = m_vpCharacters[ClientId]->Teams()->m_Core;
	if(!Teams.IsCrowded(ClientId) && Server()->Tick() > m_vpCharacters[ClientId]->m_PlacedTick + Server()->TickSpeed())
		return;
	const vec2 Pos = m_vpCharacters[ClientId]->m_Pos;
	const int MinNeighbors = Teams.IsCrowded(ClientId) ? MaxLeft : MinCrowd;
	int NumNeighbors = 0;
	const CViewGrid &Grid = m_aCharacterViews[VIEW_FLOCK].m_Grid;
	if(Teams.Team(ClientId) == TEAM_FLOCK && !Teams.GetSolo(ClientId) && Grid.Count(Pos - Radius, Pos + Radius) >= (size_t)MinNeighbors)
	{
		Grid.ForEach(Pos - Radius, Pos + Radius, [&](const CViewGrid::CItem &Item) {
			if(Item.m_Index != ClientId && Teams.CanInteract(ClientId, Item.m_Index) && distance(Pos, Item.m_Pos) < CCharacter::CollisionRadius())
				NumNeighbors++;
			return NumNeighbors < MinNeighbors;
		});
	}
	Teams.SetCrowded(ClientId, NumNeighbors >= MinNeighbors);
}

void CGameWorld::UpdateCharacters()
{
	const bool ManyInserted = m_NumInserted - m_NumInsertedInView >= MAX_CLIENTS;
	if(ManyInserted)
		UpdateCharacterView();

	constexpr int CrowdedUpdateTicks = 5;
	m_vNeedsUpdate.resize(m_vCharacterOrder.size());
	Server()->WorkerThreads()->Run(m_vCharacterOrder.size(), CHARACTERS_PER_CHUNK, [&](int First, int Last, int Thread) {
		for(int i = First; i < Last; i++)
		{
			const int ClientId = m_vCharacterOrder[i];
			if(ManyInserted || (Server()->Tick() + ClientId) % CrowdedUpdateTicks == 0)
				UpdateCrowded(ClientId);
			m_vNeedsUpdate[i] = NeedsUpdate(ClientId);
		}
	});
	for(size_t i = 0; i < m_vCharacterOrder.size(); i++)
	{
		if(m_vNeedsUpdate[i])
			UpdateCharacter(m_vCharacterOrder[i]);
	}
}

void CGameWorld::InitLocalAreas()
{
	constexpr int Border = 2;
	const CCollision &Collision = *GameServer()->Collision();
	const int Width = Collision.GetWidth();
	const int Height = Collision.GetHeight();
	m_vIsLocalArea.assign((size_t)Width * Height, true);
	for(int y = 0; y < Height; y++)
	{
		for(int x = 0; x < Width; x++)
		{
			if(CCharacter::IsLocalTile(Collision, y * Width + x, nullptr))
				continue;
			const int MinX = std::max(x - Border, 0);
			const int MaxX = std::min(x + Border, Width - 1);
			for(int AreaY = std::max(y - Border, 0); AreaY <= std::min(y + Border, Height - 1); AreaY++)
				std::fill(&m_vIsLocalArea[(size_t)AreaY * Width + MinX], &m_vIsLocalArea[(size_t)AreaY * Width + MaxX] + 1, false);
		}
	}
}

bool CGameWorld::HasOnlyLocalTiles(vec2 From, vec2 To) const
{
	const int Width = m_pGameServer->Collision()->GetWidth();
	const int Height = m_pGameServer->Collision()->GetHeight();
	const auto &&IsLocal = [&](vec2 Pos) {
		return Pos.x >= 0.0f && Pos.x < Width * 32.0f && Pos.y >= 0.0f && Pos.y < Height * 32.0f &&
		       m_vIsLocalArea[(size_t)((int)Pos.y / 32) * Width + (int)Pos.x / 32];
	};

	constexpr float Step = 48.0f;
	const float Distance = distance(From, To);
	if(!IsLocal(To))
		return false;
	for(int i = 1; i * Step < Distance + Step / 2.0f; i++)
	{
		if(!IsLocal(mix(To, From, std::min(i * Step / Distance, 1.0f))))
			return false;
	}
	return true;
}

void CGameWorld::ConnectNear(int ClientId, vec2 From, vec2 To, float Radius, bool CanChangeLayer, bool IsHook, CTickThread &Thread)
{
	Thread.m_vNearClientIds.clear();
	if(!CanChangeLayer)
		FindColliding(ClientId, From, To, Radius, Thread.m_vNearClientIds);
	else if(m_Core.HasSuper())
		FindCharacters(From, To, Radius, Thread.m_vNearClientIds);
	else
	{
		const int Team = m_pGameServer->m_pController->Teams().m_Core.Team(ClientId);
		m_LayerGrid.Find(From, To, Radius, CWorldCore::LAYER_TEAMS + Team, Thread.m_vNearClientIds);
		if(Team != TEAM_FLOCK)
			m_LayerGrid.Find(From, To, Radius, (int)CWorldCore::LAYER_TEAMS + TEAM_FLOCK, Thread.m_vNearClientIds);
	}
	const float Margin = 2.0f + CPositionGrid::RoundingMargin(From, To);

	float MaxStartDistance = std::numeric_limits<float>::max();
	if(IsHook)
	{
		for(const int NearClientId : Thread.m_vNearClientIds)
		{
			const float StartDistance = distance(From, m_vpCharacters[NearClientId]->m_Pos) + Margin;
			if(StartDistance < std::min(Radius, MaxStartDistance) && NearClientId != ClientId && m_Core.IsSameLayer(ClientId, NearClientId))
				MaxStartDistance = StartDistance;
		}
	}

	for(const int NearClientId : Thread.m_vNearClientIds)
	{
		const vec2 Pos = m_vpCharacters[NearClientId]->m_Pos;
		vec2 ClosestPos = From;
		closest_point_on_line(From, To, Pos, ClosestPos);
		if(!(distance(ClosestPos, Pos) > Radius + Margin) && !(distance(From, Pos) > MaxStartDistance))
			m_TickGroups.Connect(ClientId, NearClientId);
	}
}

void CGameWorld::ConnectTickEffects(int ClientId, CTickThread &Thread)
{
	const CCharacter::CTickEffects Effects = m_vpCharacters[ClientId]->TickEffects();
	if(Effects.m_AffectsWorld)
		m_TickGroups.ConnectWorld(ClientId);
	const int Team = m_vpCharacters[ClientId]->Team();
	for(const CCharacter::CTickEffects::CArea &Area : std::span(Effects.m_aAreas, Effects.m_NumAreas))
	{
		const bool CanChangeLayer = Effects.m_AffectsTeam || Area.m_IsTarget || (!Area.m_IsHook && Team != TEAM_FLOCK);
		ConnectNear(ClientId, Area.m_From, Area.m_To, Area.m_Radius, CanChangeLayer, Area.m_IsHook, Thread);
		if(Area.m_IsTarget)
			Thread.m_vTargets.emplace_back(ClientId, Area);
		if(Area.m_IsHook && !m_Core.IsAlone(ClientId))
			Thread.m_vHooks.emplace_back(ClientId, Area);
	}
	const int HookedPlayer = m_vpCharacters[ClientId]->Core()->HookedPlayer();
	if(HookedPlayer != -1)
		m_TickGroups.Connect(ClientId, HookedPlayer);
	if(Effects.m_CanTeleport)
		Thread.m_vTeleportingClientIds.push_back(ClientId);
	if(Effects.m_AffectsTeam && Team != TEAM_FLOCK && !m_pGameServer->m_pController->Teams().TeamFlock(Team))
		m_vIsTeamAffected[Team].store(true, std::memory_order_relaxed);
}

void CGameWorld::ConnectHooksToTargets()
{
	auto &vTargets = m_vTickThreads[0].m_vTargets;
	for(size_t i = 1; i < m_vTickThreads.size(); i++)
		vTargets.insert(vTargets.end(), m_vTickThreads[i].m_vTargets.begin(), m_vTickThreads[i].m_vTargets.end());
	if(vTargets.empty())
		return;

	float MaxRadius = 0.0f;
	m_vTargetItems.clear();
	for(const auto &[ClientId, Target] : vTargets)
	{
		m_vTargetItems.push_back({(Target.m_From + Target.m_To) / 2.0f, (int)m_vTargetItems.size()});
		MaxRadius = std::max(MaxRadius, Target.m_Radius + distance(Target.m_From, Target.m_To) / 2.0f);
	}
	m_TargetGrid.Build(m_vTargetItems);

	const CTeamsCore &Teams = GameServer()->m_pController->Teams().m_Core;
	for(const CTickThread &Thread : m_vTickThreads)
	{
		for(const auto &[ClientId, Hook] : Thread.m_vHooks)
		{
			const int Team = Teams.Team(ClientId);
			const bool IsTeamAffected = m_vIsTeamAffected[Team].load(std::memory_order_relaxed);
			bool IsUncertain = IsTeamAffected;
			const vec2 Border = vec2(1.0f, 1.0f) * (MaxRadius + Hook.m_Radius + 4.0f + 4.0f * CPositionGrid::RoundingMargin(Hook.m_From, Hook.m_To));
			const vec2 Min = vec2(std::min(Hook.m_From.x, Hook.m_To.x), std::min(Hook.m_From.y, Hook.m_To.y)) - Border;
			const vec2 Max = vec2(std::max(Hook.m_From.x, Hook.m_To.x), std::max(Hook.m_From.y, Hook.m_To.y)) + Border;
			m_TargetGrid.ForEach(Min, Max, [&](const CViewGrid::CItem &Item) {
				const auto &[TargetId, Target] = vTargets[Item.m_Index];
				if(Team == TEAM_FLOCK || Team == Teams.Team(TargetId) || m_Core.HasSuper())
					IsUncertain |= Hook.Overlaps(Target);
				return !IsUncertain;
			});
			if(IsUncertain)
			{
				m_TickGroups.ConnectWorld(ClientId);
				ConnectNear(ClientId, Hook.m_From, Hook.m_To, Hook.m_Radius, IsTeamAffected, false, m_vTickThreads[0]);
			}
		}
	}
}

void CGameWorld::TickCharacters()
{
	if(m_vIsLocalArea.empty())
		InitLocalAreas();

	CWorkerThreads *pWorkerThreads = Server()->WorkerThreads();
	for(CTickThread &Thread : m_vTickThreads)
	{
		Thread.m_vTeleportingClientIds.clear();
		Thread.m_vTargets.clear();
		Thread.m_vHooks.clear();
	}
	for(std::atomic<bool> &IsTeamAffected : m_vIsTeamAffected)
		IsTeamAffected.store(false, std::memory_order_relaxed);
	m_TickGroups.Reset();

	pWorkerThreads->Run(m_vCharacterOrder.size(), CHARACTERS_PER_CHUNK, [&](int First, int Last, int Thread) {
		for(int i = First; i < Last; i++)
			ConnectTickEffects(m_vCharacterOrder[i], m_vTickThreads[Thread]);
	});

	CTickThread &MainThread = m_vTickThreads[0];
	const CGameTeams &Teams = GameServer()->m_pController->Teams();
	for(const int ClientId : m_vCharacterOrder)
	{
		if(!m_vIsTeamAffected[Teams.m_Core.Team(ClientId)].load(std::memory_order_relaxed))
			continue;
		m_TickGroups.ConnectWorld(ClientId);
		const vec2 Pos = m_vpCharacters[ClientId]->m_Pos;
		ConnectNear(ClientId, Pos, Pos, CCharacter::CollisionRadius(), true, false, MainThread);
		MainThread.m_vTargets.push_back({ClientId, {Pos, Pos, CCharacter::CollisionRadius(), false, true}});
	}

	for(const CTickThread &Thread : m_vTickThreads)
	{
		for(const int ClientId : Thread.m_vTeleportingClientIds)
		{
			for(const vec2 Target : m_vpCharacters[ClientId]->TeleportTargets())
			{
				const float Radius = CCharacter::CollisionRadius() + 32.0f;
				ConnectNear(ClientId, Target, Target, Radius, true, false, MainThread);
				MainThread.m_vTargets.push_back({ClientId, {Target, Target, Radius, false, true}});
			}
		}
	}

	ConnectHooksToTargets();

	m_TickGroups.Build(m_vCharacterOrder);
	const std::vector<int> &vGroups = m_TickGroups.Groups();
	pWorkerThreads->Run(vGroups.size(), CHARACTERS_PER_CHUNK, [&](int First, int Last, int Thread) {
		for(int i = First; i < Last; i++)
		{
			for(int ClientId = vGroups[i]; ClientId != -1; ClientId = m_TickGroups.Next(ClientId))
				m_vpCharacters[ClientId]->Tick();
		}
	});

	for(const int ClientId : m_TickGroups.WorldGroup())
	{
		if(!m_vpCharacters[ClientId])
			continue;
		m_vpCharacters[ClientId]->Tick();
		UpdateCharacter(ClientId);
	}
}

void CGameWorld::TickDeferredCharacters()
{
	constexpr float MaxMovement = 64.0f;

	const int NumMoves = m_vCharacterOrder.size();
	const int MaxFar = 64 + NumMoves / 16;
	m_vMoves.resize(NumMoves);
	m_vMoveItems.resize(NumMoves);
	std::atomic<int> NumFar = 0;
	std::atomic<bool> HasCollision = false;
	for(CTickThread &TickThread : m_vTickThreads)
		TickThread.m_MaxMoveSize = vec2(0.0f, 0.0f);
	const auto &&GridOffset = [&](int ClientId) { return m_Core.HasSuper() ? vec2(0.0f, 0.0f) : m_MoveGrid.LayerOffset(m_Core.Layer(ClientId)); };
	Server()->WorkerThreads()->Run(NumMoves, CHARACTERS_PER_CHUNK, [&](int First, int Last, int Thread) {
		vec2 &MaxSize = m_vTickThreads[Thread].m_MaxMoveSize;
		for(int i = First; i < Last; i++)
		{
			CTickMove &Move = m_vMoves[i];
			Move.m_ClientId = m_vCharacterOrder[NumMoves - 1 - i];
			Move.m_pCharacter = m_vpCharacters[Move.m_ClientId];
			Move.m_Move = Move.m_pCharacter->StartMove();
			const vec2 Start = Move.m_Move.m_StartPos;
			const vec2 End = Move.m_Move.m_NewPos;
			const vec2 Border = vec2(1.0f, 1.0f) * (CCharacterCore::PhysicalSize() / 2.0f + 1.0f + CPositionGrid::RoundingMargin(Start, End));
			Move.m_Min = vec2(std::min(Start.x, End.x), std::min(Start.y, End.y)) - Border;
			Move.m_Max = vec2(std::max(Start.x, End.x), std::max(Start.y, End.y)) + Border;
			Move.m_IsAlone = m_Core.IsAlone(Move.m_ClientId);
			Move.m_IsFar = !Move.m_IsAlone && !(absolute(End.x - Start.x) < MaxMovement && absolute(End.y - Start.y) < MaxMovement);
			Move.m_CanCollide = Move.m_IsFar;
			Move.m_NumColliders = 0;
			if(!Move.m_IsAlone && !HasCollision.load(std::memory_order_relaxed) && Move.m_pCharacter->Core()->HasCollision())
				HasCollision = true;
			if(Move.m_IsFar)
				NumFar++;
			else
				MaxSize = vec2(std::max(MaxSize.x, Move.m_Max.x - Move.m_Min.x), std::max(MaxSize.y, Move.m_Max.y - Move.m_Min.y));
			m_vMoveItems[i] = {(Move.m_Min + Move.m_Max) / 2.0f + GridOffset(Move.m_ClientId), i};
		}
	});
	vec2 MaxSize(0.0f, 0.0f);
	for(const CTickThread &TickThread : m_vTickThreads)
		MaxSize = vec2(std::max(MaxSize.x, TickThread.m_MaxMoveSize.x), std::max(MaxSize.y, TickThread.m_MaxMoveSize.y));
	const vec2 MaxDistance = MaxSize / 2.0f;
	if(!HasCollision)
	{
		for(CTickMove &Move : m_vMoves)
		{
			Move.m_IsAlone = true;
			Move.m_IsFar = Move.m_CanCollide = false;
		}
		NumFar = 0;
	}
	std::erase_if(m_vMoveItems, [&](const CViewGrid::CItem &Item) { return m_vMoves[Item.m_Index].m_IsAlone; });
	m_MoveGrid.Build(m_vMoveItems);

	const auto &&ForEachNearMove = [&](const CTickMove &Move, auto &&Function) {
		const vec2 Offset = GridOffset(Move.m_ClientId);
		m_MoveGrid.ForEach(Move.m_Min - MaxDistance + Offset, Move.m_Max + MaxDistance + Offset, [&](const CViewGrid::CItem &Item) {
			CTickMove &Other = m_vMoves[Item.m_Index];
			const bool Near = Other.m_Min.x <= Move.m_Max.x && Other.m_Max.x >= Move.m_Min.x && Other.m_Min.y <= Move.m_Max.y && Other.m_Max.y >= Move.m_Min.y;
			return &Other == &Move || !Near || !m_Core.IsSameLayer(Move.m_ClientId, Other.m_ClientId) || Function(Other);
		});
	};
	if(NumFar > MaxFar)
	{
		for(CTickMove &Move : m_vMoves)
			Move.m_CanCollide = true;
	}
	else if(NumFar > 0)
	{
		for(const CTickMove &Move : m_vMoves)
		{
			if(!Move.m_IsFar)
				continue;
			ForEachNearMove(Move, [](CTickMove &Other) {
				Other.m_CanCollide = true;
				return true;
			});
		}
	}

	const auto &&Finish = [&](CTickMove &Move) {
		Move.m_pCharacter->FinishMove(Move.m_Move);
		Move.m_NeedsUpdate = NeedsUpdate(Move.m_ClientId);
		Move.m_HasSound = Move.m_pCharacter->Core()->m_TriggeredEvents & CCharacter::SOUND_COREEVENTS;
	};
	for(CTickThread &TickThread : m_vTickThreads)
		TickThread.m_vColliders.clear();
	Server()->WorkerThreads()->Run(NumMoves, CHARACTERS_PER_CHUNK, [&](int First, int Last, int Thread) {
		std::vector<int> &vColliders = m_vTickThreads[Thread].m_vColliders;
		for(int i = First; i < Last; i++)
		{
			CTickMove &Move = m_vMoves[i];
			if(!Move.m_CanCollide && !Move.m_IsAlone)
			{
				Move.m_Thread = Thread;
				Move.m_FirstCollider = vColliders.size();
				ForEachNearMove(Move, [&](const CTickMove &Other) {
					vColliders.push_back(Other.m_ClientId);
					return true;
				});
				std::sort(vColliders.begin() + Move.m_FirstCollider, vColliders.end());
				Move.m_NumColliders = vColliders.size() - Move.m_FirstCollider;
				Move.m_CanCollide = Move.m_NumColliders > 0;
			}
			if(Move.m_CanCollide)
				continue;
			Move.m_pCharacter->MoveCore(Move.m_Move, {});
			Finish(Move);
		}
	});

	m_vCollidingMoves.clear();
	for(int i = 0; i < NumMoves; i++)
	{
		CTickMove &Move = m_vMoves[i];
		if(!Move.m_CanCollide)
			continue;
		m_vCollidingMoves.push_back(i);
		std::span<const int> Colliders;
		if(Move.m_NumColliders > 0)
			Colliders = {&m_vTickThreads[Move.m_Thread].m_vColliders[Move.m_FirstCollider], (size_t)Move.m_NumColliders};
		else
			Colliders = Move.m_pCharacter->Core()->FindColliders(Move.m_Move.m_NewPos);
		Move.m_pCharacter->MoveCore(Move.m_Move, Colliders);
		m_Core.UpdateCharacter(Move.m_ClientId);
	}
	Server()->WorkerThreads()->Run(m_vCollidingMoves.size(), CHARACTERS_PER_CHUNK, [&](int First, int Last, int Thread) {
		for(int i = First; i < Last; i++)
			Finish(m_vMoves[m_vCollidingMoves[i]]);
	});

	for(const CTickMove &Move : m_vMoves)
	{
		if(Move.m_NeedsUpdate)
			UpdateCharacter(Move.m_ClientId);
		if(Move.m_HasSound)
			Move.m_pCharacter->CreateCoreEventSounds();
	}
}

ESaveResult CGameWorld::BlocksSave(int ClientId)
{
	// check all objects
	for(CEntity *pFirstEntity : m_apFirstEntityTypes)
	{
		CEntityIterator Iterator(this, pFirstEntity);
		while(CEntity *pEnt = Iterator.Next())
		{
			ESaveResult Result = pEnt->BlocksSave(ClientId);
			if(Result != ESaveResult::SUCCESS)
				return Result;
		}
	}
	return ESaveResult::SUCCESS;
}

void CGameWorld::SwapClients(int Client1, int Client2)
{
	// update all objects
	for(CEntity *pFirstEntity : m_apFirstEntityTypes)
	{
		CEntityIterator Iterator(this, pFirstEntity);
		while(CEntity *pEnt = Iterator.Next())
		{
			pEnt->SwapClients(Client1, Client2);
		}
	}
}

CCharacter *CGameWorld::IntersectCharacter(vec2 Pos0, vec2 Pos1, float Radius, vec2 &NewPos, const CCharacter *pNotThis, int CollideWith, const CCharacter *pThisOnly)
{
	return (CCharacter *)IntersectEntity(Pos0, Pos1, Radius, ENTTYPE_CHARACTER, NewPos, pNotThis, CollideWith, pThisOnly);
}

CEntity *CGameWorld::IntersectEntity(vec2 Pos0, vec2 Pos1, float Radius, int Type, vec2 &NewPos, const CEntity *pNotThis, int CollideWith, const CEntity *pThisOnly)
{
	float ClosestLen = distance(Pos0, Pos1) * 100.0f;
	CEntity *pClosest = nullptr;

	ForEachNear(Type, Pos0, Pos1, Radius, CollideWith, [&](CEntity *pEntity) {
		if(pEntity == pNotThis)
			return true;

		if(pThisOnly && pEntity != pThisOnly)
			return true;

		if(CollideWith != -1 && !pEntity->CanCollide(CollideWith))
			return true;

		vec2 IntersectPos;
		if(closest_point_on_line(Pos0, Pos1, pEntity->m_Pos, IntersectPos))
		{
			float Len = distance(pEntity->m_Pos, IntersectPos);
			if(Len < pEntity->m_ProximityRadius + Radius)
			{
				Len = distance(Pos0, IntersectPos);
				if(Len < ClosestLen)
				{
					NewPos = IntersectPos;
					ClosestLen = Len;
					pClosest = pEntity;
				}
			}
		}
		return true;
	});

	return pClosest;
}

CCharacter *CGameWorld::ClosestCharacter(vec2 Pos, float Radius, const CEntity *pNotThis)
{
	// Find other players
	float ClosestRange = Radius * 2;
	CCharacter *pClosest = nullptr;

	ForEachNear(ENTTYPE_CHARACTER, Pos, Pos, Radius, -1, [&](CEntity *p) {
		if(p == pNotThis)
			return true;

		float Len = distance(Pos, p->m_Pos);
		if(Len < p->m_ProximityRadius + Radius)
		{
			if(Len < ClosestRange)
			{
				ClosestRange = Len;
				pClosest = static_cast<CCharacter *>(p);
			}
		}
		return true;
	});

	return pClosest;
}

std::vector<CCharacter *> CGameWorld::IntersectedCharacters(vec2 Pos0, vec2 Pos1, float Radius, const CEntity *pNotThis)
{
	std::vector<CCharacter *> vpCharacters;
	ForEachNear(ENTTYPE_CHARACTER, Pos0, Pos1, Radius, -1, [&](CEntity *pEntity) {
		CCharacter *pChr = static_cast<CCharacter *>(pEntity);
		if(pChr == pNotThis)
			return true;

		vec2 IntersectPos;
		if(closest_point_on_line(Pos0, Pos1, pChr->m_Pos, IntersectPos))
		{
			float Len = distance(pChr->m_Pos, IntersectPos);
			if(Len < pChr->m_ProximityRadius + Radius)
			{
				vpCharacters.push_back(pChr);
			}
		}
		return true;
	});
	return vpCharacters;
}

void CGameWorld::ReleaseHooked(int ClientId)
{
	if(m_UseGrid)
	{
		CCharacter *pCharacter = GameServer()->GetPlayerChar(ClientId);
		if(!pCharacter)
			return;
		const std::set<int> AttachedPlayers = pCharacter->Core()->m_AttachedPlayers;
		for(const int AttachedId : AttachedPlayers)
		{
			CCharacter *pChr = GameServer()->GetPlayerChar(AttachedId);
			if(pChr && pChr->Core()->HookedPlayer() == ClientId && !pChr->IsSuper())
				pChr->ReleaseHook();
		}
		return;
	}

	CEntityIterator Iterator(this, m_apFirstEntityTypes[ENTTYPE_CHARACTER]);
	while(CCharacter *pChr = static_cast<CCharacter *>(Iterator.Next()))
	{
		if(pChr->Core()->HookedPlayer() == ClientId && !pChr->IsSuper())
		{
			pChr->ReleaseHook();
		}
	}
}
