/* (c) Magnus Auvinen. See licence.txt in the root of the distribution for more information. */
/* If you are missing that file, acquire a complete release at teeworlds.com.                */
#ifndef GAME_SERVER_GAMEWORLD_H
#define GAME_SERVER_GAMEWORLD_H

#include "save.h"
#include "tick_groups.h"

#include <game/gamecore.h>
#include <game/position_grid.h>

#include <atomic>
#include <vector>

class CCollision;
class CEntity;
class CCharacter;
class CTickMove;

/*
	Class: Game World
		Tracks all entities in the game. Propagates tick and
		snap calls to all entities.
*/
class CGameWorld
{
public:
	enum
	{
		ENTTYPE_PROJECTILE = 0,
		ENTTYPE_LASER,
		ENTTYPE_PICKUP,
		ENTTYPE_FLAG,
		ENTTYPE_CHARACTER,
		NUM_ENTTYPES
	};

	enum
	{
		VIEW_FLOCK = 0,
		VIEW_FLOCK_SOLO,
		VIEW_TEAMS,
		NUM_VIEWS
	};

	class CEntityIterator
	{
		friend CGameWorld;

		CGameWorld *m_pWorld;
		CEntity *m_pNext = nullptr;
		bool m_AllowEntityRemoval = false;

	public:
		CEntityIterator(CGameWorld *pWorld, CEntity *pFirstEntity);
		CEntityIterator(CGameWorld *pWorld, int EntityType);
		~CEntityIterator();
		void AllowEntityRemoval();
		CEntity *Next();
	};

private:
	void Reset();
	void RemoveEntities();

	std::vector<CEntityIterator *> m_vpEntityIterators;
	CEntity *m_apFirstEntityTypes[NUM_ENTTYPES];

	bool m_UseGrid = false;
	std::vector<CCharacter *> m_vpCharacters;
	CPositionGrid m_CharacterGrid;
	CPositionGrid m_LayerGrid;
	void FindCharacters(vec2 Pos0, vec2 Pos1, float Radius, std::vector<int> &vClientIds) const;
	void FindColliding(int ClientId, vec2 Pos0, vec2 Pos1, float Radius, std::vector<int> &vClientIds) const;
	bool NeedsUpdate(int ClientId) const;
	std::vector<uint64_t> m_vInsertOrder;
	uint64_t m_NumInserted = 0;
	std::vector<int> m_vCharacterOrder;
	std::vector<uint8_t> m_vNeedsUpdate;
	void UpdateCrowded(int ClientId);
	void UpdateCharacters();

	class CTickThread;
	std::vector<CTickThread> m_vTickThreads;
	CTickGroups m_TickGroups;
	std::vector<std::atomic<bool>> m_vIsTeamAffected;
	std::vector<uint8_t> m_vIsLocalArea;
	void InitLocalAreas();
	void ConnectNear(int ClientId, vec2 From, vec2 To, float Radius, bool CanChangeLayer, bool IsHook, CTickThread &Thread);
	void ConnectTickEffects(int ClientId, CTickThread &Thread);
	CViewGrid m_TargetGrid{128.0f};
	std::vector<CViewGrid::CItem> m_vTargetItems;
	void ConnectHooksToTargets();
	void TickCharacters();

	std::vector<CTickMove> m_vMoves;
	std::vector<int> m_vCollidingMoves;
	CViewGrid m_MoveGrid{64.0f};
	std::vector<CViewGrid::CItem> m_vMoveItems;
	void TickDeferredCharacters();

	class CEntityView
	{
	public:
		std::vector<CEntity *> m_vpEntities;
		std::vector<CViewGrid::CItem> m_vItems;
		CViewGrid m_Grid{128.0f};
		float m_MaxRadius;

		vec2 Radius(vec2 ClipRadius) const { return vec2(1.0f, 1.0f) * (std::max(ClipRadius.x, ClipRadius.y) + m_MaxRadius + 1.0f); }
	};
	CEntityView m_ShortEntities;
	CEntityView m_LongEntities;
	std::vector<CEntity *> m_vpShortLivedEntities;
	CLayeredViewGrid m_ShortLivedGrid{128.0f};
	float m_MaxShortLivedRadius = 0.0f;
	std::vector<int> m_vFirstOwnedEntity;
	std::vector<int> m_vNextOwnedEntity;
	void SnapEntitiesInView(int SnappingClient);
	void SnapShortLivedEntities(int SnappingClient);

	CEntityView m_Pickups;
	std::atomic<bool> m_PickupsChanged = true;
	void UpdatePickups();

	std::vector<CEntity *> m_vpTickEntities;
	void TickEntitiesWithoutEffects(int Type);

	class CCharacterView
	{
	public:
		CViewGrid m_Grid{64.0f};
		std::vector<CViewGrid::CItem> m_vItems;
	};
	CCharacterView m_aCharacterViews[NUM_VIEWS];
	class CViewedCharacter
	{
	public:
		int m_View;
		CViewGrid::CItem m_Item;
	};
	std::vector<CViewedCharacter> m_vViewedCharacters;
	vec2 ReduceViewRadius(int View, vec2 Pos, vec2 Radius) const;
	uint64_t m_NumInsertedInView = 0;
	void UpdateCharacterView();

	template<typename F>
	void ForEachNear(int Type, vec2 Pos0, vec2 Pos1, float Radius, int CollideWith, F &&Function);

	class CGameContext *m_pGameServer;
	class CConfig *m_pConfig;
	class IServer *m_pServer;
	CTuningParams *m_pTuningList;

public:
	class CGameContext *GameServer() { return m_pGameServer; }
	class CConfig *Config() { return m_pConfig; }
	class IServer *Server() { return m_pServer; }

	bool m_ResetRequested;
	bool m_Paused;
	CWorldCore m_Core;

	CGameWorld();
	~CGameWorld();

	void SetGameServer(CGameContext *pGameServer);
	void Init(CCollision *pCollision, CTuningParams *pTuningList);

	/*
		Function: FindEntities
			Finds entities close to a position and returns them in a list.

		Arguments:
			Pos - Position.
			Radius - How close the entities have to be.
			ppEnts - Pointer to a list that should be filled with the pointers
				to the entities.
			Max - Number of entities that fits into the ents array.
			Type - Type of the entities to find.

		Returns:
			Number of entities found and added to the ents array.
	*/
	int FindEntities(vec2 Pos, float Radius, CEntity **ppEnts, int Max, int Type);

	std::vector<CCharacter *> CharactersInRange(vec2 Pos, float Radius, int CollideWith);

	/**
	 * Finds the CCharacter that intersects the line.
	 *
	 * @see IntersectEntity
	 *
	 * @param Pos0 Start position
	 * @param Pos1 End position
	 * @param Radius How far from the line the @link CCharacter @endlink is allowed to be
	 * @param NewPos Intersection position
	 * @param pNotThis Character to ignore intersecting with
	 * @param CollideWith Only find entities that can collide with that Client Id (pass -1 to ignore this check)
	 * @param pThisOnly Only search this specific character and ignore all others
	 *
	 * @return Pointer to the closest hit or `nullptr` if there is no intersection.
	 */
	CCharacter *IntersectCharacter(vec2 Pos0, vec2 Pos1, float Radius, vec2 &NewPos, const CCharacter *pNotThis = nullptr, int CollideWith = -1, const CCharacter *pThisOnly = nullptr);

	/**
	 * Finds the CEntity that intersects the line.
	 *
	 * @see IntersectCharacter
	 *
	 * @param Pos0 Start position
	 * @param Pos1 End position
	 * @param Radius How far from the line the @link CEntity @endlink is allowed to be
	 * @param Type Type of the entity to intersect
	 * @param NewPos Intersection position
	 * @param pNotThis Entity to ignore intersecting with
	 * @param CollideWith Only find entities that can collide with that Client Id (pass -1 to ignore this check)
	 * @param pThisOnly Only search this specific entity and ignore all others
	 *
	 * @return Pointer to the closest hit or `nullptr` if there is no intersection.
	 */
	CEntity *IntersectEntity(vec2 Pos0, vec2 Pos1, float Radius, int Type, vec2 &NewPos, const CEntity *pNotThis = nullptr, int CollideWith = -1, const CEntity *pThisOnly = nullptr);

	/*
		Function: ClosestCharacter
			Finds the closest CCharacter to a specific point.

		Arguments:
			Pos - The center position.
			Radius - How far off the CCharacter is allowed to be
			pNotThis - Entity to ignore

		Returns:
			Returns a pointer to the closest CCharacter or nullptr if no CCharacter is close enough.
	*/
	CCharacter *ClosestCharacter(vec2 Pos, float Radius, const CEntity *pNotThis);

	/*
		Function: InsertEntity
			Adds an entity to the world.

		Arguments:
			pEntity - Entity to add
	*/
	void InsertEntity(CEntity *pEntity);

	/*
		Function: RemoveEntity
			Removes an entity from the world.

		Arguments:
			pEntity - Entity to remove
	*/
	void RemoveEntity(CEntity *pEntity);

	void RemoveEntitiesFromPlayer(int PlayerId);
	void RemoveEntitiesFromPlayers(int PlayerIds[], int NumPlayers);

	/*
		Function: Snap
			Calls Snap on all the entities in the world to create
			the snapshot.

		Arguments:
			SnappingClient - ID of the client which snapshot
			is being created.
	*/
	void Snap(int SnappingClient);

	void PreSnap();

	/*
		Function: Tick
			Calls Tick on all the entities in the world to progress
			the world to the next tick.
	*/
	void Tick();

	/*
		Function: SwapClients
			Calls SwapClients on all the entities in the world to ensure that /swap
			command is handled safely.
	*/
	void SwapClients(int Client1, int Client2);

	/*
		Function: BlocksSave
			Checks if any entity would block /save
	*/
	ESaveResult BlocksSave(int ClientId);

	// DDRace
	void ReleaseHooked(int ClientId);

	void UpdateCharacter(int ClientId);
	void OnPickupsChanged() { m_PickupsChanged.store(true, std::memory_order_relaxed); }

	bool HasOnlyLocalTiles(vec2 From, vec2 To) const;

	CCharacter *Character(int ClientId) const { return m_vpCharacters[ClientId]; }

	uint64_t InsertOrder(int ClientId) const { return m_vInsertOrder[ClientId]; }

	template<typename F>
	void ForEachCharacterInView(int View, vec2 Pos, vec2 Radius, F &&Function) const
	{
		const vec2 Reduced = ReduceViewRadius(View, Pos, Radius);
		m_aCharacterViews[View].m_Grid.ForEach(Pos - Reduced, Pos + Reduced, [&](const CViewGrid::CItem &Item) {
			Function(Item.m_Pos, Item.m_Index);
			return true;
		});
	}

	bool HasManyCharacters() const { return m_vCharacterOrder.size() > MAX_CLIENTS; }

	size_t NumCharactersNear(vec2 Pos) const { return m_CharacterGrid.Count(Pos, 64.0f, 0); }

	/*
		Function: IntersectedCharacters
			Finds all CCharacters that intersect the line.

		Arguments:
			Pos0 - Start position
			Pos1 - End position
			Radius - How for from the line the CCharacter is allowed to be.
			pNotThis - Entity to ignore intersecting with

		Returns:
			Returns list with all Characters on line.
	*/
	std::vector<CCharacter *> IntersectedCharacters(vec2 Pos0, vec2 Pos1, float Radius, const CEntity *pNotThis = nullptr);

	const CTuningParams *TuningList() const { return m_pTuningList; }
	CTuningParams *TuningList() { return m_pTuningList; }
	const CTuningParams *GetTuning(int i) const { return &TuningList()[i]; }
	CTuningParams *GetTuning(int i) { return &TuningList()[i]; }
};

#endif
