#include "player_snap_cache.h"

#include "entities/character.h"
#include "gamecontext.h"
#include "gamecontroller.h"
#include "player.h"

#include <base/mem.h>

#include <engine/server.h>
#include <engine/shared/config.h>
#include <engine/shared/snapshot.h>
#include <engine/shared/worker_threads.h>

#include <algorithm>
#include <cmath>
#include <limits>

IServer *CPlayerSnapCache::Server() const
{
	return GameServer()->Server();
}

void CPlayerSnapCache::Init(CGameContext *pGameServer)
{
	m_pGameServer = pGameServer;
	if(!Server()->HasManyClients())
		return;
	m_vPlayers.assign(Server()->MaxClients(), CCachedPlayer());
	m_pCharacterItems = std::make_unique_for_overwrite<CCharacterItems[]>((size_t)NUM_CHARACTER_TICKS * Server()->MaxClients());
	m_LastTick = -1;
	m_vCurrentItems.assign(Server()->MaxClients(), CCurrentItems());
	m_vHasChangedItems.assign(Server()->MaxClients(), false);
	m_vSpectatorCounts = std::vector<std::atomic<int>>(Server()->MaxClients());
	m_vViewers.assign(Server()->MaxClients(), CViewer());
	m_vItems.assign(1, CPlayerItems());
	m_vFreeItems.clear();
	m_ReplacedItems.clear();
}

void CPlayerSnapCache::PreSnap()
{
	Server()->WorkerThreads()->Run(m_vPlayers.size(), 64, [&](int First, int Last, int Thread) {
		for(int ClientId = First; ClientId < Last; ClientId++)
			Update(ClientId);
	});
	m_LastTick = Server()->Tick();
	UpdateItems();
	Server()->WorkerThreads()->Run(m_vPlayers.size(), 64, [&](int First, int Last, int Thread) {
		for(int ClientId = First; ClientId < Last; ClientId++)
		{
			if(m_vPlayers[ClientId].m_Ingame && GameServer()->m_apPlayers[ClientId]->IsCountedAsSpectator())
				CountSpectated(GameServer()->m_apPlayers[ClientId]);
		}
	});
}

void CPlayerSnapCache::CountSpectated(const CPlayer *pSpectator)
{
	const int SpectatorId = pSpectator->SpectatorId();
	if(SpectatorId >= 0 && SpectatorId != pSpectator->GetCid())
		m_vSpectatorCounts[SpectatorId].fetch_add(1, std::memory_order_relaxed);
	const vec2 Radius = vec2(
		std::clamp(pSpectator->m_ShowDistance.x / 2.5f, 0.0f, CPlayer::MAX_CLIP_RADIUS.x),
		std::clamp(pSpectator->m_ShowDistance.y / 2.3f, 0.0f, CPlayer::MAX_CLIP_RADIUS.y));
	for(int View = 0; View < CGameWorld::NUM_VIEWS; View++)
	{
		GameServer()->m_World.ForEachCharacterInView(View, pSpectator->m_ViewPos, Radius, [&](vec2 Pos, int ClientId) {
			if(ClientId != SpectatorId && ClientId != pSpectator->GetCid())
				m_vSpectatorCounts[ClientId].fetch_add(1, std::memory_order_relaxed);
		});
	}
}

void CPlayerSnapCache::Update(int ClientId)
{
	CCachedPlayer &Cached = m_vPlayers[ClientId];
	const CCachedPlayer Last = Cached;
	Cached = CCachedPlayer();
	m_vSpectatorCounts[ClientId].store(0, std::memory_order_relaxed);
	const CPlayer *pPlayer = GameServer()->m_apPlayers[ClientId];
	if(pPlayer && Server()->ClientIngame(ClientId))
	{
		Cached.m_Ingame = true;
		Cached.m_IsPaused = pPlayer->IsPaused();
		Cached.m_pCharacter = GameServer()->m_World.Character(ClientId);
	}
	if(Cached.m_pCharacter)
	{
		Cached.m_Pos = Cached.m_pCharacter->m_Pos;
		Cached.m_HookPos = Cached.m_pCharacter->Core()->m_HookPos;
		Cached.m_IsHooked = !Cached.m_pCharacter->Core()->m_AttachedPlayers.empty();

		const int Tick = Server()->Tick();
		CCharacterItems &Items = CharacterItems(Tick, ClientId);
		Cached.m_pCharacter->WriteForOthers(&Items.m_Character, &Items.m_DDNetCharacter);
		Cached.m_HookedPlayer = Items.m_Character.m_HookedPlayer;
		Cached.m_CharacterTick = Cached.m_DDNetCharacterTick = Cached.m_TargetTick = Tick;
		if(Last.m_pCharacter)
		{
			const CCharacterItems &LastItems = CharacterItems(m_LastTick, ClientId);
			if(mem_comp(&LastItems.m_Character, &Items.m_Character, sizeof(Items.m_Character)) == 0)
				Cached.m_CharacterTick = Last.m_CharacterTick;
			if(LastItems.m_DDNetCharacter.m_TargetX == Items.m_DDNetCharacter.m_TargetX && LastItems.m_DDNetCharacter.m_TargetY == Items.m_DDNetCharacter.m_TargetY)
				Cached.m_TargetTick = Last.m_TargetTick;
			CNetObj_DDNetCharacter SameTarget = Items.m_DDNetCharacter;
			SameTarget.m_TargetX = LastItems.m_DDNetCharacter.m_TargetX;
			SameTarget.m_TargetY = LastItems.m_DDNetCharacter.m_TargetY;
			if(mem_comp(&LastItems.m_DDNetCharacter, &SameTarget, sizeof(SameTarget)) == 0)
				Cached.m_DDNetCharacterTick = Last.m_DDNetCharacterTick;
		}
	}
	m_vHasChangedItems[ClientId] = HasChangedItems(ClientId);
}

CPlayerSnapCache::CPlayerItems CPlayerSnapCache::PlayerItems(int ClientId, int Receiver) const
{
	CPlayer *pPlayer = GameServer()->m_apPlayers[ClientId];
	const int SnappingClient = Receiver == RECEIVER_SELF ? ClientId : (int)SERVER_DEMO_CLIENT;
	CPlayerItems Items;
	Items.m_ClientInfo = pPlayer->ClientInfo();
	Items.m_PlayerInfo = pPlayer->PlayerInfo(SnappingClient);
	Items.m_DDNetPlayer = pPlayer->DDNetPlayer(SnappingClient);
	if(Receiver == RECEIVER_AUTHED)
		Items.m_DDNetPlayer.m_AuthLevel = Server()->GetAuthedState(ClientId);
	return Items;
}

template<typename T>
static unsigned ItemCrc(const T &Item)
{
	const int *pData = (const int *)&Item;
	unsigned Crc = 0;
	for(size_t i = 0; i < sizeof(Item) / sizeof(int); i++)
		Crc += pData[i];
	return Crc;
}

unsigned CPlayerSnapCache::CPlayerItems::Crc() const
{
	return ItemCrc(m_ClientInfo) + ItemCrc(m_PlayerInfo) + ItemCrc(m_DDNetPlayer);
}

bool CPlayerSnapCache::HasChangedItems(int ClientId) const
{
	const CCurrentItems &Current = m_vCurrentItems[ClientId];
	if(!m_vPlayers[ClientId].m_Ingame)
		return Current.m_aIndices[RECEIVER_OTHER] != 0;
	for(int Receiver = 0; Receiver < NUM_RECEIVERS; Receiver++)
	{
		const CPlayerItems Items = PlayerItems(ClientId, Receiver);
		if(Current.m_aIndices[Receiver] == 0 || mem_comp(&m_vItems[Current.m_aIndices[Receiver]], &Items, sizeof(Items)) != 0)
			return true;
	}
	return false;
}

void CPlayerSnapCache::UpdateItems()
{
	const int MaxTicks = 3 * Server()->TickSpeed();
	while(!m_ReplacedItems.empty() && m_ReplacedItems.front().m_Tick + MaxTicks < Server()->Tick())
	{
		m_vFreeItems.push_back(m_ReplacedItems.front().m_Index);
		m_ReplacedItems.pop_front();
	}

	for(int ClientId = 0; ClientId < Server()->MaxClients(); ClientId++)
	{
		if(!m_vHasChangedItems[ClientId])
			continue;
		CCurrentItems &Current = m_vCurrentItems[ClientId];
		for(const int Index : Current.m_aIndices)
		{
			if(Index != 0)
				m_ReplacedItems.push_back({Server()->Tick(), Index});
		}
		Current = CCurrentItems();
		if(!m_vPlayers[ClientId].m_Ingame)
			continue;
		for(int Receiver = 0; Receiver < NUM_RECEIVERS; Receiver++)
		{
			if(m_vFreeItems.empty())
			{
				m_vFreeItems.push_back(m_vItems.size());
				m_vItems.emplace_back();
			}
			Current.m_aIndices[Receiver] = m_vFreeItems.back();
			m_vFreeItems.pop_back();
			const CPlayerItems Items = PlayerItems(ClientId, Receiver);
			m_vItems[Current.m_aIndices[Receiver]] = Items;
			Current.m_aCrcs[Receiver] = Items.Crc();
		}
	}
}

bool CPlayerSnapCache::SnapPlayers(int SnappingClient, bool RecordingDemo, CSnapPlayers *pPlayers)
{
	CViewer &Viewer = m_vViewers[SnappingClient];
	Viewer.m_HasSnapPlayers = !Server()->IsSixup(SnappingClient) && GameServer()->GetClientVersion(SnappingClient) >= VERSION_DDNET_NEW_HUD && !RecordingDemo;
	if(!Viewer.m_HasSnapPlayers)
		return false;

	CPlayer *pSnappingPlayer = GameServer()->m_apPlayers[SnappingClient];
	Viewer.m_OtherReceiver = Server()->IsRconAuthed(SnappingClient) ? RECEIVER_AUTHED : RECEIVER_OTHER;
	Viewer.m_SpectatorId = pSnappingPlayer->SpectatorId();
	Viewer.m_ViewPos = pSnappingPlayer->m_ViewPos;

	const int *pIdMap = Server()->GetIdMap(SnappingClient);
	pPlayers->m_Tick = Server()->Tick();
	mem_copy(pPlayers->m_aItems, pIdMap, sizeof(pPlayers->m_aItems));
	std::copy(std::begin(pSnappingPlayer->m_aCurLatency), std::end(pSnappingPlayer->m_aCurLatency), std::begin(pPlayers->m_aLatencies));

	const CTeamsCore &Teams = GameServer()->m_pController->Teams().m_Core;
	const bool Spectating = pSnappingPlayer->GetTeam() == TEAM_SPECTATORS || pSnappingPlayer->IsPaused();
	const int SpectatedId = Spectating && Viewer.m_SpectatorId >= 0 ? Viewer.m_SpectatorId : SnappingClient;
	pPlayers->m_NumCharacters = 0;
	for(int MapId = 0; MapId < MAX_CLIENTS; MapId++)
	{
		const int ClientId = pIdMap[MapId];
		if(ClientId == -1 || ClientId == SnappingClient)
			continue;
		const CCachedPlayer &Player = m_vPlayers[ClientId];
		if(!Player.m_pCharacter || !IsInView(pSnappingPlayer, Player))
			continue;
		if(!Teams.CanInteract(ClientId, SpectatedId) && !Player.m_pCharacter->CanSnapCharacter(SnappingClient))
			continue;

		CSnapPlayers::CCharacter &Character = pPlayers->m_aCharacters[pPlayers->m_NumCharacters];
		pPlayers->m_NumCharacters++;
		Character = {};
		Character.m_ClientId = ClientId;
		Character.m_MapId = MapId;
		Character.m_StrongWeakId = pSnappingPlayer->m_aStrongWeakId[MapId];
		int HookedPlayer = Player.m_HookedPlayer;
		Character.m_HookedPlayer = Server()->Translate(HookedPlayer, SnappingClient) ? HookedPlayer : -1;
		if(ClientId == Viewer.m_SpectatorId && !g_Config.m_SvStrictSpectateMode)
		{
			Character.m_Health = Player.m_pCharacter->GetHealth();
			Character.m_Armor = Player.m_pCharacter->GetArmor();
			Character.m_AmmoCount = Player.m_pCharacter->ActiveWeaponAmmo();
		}
		else
		{
			Character.m_AmmoCount = CharacterItems(pPlayers->m_Tick, ClientId).m_Character.m_AmmoCount;
		}
	}
	return true;
}

void CPlayerSnapCache::FinishSnapPlayers(int SnappingClient, const CSnapPlayers *pLast, CSnapPlayers *pPlayers) const
{
	unsigned Crc = 0;
	for(int MapId = 0; MapId < MAX_CLIENTS; MapId++)
	{
		const int ClientId = pPlayers->m_aItems[MapId];
		pPlayers->m_aItems[MapId] = 0;
		if(ClientId != -1)
		{
			const CCurrentItems &Current = m_vCurrentItems[ClientId];
			const int Receiver = ClientId == SnappingClient ? (int)RECEIVER_SELF : m_vViewers[SnappingClient].m_OtherReceiver;
			pPlayers->m_aItems[MapId] = Current.m_aIndices[Receiver];
			Crc += Current.m_aCrcs[Receiver];
		}
		if(pPlayers->m_aItems[MapId] == 0)
			pPlayers->m_aLatencies[MapId] = 0;
		else
			Crc += pPlayers->m_aLatencies[MapId] + MapId;
	}

	FinishCharacters(SnappingClient, pLast, pPlayers);
	for(int i = 0; i < pPlayers->m_NumCharacters; i++)
		Crc += pPlayers->m_aCharacters[i].m_CharacterCrc + pPlayers->m_aCharacters[i].m_DDNetCharacterCrc;
	pPlayers->m_Crc = Crc;
}

CNetObj_Character CPlayerSnapCache::CharacterItem(const CSnapPlayers::CCharacter &Character) const
{
	CNetObj_Character Item = CharacterItems(Character.m_CharacterTick, Character.m_ClientId).m_Character;
	Item.m_HookedPlayer = Character.m_HookedPlayer;
	Item.m_Health = Character.m_Health;
	Item.m_Armor = Character.m_Armor;
	Item.m_AmmoCount = Character.m_AmmoCount;
	return Item;
}

CNetObj_DDNetCharacter CPlayerSnapCache::DDNetCharacterItem(const CSnapPlayers::CCharacter &Character) const
{
	CNetObj_DDNetCharacter Item = CharacterItems(Character.m_DDNetCharacterTick, Character.m_ClientId).m_DDNetCharacter;
	Item.m_StrongWeakId = Character.m_StrongWeakId;
	return Item;
}

bool CPlayerSnapCache::IsSameCharacter(const CSnapPlayers::CCharacter &Left, const CSnapPlayers::CCharacter &Right) const
{
	return Left.m_ClientId == Right.m_ClientId && Left.m_HookedPlayer == Right.m_HookedPlayer &&
	       Left.m_Health == Right.m_Health && Left.m_Armor == Right.m_Armor && Left.m_AmmoCount == Right.m_AmmoCount &&
	       (Left.m_CharacterTick == Right.m_CharacterTick || std::min(Left.m_CharacterTick, Right.m_CharacterTick) >= m_vPlayers[Left.m_ClientId].m_CharacterTick);
}

bool CPlayerSnapCache::IsSameDDNetCharacter(const CSnapPlayers::CCharacter &Left, const CSnapPlayers::CCharacter &Right) const
{
	const CCachedPlayer &Player = m_vPlayers[Left.m_ClientId];
	return Left.m_ClientId == Right.m_ClientId && Left.m_StrongWeakId == Right.m_StrongWeakId &&
	       (Left.m_DDNetCharacterTick == Right.m_DDNetCharacterTick || std::min(Left.m_DDNetCharacterTick, Right.m_DDNetCharacterTick) >= std::max(Player.m_DDNetCharacterTick, Player.m_TargetTick));
}

template<typename F>
static void ForEachCharacterPair(const CSnapPlayers *pFrom, const CSnapPlayers *pTo, F &&Function)
{
	const int NumFrom = pFrom ? pFrom->m_NumCharacters : 0;
	int From = 0;
	int To = 0;
	while(From < NumFrom || To < pTo->m_NumCharacters)
	{
		const int FromId = From < NumFrom ? pFrom->m_aCharacters[From].m_MapId : (int)MAX_CLIENTS;
		const int ToId = To < pTo->m_NumCharacters ? pTo->m_aCharacters[To].m_MapId : (int)MAX_CLIENTS;
		Function(FromId <= ToId ? &pFrom->m_aCharacters[From++] : nullptr, ToId <= FromId ? &pTo->m_aCharacters[To++] : nullptr);
	}
}

void CPlayerSnapCache::SnapPlayersDelta(const CSnapPlayers *pFrom, const CSnapPlayers *pTo, bool Deleted, CSnapshotDeltaWriter *pWriter) const
{
	const int DDNetCharacterType = Server()->SnapItemType(NETOBJTYPE_DDNETCHARACTER);
	ForEachCharacterPair(pFrom, pTo, [&](const CSnapPlayers::CCharacter *pFromCharacter, const CSnapPlayers::CCharacter *pToCharacter) {
		if(Deleted)
		{
			if(pFromCharacter && !pToCharacter)
			{
				pWriter->DeleteItem(NETOBJTYPE_CHARACTER, pFromCharacter->m_MapId);
				pWriter->DeleteItem(DDNetCharacterType, pFromCharacter->m_MapId);
			}
			return;
		}
		if(!pToCharacter)
			return;
		const auto &&UpdateItem = [&](int Type, const auto &ToItem, const auto *pFromItem) {
			pWriter->UpdateItem(Type, pToCharacter->m_MapId, (const int *)pFromItem, (const int *)&ToItem, sizeof(ToItem));
		};
		if(!pFromCharacter)
		{
			UpdateItem(NETOBJTYPE_CHARACTER, CharacterItem(*pToCharacter), (const CNetObj_Character *)nullptr);
			UpdateItem(DDNetCharacterType, DDNetCharacterItem(*pToCharacter), (const CNetObj_DDNetCharacter *)nullptr);
			return;
		}
		if(!IsSameCharacter(*pFromCharacter, *pToCharacter))
		{
			const CNetObj_Character FromItem = CharacterItem(*pFromCharacter);
			UpdateItem(NETOBJTYPE_CHARACTER, CharacterItem(*pToCharacter), &FromItem);
		}
		if(!IsSameDDNetCharacter(*pFromCharacter, *pToCharacter))
		{
			const CNetObj_DDNetCharacter FromItem = DDNetCharacterItem(*pFromCharacter);
			UpdateItem(DDNetCharacterType, DDNetCharacterItem(*pToCharacter), &FromItem);
		}
	});

	const int DDNetPlayerType = Server()->SnapItemType(NETOBJTYPE_DDNETPLAYER);
	for(int MapId = 0; MapId < MAX_CLIENTS; MapId++)
	{
		const int From = pFrom ? pFrom->m_aItems[MapId] : 0;
		const int To = pTo->m_aItems[MapId];
		if(Deleted)
		{
			if(From != 0 && To == 0)
			{
				pWriter->DeleteItem(NETOBJTYPE_CLIENTINFO, MapId);
				pWriter->DeleteItem(NETOBJTYPE_PLAYERINFO, MapId);
				pWriter->DeleteItem(DDNetPlayerType, MapId);
			}
			continue;
		}
		if(To == 0 || (From == To && pFrom->m_aLatencies[MapId] == pTo->m_aLatencies[MapId]))
			continue;

		CPlayerItems FromItems;
		if(From != 0)
		{
			FromItems = m_vItems[From];
			FromItems.m_PlayerInfo.m_ClientId = MapId;
			FromItems.m_PlayerInfo.m_Latency = pFrom->m_aLatencies[MapId];
		}
		CPlayerItems ToItems = m_vItems[To];
		ToItems.m_PlayerInfo.m_ClientId = MapId;
		ToItems.m_PlayerInfo.m_Latency = pTo->m_aLatencies[MapId];
		const auto &&UpdateItem = [&](int Type, const auto &FromItem, const auto &ToItem) {
			pWriter->UpdateItem(Type, MapId, From != 0 ? (const int *)&FromItem : nullptr, (const int *)&ToItem, sizeof(ToItem));
		};
		UpdateItem(NETOBJTYPE_CLIENTINFO, FromItems.m_ClientInfo, ToItems.m_ClientInfo);
		UpdateItem(NETOBJTYPE_PLAYERINFO, FromItems.m_PlayerInfo, ToItems.m_PlayerInfo);
		UpdateItem(DDNetPlayerType, FromItems.m_DDNetPlayer, ToItems.m_DDNetPlayer);
	}
}

void CPlayerSnapCache::Snap(int SnappingClient)
{
	CViewer &Viewer = m_vViewers[SnappingClient];
	const float Load = Server()->SnapshotLoad(SnappingClient);
	Viewer.m_Detail = std::clamp(Viewer.m_Detail * std::clamp(1.0f + 0.3f * (1.0f / std::max(Load, 0.1f) - 1.0f), 0.8f, 1.05f), MIN_DETAIL, 1.0f);

	const int *pIdMap = Server()->GetIdMap(SnappingClient);
	for(int MapId = 0; MapId < MAX_CLIENTS; MapId++)
	{
		const int ClientId = pIdMap[MapId];
		if(ClientId == -1 || !m_vPlayers[ClientId].m_Ingame)
			continue;
		CPlayer *pPlayer = GameServer()->m_apPlayers[ClientId];
		if((!Viewer.m_HasSnapPlayers || ClientId == SnappingClient) && m_vPlayers[ClientId].m_pCharacter)
			m_vPlayers[ClientId].m_pCharacter->Snap(SnappingClient);
		if(!Viewer.m_HasSnapPlayers)
		{
			pPlayer->Snap(SnappingClient);
			continue;
		}
		if(ClientId == SnappingClient)
			pPlayer->SnapSpectatorInfo(MapId);
		if(m_vPlayers[ClientId].m_IsPaused)
			pPlayer->SnapSpecChar(SnappingClient, MapId);
	}
}

int CPlayerSnapCache::MaxNewEntities(int SnappingClient) const
{
	return std::ceil(m_vViewers[SnappingClient].m_Detail * 64.0f);
}

vec2 CPlayerSnapCache::DetailRadius(int SnappingClient) const
{
	return GameServer()->m_apPlayers[SnappingClient]->m_NetworkClipRadius * std::sqrt(m_vViewers[SnappingClient].m_Detail);
}

bool CPlayerSnapCache::IsInView(const CPlayer *pSnappingPlayer, const CCachedPlayer &Player) const
{
	const float Radius = std::max(pSnappingPlayer->m_NetworkClipRadius.x, pSnappingPlayer->m_NetworkClipRadius.y);
	const vec2 Pos = Player.m_Pos - pSnappingPlayer->m_ViewPos;
	const vec2 HookPos = Player.m_HookPos - pSnappingPlayer->m_ViewPos;
	const bool FarAway = (Pos.x > Radius && HookPos.x > Radius) || (Pos.x < -Radius && HookPos.x < -Radius) ||
			     (Pos.y > Radius && HookPos.y > Radius) || (Pos.y < -Radius && HookPos.y < -Radius);
	if((!FarAway && Player.m_Pos == Player.m_HookPos) || pSnappingPlayer->m_ShowAll)
		return true;
	if(!FarAway && !NetworkClippedLine(GameServer(), pSnappingPlayer->GetCid(), Player.m_Pos, Player.m_HookPos))
		return true;
	return Player.m_IsHooked && Player.m_pCharacter->IsSnappingCharacterInView(pSnappingPlayer->GetCid());
}

void CPlayerSnapCache::FinishCharacters(int SnappingClient, const CSnapPlayers *pLast, CSnapPlayers *pPlayers) const
{
	const CViewer &Viewer = m_vViewers[SnappingClient];
	const int Tick = pPlayers->m_Tick;

	int MaxChanges = std::ceil(Viewer.m_Detail * (2.0f * (int)MAX_CLIENTS));

	class CChange
	{
	public:
		float m_Priority;
		CSnapPlayers::CCharacter *m_pCharacter;
		const CSnapPlayers::CCharacter *m_pLastCharacter;
		bool m_IsDDNetCharacter;
	};
	CChange aChanges[2 * MAX_CLIENTS];
	int NumChanges = 0;
	int NumRequired = 0;
	const auto &&KeepCharacter = [](CSnapPlayers::CCharacter *pCharacter, const CSnapPlayers::CCharacter *pLastCharacter) {
		pCharacter->m_HookedPlayer = pLastCharacter->m_HookedPlayer;
		pCharacter->m_Health = pLastCharacter->m_Health;
		pCharacter->m_Armor = pLastCharacter->m_Armor;
		pCharacter->m_AmmoCount = pLastCharacter->m_AmmoCount;
		pCharacter->m_CharacterTick = pLastCharacter->m_CharacterTick;
		pCharacter->m_CharacterCrc = pLastCharacter->m_CharacterCrc;
	};
	const auto &&KeepDDNetCharacter = [](CSnapPlayers::CCharacter *pCharacter, const CSnapPlayers::CCharacter *pLastCharacter) {
		pCharacter->m_StrongWeakId = pLastCharacter->m_StrongWeakId;
		pCharacter->m_DDNetCharacterTick = pLastCharacter->m_DDNetCharacterTick;
		pCharacter->m_DDNetCharacterCrc = pLastCharacter->m_DDNetCharacterCrc;
	};

	ForEachCharacterPair(pLast, pPlayers, [&](const CSnapPlayers::CCharacter *pLastCharacter, const CSnapPlayers::CCharacter *pConstCharacter) {
		if(!pConstCharacter)
			return;
		CSnapPlayers::CCharacter *pCharacter = &pPlayers->m_aCharacters[pConstCharacter - pPlayers->m_aCharacters];
		pCharacter->m_CharacterTick = pCharacter->m_DDNetCharacterTick = Tick;
		if(!pLastCharacter || pLastCharacter->m_ClientId != pCharacter->m_ClientId)
		{
			pCharacter->m_CharacterCrc = ItemCrc(CharacterItem(*pCharacter));
			pCharacter->m_DDNetCharacterCrc = ItemCrc(DDNetCharacterItem(*pCharacter));
			return;
		}

		const CCachedPlayer &Player = m_vPlayers[pCharacter->m_ClientId];
		const bool IsSpectated = pCharacter->m_ClientId == Viewer.m_SpectatorId;
		const float Importance = 1.0f / (1.0f + distance_squared(Viewer.m_ViewPos, Player.m_Pos) / (400.0f * 400.0f));
		const auto &&AddChange = [&](bool IsDDNetCharacter, int LastTick, float Factor) {
			CChange &Change = aChanges[NumChanges];
			const int Age = Tick - LastTick;
			const bool IsRequired = IsSpectated || Age > MAX_CHARACTER_TICKS;
			Change.m_Priority = IsRequired ? std::numeric_limits<float>::max() : Age * Factor;
			Change.m_pCharacter = pCharacter;
			Change.m_pLastCharacter = pLastCharacter;
			Change.m_IsDDNetCharacter = IsDDNetCharacter;
			NumChanges++;
			NumRequired += IsRequired;
		};

		if(IsSameCharacter(*pLastCharacter, *pCharacter))
			pCharacter->m_CharacterCrc = pLastCharacter->m_CharacterCrc;
		else
			AddChange(false, pLastCharacter->m_CharacterTick, pLastCharacter->m_HookedPlayer != pCharacter->m_HookedPlayer ? 100.0f : Importance);

		if(IsSameDDNetCharacter(*pLastCharacter, *pCharacter))
			pCharacter->m_DDNetCharacterCrc = pLastCharacter->m_DDNetCharacterCrc;
		else
			AddChange(true, pLastCharacter->m_DDNetCharacterTick, pLastCharacter->m_DDNetCharacterTick >= Player.m_DDNetCharacterTick ? 0.25f * Importance : Importance);
	});

	MaxChanges = std::max(MaxChanges, NumRequired);
	if(NumChanges > MaxChanges)
		std::nth_element(aChanges, aChanges + MaxChanges, aChanges + NumChanges, [](const CChange &Left, const CChange &Right) { return Left.m_Priority > Right.m_Priority; });
	for(int i = 0; i < NumChanges; i++)
	{
		const CChange &Change = aChanges[i];
		if(i >= MaxChanges)
		{
			if(Change.m_IsDDNetCharacter)
				KeepDDNetCharacter(Change.m_pCharacter, Change.m_pLastCharacter);
			else
				KeepCharacter(Change.m_pCharacter, Change.m_pLastCharacter);
		}
		else if(Change.m_IsDDNetCharacter)
			Change.m_pCharacter->m_DDNetCharacterCrc = ItemCrc(DDNetCharacterItem(*Change.m_pCharacter));
		else
			Change.m_pCharacter->m_CharacterCrc = ItemCrc(CharacterItem(*Change.m_pCharacter));
	}
}
