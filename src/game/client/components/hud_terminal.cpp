#include "hud.h"

#include <base/str.h>
#include <base/time.h>

#include <engine/font_icons.h>
#include <engine/shared/config.h>
#include <engine/textrender.h>

#include <generated/client_data.h>
#include <generated/protocol.h>

#include <game/client/components/camera.h>
#include <game/client/components/multiview.h>
#include <game/client/components/scoreboard.h>
#include <game/client/components/voting.h>
#include <game/client/gameclient.h>
#include <game/client/ui.h>
#include <game/localization.h>

#include <algorithm>
#include <string>
#include <vector>

static constexpr float COLUMN_WIDTH = 10.0f;
static constexpr float ROW_HEIGHT = 20.0f;
static constexpr float FONT_SIZE = 16.0f;
static constexpr float BOLD_FONT_SIZE = 20.0f;

static constexpr ColorRGBA DIM_COLOR = ColorRGBA(0.75f, 0.78f, 0.85f);
static constexpr ColorRGBA GOOD_COLOR = ColorRGBA(0.6f, 0.95f, 0.6f);
static constexpr ColorRGBA BAD_COLOR = ColorRGBA(1.0f, 0.65f, 0.45f);
static constexpr ColorRGBA FROZEN_COLOR = ColorRGBA(0.55f, 0.85f, 1.0f);
static constexpr ColorRGBA MODE_COLOR = ColorRGBA(1.0f, 0.9f, 0.45f);

// The label is moved to the left if the alignment is right, x is moved to the end of the label
void CHud::RenderTerminalLabel(float &x, float y, const char *pText, ColorRGBA TextColor, ColorRGBA BackgroundColor, int Align)
{
	const float Width = TextRender()->TextWidth(FONT_SIZE, pText) + 2.0f * COLUMN_WIDTH;
	const CUIRect Rect = {Align == TEXTALIGN_MR ? x - Width : x, y, Width, ROW_HEIGHT};
	Rect.Draw(BackgroundColor, IGraphics::CORNER_NONE, 0.0f);
	SLabelProperties Props;
	Props.SetColor(TextColor);
	Ui()->DoLabel(&Rect, pText, TextColor == TextRender()->DefaultTextColor() ? BOLD_FONT_SIZE : FONT_SIZE, TEXTALIGN_MC, Props);
	x = Align == TEXTALIGN_MR ? Rect.x : Rect.x + Rect.w;
}

// Row with the full and the empty parts of a value
void CHud::RenderTerminalMeter(float &y, const char *pSymbol, int Value, int Max, ColorRGBA Color)
{
	std::string Text;
	for(int i = 0; i < Max; i++)
		Text += pSymbol;
	const CUIRect Rect = {COLUMN_WIDTH, y, TextRender()->TextWidth(FONT_SIZE, Text.c_str()) + 2.0f * COLUMN_WIDTH, ROW_HEIGHT};
	Rect.Draw(CUi::TERMINAL_HUD_COLOR, IGraphics::CORNER_NONE, 0.0f);
	SLabelProperties Props;
	Props.m_vColorSplits.emplace_back(0, Value * str_length(pSymbol), Color);
	Props.m_vColorSplits.emplace_back(Value * str_length(pSymbol), -1, ColorRGBA(1.0f, 1.0f, 1.0f, 0.2f));
	Ui()->DoLabel(&Rect, Text.c_str(), FONT_SIZE, TEXTALIGN_MC, Props);
	y += ROW_HEIGHT;
}

void CHud::RenderTerminalHealthAndAmmo(const CNetObj_Character *pCharacter, float &y)
{
	if(GameClient()->m_GameInfo.m_HudHealthArmor)
	{
		RenderTerminalMeter(y, "♥", std::clamp(pCharacter->m_Health, 0, 10), 10, ColorRGBA(1.0f, 0.35f, 0.35f));
		RenderTerminalMeter(y, "◆", std::clamp(pCharacter->m_Armor, 0, 10), 10, ColorRGBA(1.0f, 0.8f, 0.3f));
	}
	const int Weapon = pCharacter->m_Weapon % NUM_WEAPONS;
	if(GameClient()->m_GameInfo.m_HudAmmo && Weapon >= 0 && Weapon != WEAPON_NINJA && GameClient()->m_GameSkin.m_aSpriteWeaponProjectiles[Weapon].IsValid())
	{
		RenderTerminalMeter(y, "•", std::clamp(pCharacter->m_AmmoCount, 0, 10), 10, TextRender()->DefaultTextColor());
	}
}

void CHud::RenderTerminalPlayerState(int ClientId, float &y)
{
	const CCharacterCore &Core = GameClient()->m_aClients[ClientId].m_Predicted;
	const CNetObj_Character &Character = GameClient()->m_aClients[ClientId].m_RenderCur;
	const CGameClient::CSnapState::CCharacterInfo &CharacterInfo = GameClient()->m_Snap.m_aCharacters[ClientId];

	const bool ShowNames = Ui()->Screen()->w >= 1200.0f;
	float x = COLUMN_WIDTH;
	for(int Weapon = 0; Weapon < NUM_WEAPONS; ++Weapon)
	{
		if(!Core.m_aWeapons[Weapon].m_Got)
			continue;
		const bool Active = Character.m_Weapon == Weapon;
		char aText[64];
		if(ShowNames || Active)
			str_copy(aText, CGameClient::WeaponName(Weapon));
		else
			str_format(aText, sizeof(aText), "%d", Weapon + 1);
		if(Weapon == WEAPON_NINJA)
		{
			const int EndTick = Core.m_Ninja.m_ActivationTick + g_pData->m_Weapons.m_Ninja.m_Duration * Client()->GameTickSpeed() / 1000;
			const int Seconds = (EndTick - Client()->GameTick(g_Config.m_ClDummy) + Client()->GameTickSpeed() - 1) / Client()->GameTickSpeed();
			if(Seconds > 0)
				str_format(aText, sizeof(aText), "%s %ds", CGameClient::WeaponName(Weapon), Seconds);
		}
		RenderTerminalLabel(x, y, aText, Active ? TextRender()->DefaultTextColor() : DIM_COLOR, Active ? Ui()->AccentColor().WithAlpha(0.85f) : CUi::TERMINAL_HUD_COLOR, TEXTALIGN_ML);
	}
	if(x > COLUMN_WIDTH)
		y += ROW_HEIGHT;

	if(g_Config.m_ClShowhudJumpsIndicator)
	{
		const auto [TotalJumps, AvailableJumps] = JumpsToDisplay(ClientId);
		if(TotalJumps > 0)
			RenderTerminalMeter(y, "▲", AvailableJumps, TotalJumps, FROZEN_COLOR);
	}

	const int Flags = CharacterInfo.m_HasExtendedDisplayInfo ? CharacterInfo.m_ExtendedData.m_Flags : 0;
	class CState
	{
	public:
		bool m_Active;
		const char *m_pText;
		ColorRGBA m_Color;
	};
	const CState aStates[] = {
		{Core.m_EndlessJump, Localize("Endless jump"), GOOD_COLOR},
		{Core.m_EndlessHook, Localize("Endless hook"), GOOD_COLOR},
		{Core.m_Jetpack, Localize("Jetpack"), GOOD_COLOR},
		{Core.m_HasTelegunGun && Core.m_aWeapons[WEAPON_GUN].m_Got, Localize("Teleport gun"), GOOD_COLOR},
		{Core.m_HasTelegunGrenade && Core.m_aWeapons[WEAPON_GRENADE].m_Got, Localize("Teleport grenade"), GOOD_COLOR},
		{Core.m_HasTelegunLaser && Core.m_aWeapons[WEAPON_LASER].m_Got, Localize("Teleport laser"), GOOD_COLOR},
		{Core.m_Solo, Localize("Solo"), BAD_COLOR},
		{Core.m_CollisionDisabled, Localize("No collision"), BAD_COLOR},
		{Core.m_HookHitDisabled, Localize("No hook"), BAD_COLOR},
		{Core.m_HammerHitDisabled, Localize("No hammer"), BAD_COLOR},
		{Core.m_GrenadeHitDisabled && Core.m_HasTelegunGun && Core.m_aWeapons[WEAPON_GUN].m_Got, Localize("No gun"), BAD_COLOR},
		{Core.m_ShotgunHitDisabled && Core.m_aWeapons[WEAPON_SHOTGUN].m_Got, Localize("No shotgun"), BAD_COLOR},
		{Core.m_GrenadeHitDisabled && Core.m_aWeapons[WEAPON_GRENADE].m_Got, Localize("No grenade"), BAD_COLOR},
		{Core.m_LaserHitDisabled && Core.m_aWeapons[WEAPON_LASER].m_Got, Localize("No laser"), BAD_COLOR},
		{(Flags & CHARACTERFLAG_LOCK_MODE) != 0, Localize("Locked team"), MODE_COLOR},
		{(Flags & CHARACTERFLAG_PRACTICE_MODE) != 0, Localize("Practice"), MODE_COLOR},
		{(Flags & CHARACTERFLAG_TEAM0_MODE) != 0, Localize("Team 0 mode"), MODE_COLOR},
		{Core.m_DeepFrozen, Localize("Deep frozen"), FROZEN_COLOR},
		{Core.m_LiveFrozen, Localize("Live frozen"), FROZEN_COLOR},
	};
	x = COLUMN_WIDTH;
	const ColorRGBA *pPreviousColor = nullptr;
	for(const CState &State : aStates)
	{
		if(!State.m_Active)
			continue;
		if(pPreviousColor != nullptr && (*pPreviousColor != State.m_Color || x > Ui()->Screen()->w / 4.0f))
		{
			x = COLUMN_WIDTH;
			y += ROW_HEIGHT;
		}
		pPreviousColor = &State.m_Color;
		RenderTerminalLabel(x, y, State.m_pText, State.m_Color, CUi::TERMINAL_HUD_COLOR, TEXTALIGN_ML);
	}
	if(pPreviousColor != nullptr)
		y += ROW_HEIGHT;
}

void CHud::RenderTerminalRecord(float y)
{
	const auto &&RenderTime = [&](const char *pLabel, int64_t Centiseconds) {
		char aTime[32];
		str_time(Centiseconds, ETimeFormat::HOURS_CENTISECS, aTime, sizeof(aTime));
		char aText[128];
		str_format(aText, sizeof(aText), "%s %s", pLabel, aTime);
		float x = COLUMN_WIDTH;
		RenderTerminalLabel(x, y, aText, DIM_COLOR, CUi::TERMINAL_HUD_COLOR, TEXTALIGN_ML);
		y += ROW_HEIGHT;
	};

	if(GameClient()->m_MapBestTimeSeconds != FinishTime::UNSET && GameClient()->m_MapBestTimeSeconds != FinishTime::NOT_FINISHED_MILLIS)
		RenderTime(Localize("Server best:"), static_cast<int64_t>(GameClient()->m_MapBestTimeSeconds) * 100 + GameClient()->m_MapBestTimeMillis / 10);
	if(GameClient()->m_ReceivedDDNetPlayerFinishTimes)
	{
		// There is no local player in demos of servers
		const int LocalId = GameClient()->m_aLocalIds[g_Config.m_ClDummy];
		if(LocalId >= 0 && GameClient()->m_aClients[LocalId].m_FinishTimeSeconds != FinishTime::NOT_FINISHED_MILLIS)
			RenderTime(Localize("Personal best:"), static_cast<int64_t>(GameClient()->m_aClients[LocalId].m_FinishTimeSeconds) * 100 + GameClient()->m_aClients[LocalId].m_FinishTimeMillis / 10);
	}
	else if(m_aPlayerRecord[g_Config.m_ClDummy] > 0.0f)
	{
		RenderTime(Localize("Personal best:"), static_cast<int64_t>(m_aPlayerRecord[g_Config.m_ClDummy] * 100.0f));
	}
}

// The boxes are above each other in the lower right corner, y is moved to the top of them
void CHud::RenderTerminalTeamScore(float &y)
{
	const CNetObj_GameData &GameData = *GameClient()->m_Snap.m_pGameDataObj;
	const int aScores[] = {GameData.m_TeamscoreRed, GameData.m_TeamscoreBlue};
	const int aFlagCarriers[] = {GameData.m_FlagCarrierRed, GameData.m_FlagCarrierBlue};
	const char *const apNames[] = {Localize("Red"), Localize("Blue")};
	const ColorRGBA aColors[] = {ColorRGBA(0.65f, 0.12f, 0.12f, 0.8f), ColorRGBA(0.12f, 0.3f, 0.7f, 0.8f)};
	for(int Team : {TEAM_BLUE, TEAM_RED})
	{
		char aText[128];
		str_format(aText, sizeof(aText), "%s %4d", apNames[Team], aScores[Team]);
		if((GameClient()->m_Snap.m_pGameInfoObj->m_GameFlags & GAMEFLAG_FLAGS) != 0)
		{
			char aFlag[64] = "";
			if(aFlagCarriers[Team] >= 0)
				str_format(aFlag, sizeof(aFlag), "⚑ %s  ", GameClient()->m_aClients[aFlagCarriers[Team] % MAX_CLIENTS].m_aName);
			else if(aFlagCarriers[Team] == FLAG_ATSTAND || (Client()->GameTick(g_Config.m_ClDummy) / 20) % 2 != 0)
				str_copy(aFlag, "⚑  ");
			str_format(aText, sizeof(aText), "%s%s %4d", aFlag, apNames[Team], aScores[Team]);
		}
		y -= ROW_HEIGHT;
		float x = Ui()->Screen()->w;
		RenderTerminalLabel(x, y, aText, TextRender()->DefaultTextColor(), aColors[Team], TEXTALIGN_MR);
	}
}

void CHud::RenderTerminalScore(float &y)
{
	int aPos[2];
	const CNetObj_PlayerInfo *apPlayerInfo[2];
	const int Local = FindScoreHudPlayers(apPlayerInfo, aPos);

	char aaScores[2][16];
	float NameWidth = 0.0f;
	float ScoreWidth = 0.0f;
	for(int i = 0; i < 2; i++)
	{
		if(apPlayerInfo[i] == nullptr)
			continue;
		FormatScore(apPlayerInfo[i], aaScores[i], sizeof(aaScores[i]));
		NameWidth = std::max(NameWidth, TextRender()->TextWidth(FONT_SIZE, GameClient()->m_aClients[apPlayerInfo[i]->m_ClientId].m_aName));
		ScoreWidth = std::max(ScoreWidth, TextRender()->TextWidth(FONT_SIZE, aaScores[i]));
	}
	for(int i = 1; i >= 0; i--)
	{
		if(apPlayerInfo[i] == nullptr)
			continue;
		y -= ROW_HEIGHT;
		const float Width = 7.0f * COLUMN_WIDTH + NameWidth + (ScoreWidth > 0.0f ? ScoreWidth + 2.0f * COLUMN_WIDTH : COLUMN_WIDTH);
		CUIRect Row = {Ui()->Screen()->w - Width, y, Width, ROW_HEIGHT};
		Row.Draw(CUi::TERMINAL_HUD_COLOR, IGraphics::CORNER_NONE, 0.0f);
		Row.VSplitRight(COLUMN_WIDTH, &Row, nullptr);

		CUIRect Rank, Tee;
		char aRank[16];
		str_format(aRank, sizeof(aRank), "%d.", aPos[i]);
		Row.VSplitLeft(4.0f * COLUMN_WIDTH, &Rank, &Row);
		Row.VSplitLeft(3.0f * COLUMN_WIDTH, &Tee, &Row);
		Ui()->DoLabel(&Rank, aRank, FONT_SIZE, TEXTALIGN_MR);
		CTeeRenderInfo TeeInfo = GameClient()->m_aClients[apPlayerInfo[i]->m_ClientId].m_RenderInfo;
		TeeInfo.m_Size = ROW_HEIGHT;
		RenderTools()->RenderIdleTeeAtCenter(&TeeInfo, Tee.Center());
		Ui()->DoLabel(&Row, GameClient()->m_aClients[apPlayerInfo[i]->m_ClientId].m_aName, i == Local ? BOLD_FONT_SIZE : FONT_SIZE, TEXTALIGN_ML);
		Ui()->DoLabel(&Row, aaScores[i], FONT_SIZE, TEXTALIGN_MR);
	}
}

void CHud::RenderTerminalMovementInformation(int ClientId, float &y)
{
	const bool PosOnly = ClientId == SPEC_FREEVIEW || GameClient()->m_aClients[ClientId].m_SpecCharPresent;
	const CMovementInformation Info = GetMovementInformation(ClientId, g_Config.m_ClDummy);
	const auto &&RenderRow = [&](const char *pText) {
		y -= ROW_HEIGHT;
		float x = Ui()->Screen()->w;
		RenderTerminalLabel(x, y, pText, DIM_COLOR, CUi::TERMINAL_HUD_COLOR, TEXTALIGN_MR);
	};
	char aText[128];
	if(g_Config.m_ClShowhudPlayerAngle && !PosOnly)
	{
		str_format(aText, sizeof(aText), "%s %17.2f", Localize("Angle:"), Info.m_Angle);
		RenderRow(aText);
	}
	if(g_Config.m_ClShowhudPlayerSpeed && !PosOnly)
	{
		str_format(aText, sizeof(aText), "%s %8.2f %8.2f", Localize("Speed:"), Info.m_Speed.x, Info.m_Speed.y);
		RenderRow(aText);
	}
	if(g_Config.m_ClShowhudPlayerPosition)
	{
		str_format(aText, sizeof(aText), "%s %8.2f %8.2f", Localize("Position:"), Info.m_Pos.x, Info.m_Pos.y);
		RenderRow(aText);
	}
}

void CHud::RenderTerminalSpectatorHud(float &x, float y)
{
	char aText[128];
	SpectatorHudText(aText, sizeof(aText));
	if(Client()->State() != IClient::STATE_DEMOPLAYBACK && GameClient()->m_Camera.SpectatingPlayer() && GameClient()->m_Camera.CanUseAutoSpecCamera() && g_Config.m_ClSpecAutoSync)
	{
		const bool AutoCamera = GameClient()->m_Camera.m_AutoSpecCamera;
		RenderTerminalLabel(x, y, Localize("AUTO", "Spectating Camera Mode Icon"), AutoCamera ? TextRender()->DefaultTextColor() : DIM_COLOR, AutoCamera ? Ui()->AccentColor().WithAlpha(0.85f) : CUi::TERMINAL_HUD_COLOR, TEXTALIGN_MR);
	}
	RenderTerminalLabel(x, y, aText, TextRender()->DefaultTextColor(), CUi::TERMINAL_HUD_COLOR, TEXTALIGN_MR);
}

void CHud::RenderTerminalNotices()
{
	const CNetObj_GameInfo &GameInfo = *GameClient()->m_Snap.m_pGameInfoObj;
	float y = 2.0f * ROW_HEIGHT;
	const auto &&RenderNotice = [&](const char *pText, ColorRGBA Color) {
		float x = CUIRect::SnapWidth((Ui()->Screen()->w - TextRender()->TextWidth(FONT_SIZE, pText)) / 2.0f) - COLUMN_WIDTH;
		RenderTerminalLabel(x, y, pText, Color, CUi::TERMINAL_HUD_COLOR.WithMultipliedAlpha(Color.a), TEXTALIGN_ML);
		y += ROW_HEIGHT;
	};

	char aText[64];
	const bool Playing = GameClient()->m_Snap.m_pLocalCharacter && !GameClient()->m_Snap.m_SpecInfo.m_Active && (GameInfo.m_GameStateFlags & GAMESTATEFLAG_GAMEOVER) == 0;
	if(Playing && m_DDRaceTime != 0)
	{
		const float FinishTimeAlpha = RaceEffectAlpha(m_FinishTimeLastReceivedTick);
		const float TimeCpAlpha = RaceEffectAlpha(m_TimeCpLastReceivedTick);
		if(m_ShowFinishTime && FinishTimeAlpha > 0.0f)
		{
			char aTime[32];
			str_time(m_DDRaceTime, ETimeFormat::HOURS_CENTISECS, aTime, sizeof(aTime));
			str_format(aText, sizeof(aText), "Finish time: %s", aTime);
			RenderNotice(aText, TextRender()->DefaultTextColor().WithMultipliedAlpha(FinishTimeAlpha));
			if(m_FinishTimeDiff != 0.0f)
			{
				FormatTimeDiff(m_FinishTimeDiff, aText, sizeof(aText));
				RenderNotice(aText, TimeDiffColor(m_FinishTimeDiff).WithAlpha(FinishTimeAlpha));
			}
		}
		else if(g_Config.m_ClShowhudTimeCpDiff && !m_ShowFinishTime && TimeCpAlpha > 0.0f)
		{
			FormatTimeDiff(m_TimeCpDiff, aText, sizeof(aText));
			RenderNotice(aText, TimeDiffColor(m_TimeCpDiff).WithAlpha(TimeCpAlpha));
		}
	}
	if((GameInfo.m_GameStateFlags & GAMESTATEFLAG_PAUSED) != 0 && (GameInfo.m_GameStateFlags & GAMESTATEFLAG_GAMEOVER) == 0)
		RenderNotice(Localize("Game paused"), MODE_COLOR);
	if(GameInfo.m_WarmupTimer > 0 && (GameInfo.m_GameStateFlags & GAMESTATEFLAG_RACETIME) == 0)
	{
		str_format(aText, sizeof(aText), "%s %d", Localize("Warmup"), (GameInfo.m_WarmupTimer + Client()->GameTickSpeed() - 1) / Client()->GameTickSpeed());
		RenderNotice(aText, MODE_COLOR);
	}
	if(Client()->State() != IClient::STATE_DEMOPLAYBACK && Client()->ConnectionProblems())
		RenderNotice(Localize("Connection Problems…"), BAD_COLOR);
	if(ShowTeambalanceWarning())
		RenderNotice(Localize("Please balance teams!"), MODE_COLOR);
}

// Shows which keys are held and the ones that replace the usual keys if key releases are not reported
void CHud::RenderTerminalKeys(float Width, bool Playing)
{
	if(Playing && !m_TerminalKeysExplained)
	{
		m_TerminalKeysExplained = true;
		GameClient()->m_Chat.Echo(Localize("This terminal does not report when keys are released. Press a key once to hold it and again to release it."));
	}
	if(GameClient()->m_Chat.IsActive())
		return;

	std::vector<CUi::CTerminalHint> vHints;
	const auto &&AddBind = [&](const char *pCommand, const char *pText) {
		char aKey[64];
		GameClient()->m_Binds.GetKey(pCommand, aKey, sizeof(aKey));
		if(aKey[0] == '\0')
			return;
		const bool Held = GameClient()->m_Binds.IsHeld(pCommand);
		vHints.push_back({Ui()->TerminalKeyName(aKey), pText, Held ? TextRender()->DefaultTextColor() : DIM_COLOR, Held});
	};
	if(GameClient()->m_Emoticon.IsActive() || GameClient()->m_Spectator.IsActive())
	{
		vHints = {{"↑↓←→", Localize("Select"), DIM_COLOR}, {"Enter", Localize("Ok"), DIM_COLOR}, {"Esc", Localize("Close"), DIM_COLOR}};
		if(GameClient()->m_Spectator.IsActive() && GameClient()->m_MultiView.IsActivated())
			vHints.push_back({"Space", Localize("Show/hide player"), DIM_COLOR});
	}
	else
	{
		if(Playing)
		{
			AddBind("+left", Localize("Left"));
			AddBind("+right", Localize("Right"));
			AddBind("+jump", Localize("Jump"));
			AddBind("+hook", Localize("Hook"));
			AddBind("+fire", Localize("Fire"));
			if(GameClient()->m_Controls.AimsWithArrowKeys())
				vHints.push_back({"↑↓←→ , .", Localize("Aim"), DIM_COLOR});
		}
		else
		{
			if(GameClient()->m_Snap.m_SpecInfo.m_SpectatorId == SPEC_FREEVIEW && GameClient()->m_Controls.AimsWithArrowKeys())
				vHints.push_back({"↑↓←→", Localize("Move"), DIM_COLOR});
			AddBind("spectate_previous", Localize("Previous"));
			AddBind("spectate_next", Localize("Next"));
			AddBind("+spectate", Localize("Players"));
		}
		AddBind("+scoreboard", Localize("Score"));
		AddBind("+show_chat; chat all", Localize("Chat"));
		vHints.push_back({"Esc", Localize("Menu"), DIM_COLOR});
	}

	CUIRect Bar;
	Ui()->Screen()->HSplitBottom(ROW_HEIGHT, nullptr, &Bar);
	Bar.w = Width;
	Bar.Draw(CUi::TERMINAL_HUD_COLOR, IGraphics::CORNER_NONE, 0.0f);
	Bar.VMargin(COLUMN_WIDTH, &Bar);
	Ui()->DrawTerminalHints(Bar, vHints, TEXTALIGN_ML);
}

// The icons of the normal HUD would only have a few pixels, so everything is shown as text
void CHud::RenderTerminalHud()
{
	if(GameClient()->m_Menus.HidesHud())
		return;

	Ui()->MapScreen();
	const CUIRect &Screen = *Ui()->Screen();
	const CNetObj_GameInfo &GameInfo = *GameClient()->m_Snap.m_pGameInfoObj;
	const bool GameOver = (GameInfo.m_GameStateFlags & GAMESTATEFLAG_GAMEOVER) != 0;
	const bool Spectating = GameClient()->m_Snap.m_SpecInfo.m_Active;
	const bool Playing = GameClient()->m_Snap.m_pLocalCharacter && !Spectating && !GameOver;
	const int ClientId = Spectating ? GameClient()->m_Snap.m_SpecInfo.m_SpectatorId : (Playing ? GameClient()->m_Snap.m_LocalClientId : SPEC_FREEVIEW);

	// Upper left corner
	float LeftY = 0.0f;
	if(ClientId != SPEC_FREEVIEW)
	{
		const CGameClient::CSnapState::CCharacterInfo &CharacterInfo = GameClient()->m_Snap.m_aCharacters[ClientId];
		if(g_Config.m_ClShowhudHealthAmmo)
			RenderTerminalHealthAndAmmo(Playing ? GameClient()->m_Snap.m_pLocalCharacter : &CharacterInfo.m_Cur, LeftY);
		if(CharacterInfo.m_HasExtendedData && g_Config.m_ClShowhudDDRace && GameClient()->m_GameInfo.m_HudDDRace &&
			(Playing || !GameClient()->m_MultiView.IsActivated() || GameClient()->m_MultiView.ShowHud()))
		{
			RenderTerminalPlayerState(ClientId, LeftY);
		}
	}
	if(g_Config.m_ClShowRecord)
		RenderTerminalRecord(LeftY);

	// Center
	char aText[64];
	float TimerWidth = 0.0f;
	const bool SuddenDeath = (GameInfo.m_GameStateFlags & GAMESTATEFLAG_SUDDENDEATH) != 0;
	if(SuddenDeath || g_Config.m_ClShowhudTimer)
	{
		const int Time = GameTimerSeconds();
		if(SuddenDeath)
			str_copy(aText, Localize("Sudden Death"));
		else
			str_time((int64_t)Time * 100, ETimeFormat::DAYS, aText, sizeof(aText));
		TimerWidth = TextRender()->TextWidth(FONT_SIZE, aText) + 2.0f * COLUMN_WIDTH;
		float x = CUIRect::SnapWidth((Screen.w - TimerWidth) / 2.0f);
		RenderTerminalLabel(x, 0.0f, aText, SuddenDeath ? BAD_COLOR : GameTimerColor(Time), CUi::TERMINAL_HUD_COLOR, TEXTALIGN_ML);
	}
	if(g_Config.m_ClShowLocalTimeAlways || GameClient()->m_Scoreboard.IsActive())
	{
		str_timestamp_format(aText, sizeof(aText), "%H:%M");
		float x = CUIRect::SnapWidth((Screen.w - TimerWidth) / 2.0f) - COLUMN_WIDTH;
		RenderTerminalLabel(x, 0.0f, aText, DIM_COLOR, CUi::TERMINAL_HUD_COLOR, TEXTALIGN_MR);
	}

	// Upper right corner
	float x = Screen.w;
	if(g_Config.m_ClShowfps)
	{
		str_format(aText, sizeof(aText), "%d fps", round_to_int(1.0f / Client()->FrameTimeAverage()));
		RenderTerminalLabel(x, 0.0f, aText, DIM_COLOR, CUi::TERMINAL_HUD_COLOR, TEXTALIGN_MR);
	}
	if(g_Config.m_ClShowpred && Client()->State() != IClient::STATE_DEMOPLAYBACK)
	{
		str_format(aText, sizeof(aText), "%d ms", Client()->GetPredictionTime());
		RenderTerminalLabel(x, 0.0f, aText, DIM_COLOR, CUi::TERMINAL_HUD_COLOR, TEXTALIGN_MR);
	}

	// Bottom
	float RightY = Screen.h - ROW_HEIGHT;
	x = Screen.w;
	if(Spectating && g_Config.m_ClShowhudSpectator)
		RenderTerminalSpectatorHud(x, RightY);
	if(!Input()->ReportsKeyRelease() && Client()->State() == IClient::STATE_ONLINE && (Playing || Spectating))
		RenderTerminalKeys(x, Playing);

	// Lower right corner
	if(g_Config.m_ClShowhudScore && !GameOver)
	{
		if(GameClient()->IsTeamPlay() && GameClient()->m_Snap.m_pGameDataObj)
			RenderTerminalTeamScore(RightY);
		else
			RenderTerminalScore(RightY);
	}
	if(Playing || Spectating)
		RenderTerminalMovementInformation(ClientId, RightY);
	if(g_Config.m_ClShowhudDummyActions && !GameOver && Client()->DummyConnected())
	{
		RightY -= ROW_HEIGHT;
		x = Screen.w;
		const auto &&RenderAction = [&](const char *pText, bool Active) {
			RenderTerminalLabel(x, RightY, pText, Active ? TextRender()->DefaultTextColor() : DIM_COLOR, Active ? Ui()->AccentColor().WithAlpha(0.85f) : CUi::TERMINAL_HUD_COLOR, TEXTALIGN_MR);
		};
		RenderAction(Localize("Hammerfly dummy"), g_Config.m_ClDummyHammer);
		RenderAction(Localize("Dummy copy"), g_Config.m_ClDummyCopyMoves);
	}
	if(Playing)
	{
		const int NumSpectators = SpectatorCount();
		if(NumSpectators > 0)
		{
			RightY -= ROW_HEIGHT;
			x = Screen.w;
			str_format(aText, sizeof(aText), "%s %d", Localize("Spectators"), NumSpectators);
			RenderTerminalLabel(x, RightY, aText, DIM_COLOR, CUi::TERMINAL_HUD_COLOR, TEXTALIGN_MR);
		}
	}

	RenderTerminalNotices();
	GameClient()->m_Voting.Render();
}
