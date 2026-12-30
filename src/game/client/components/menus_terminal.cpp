#include "countryflags.h"
#include "menus.h"

#include <base/hash.h>
#include <base/str.h>
#include <base/time.h>

#include <engine/demo.h>
#include <engine/favorites.h>
#include <engine/graphics.h>
#include <engine/serverbrowser.h>
#include <engine/shared/config.h>
#include <engine/shared/video.h>
#include <engine/terminal.h>
#include <engine/textrender.h>

#include <game/client/gameclient.h>
#include <game/client/lineinput.h>
#include <game/client/ui.h>
#include <game/client/ui_listbox.h>
#include <game/localization.h>

#include <algorithm>
#include <string>
#include <vector>

bool CMenus::HidesHud() const
{
	// The backgrounds of the texts would be visible behind the pages
	return Ui()->InTerminal() && m_MenuActive && Client()->State() == IClient::STATE_ONLINE && m_GamePage != PAGE_GAME;
}

bool CMenus::TerminalShortcut(char Character) const
{
	if(!Ui()->InTerminal() || Ui()->IsPopupOpen() || m_Popup != POPUP_NONE || CLineInput::GetActiveInput() != nullptr || GameClient()->m_GameConsole.IsActive())
		return false;
	const int Typed = Ui()->Terminal()->TypedCharacter();
	return Typed == Character || (Typed >= 'A' && Typed <= 'Z' && Typed - 'A' + 'a' == Character);
}

void CMenus::DrawTerminalCheckBox(const CUIRect *pRect, const char *pMark, bool Active, bool Hot, int Align) const
{
	char aBox[16];
	str_format(aBox, sizeof(aBox), "[%s]", pMark);
	SLabelProperties Props;
	const ColorRGBA BracketColor = ColorRGBA(1.0f, 1.0f, 1.0f, Hot ? 0.9f : (Active ? 0.5f : 0.25f));
	const ColorRGBA MarkColor = Hot ? ColorRGBA(1.0f, 1.0f, 1.0f) : ColorRGBA(0.55f, 0.95f, 0.55f, Active ? 1.0f : 0.5f);
	Props.m_vColorSplits.emplace_back(0, 1, BracketColor);
	Props.m_vColorSplits.emplace_back(1, str_length(pMark), MarkColor);
	Props.m_vColorSplits.emplace_back(1 + str_length(pMark), -1, BracketColor);
	Ui()->DoLabel(pRect, aBox, Hot ? 20.0f : 16.0f, Align, Props);
}

bool CMenus::TerminalTabsFit(float Width, bool Online) const
{
	std::vector<const char *> vpLabels = {Localize("Demos"), Localize("Editor"), Localize("Settings")};
	if(Online)
	{
		vpLabels.insert(vpLabels.end(), {Localize("Game"), Localize("Players"), Localize("Server info"), Localize("Browser"), Localize("Ghost"), Localize("Call vote")});
	}
	else
	{
		vpLabels.insert(vpLabels.end(), {Localize("Internet"), Localize("LAN"), Localize("Favorites")});
		for(const CCommunity *pCommunity : ServerBrowser()->FavoriteCommunities())
			vpLabels.push_back(pCommunity->Name());
	}
	float TabsWidth = 70.0f; // the buttons with an icon and the space in the middle
	for(const char *pLabel : vpLabels)
		TabsWidth += TextRender()->TextWidth(16.0f, pLabel) + 20.0f;
	return TabsWidth <= Width;
}

// Width of the first tab if the space next to the labels is the same for all tabs
float CMenus::TerminalTabWidth(float Width, const char *const *ppLabels, int NumLabels) const
{
	float LabelsWidth = 0.0f;
	for(int Label = 0; Label < NumLabels; Label++)
		LabelsWidth += TextRender()->TextWidth(16.0f, ppLabels[Label]);
	return TextRender()->TextWidth(16.0f, ppLabels[0]) + (Width - LabelsWidth) / NumLabels;
}

void CMenus::RenderTerminalFlag(CUIRect *pRect, int CountryCode) const
{
	// Flags cannot be made of characters if they only have one line
	if(TextRender()->GraphicsLineHeight() > 0.0f)
		return;
	CUIRect Flag;
	pRect->VSplitLeft(10.0f, nullptr, pRect);
	pRect->VSplitLeft(40.0f, &Flag, pRect);
	GameClient()->m_CountryFlags.Render(CountryCode, ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f), Flag.x + 3.0f, Flag.y + 1.5f, 34.0f, 17.0f);
}

void CMenus::RenderTerminalPlayers(CUIRect MainView)
{
	MainView.Draw(ms_ColorTabbarActive, IGraphics::CORNER_NONE, 0.0f);
	MainView.VMargin(10.0f, &MainView);

	class CColumns
	{
	public:
		CUIRect m_Tee;
		CUIRect m_Name;
		CUIRect m_Clan;
		CUIRect m_Skin;
		CUIRect m_Country;
		CUIRect m_aToggles[3];
	};
	const bool ShowSkin = MainView.w >= 1000.0f;
	const auto &&Split = [&](CUIRect Row) {
		CColumns Columns;
		for(int Toggle = 2; Toggle >= 0; Toggle--)
			Row.VSplitRight(110.0f, &Row, &Columns.m_aToggles[Toggle]);
		Row.VSplitRight(60.0f, &Row, &Columns.m_Country);
		if(ShowSkin)
			Row.VSplitRight(Row.w * 0.3f, &Row, &Columns.m_Skin);
		Row.VSplitLeft(20.0f, &Columns.m_Tee, &Row);
		Row.VSplitLeft(Row.w * 0.55f, &Columns.m_Name, &Columns.m_Clan);
		return Columns;
	};

	static CListBox s_ListBox;
	CUIRect Header;
	MainView.HSplitTop(20.0f, &Header, &MainView);
	Header.Draw(ColorRGBA(1.0f, 1.0f, 1.0f, 0.1f), IGraphics::CORNER_NONE, 0.0f);
	Header.VSplitRight(s_ListBox.ScrollbarWidthMax(), &Header, nullptr);
	const CColumns HeaderColumns = Split(Header);
	TextRender()->TextColor(1.0f, 1.0f, 1.0f, 0.65f);
	Ui()->DoLabel(&HeaderColumns.m_Name, Localize("Player"), 16.0f, TEXTALIGN_ML);
	Ui()->DoLabel(&HeaderColumns.m_Clan, Localize("Clan"), 16.0f, TEXTALIGN_ML);
	if(ShowSkin)
		Ui()->DoLabel(&HeaderColumns.m_Skin, Localize("Skin"), 16.0f, TEXTALIGN_ML);
	Ui()->DoLabel(&HeaderColumns.m_aToggles[0], Localize("Mute"), 16.0f, TEXTALIGN_MC);
	Ui()->DoLabel(&HeaderColumns.m_aToggles[1], Localize("Emoticons"), 16.0f, TEXTALIGN_MC);
	Ui()->DoLabel(&HeaderColumns.m_aToggles[2], Localize("Friends"), 16.0f, TEXTALIGN_MC);
	TextRender()->TextColor(TextRender()->DefaultTextColor());

	std::vector<int> vClientIds;
	for(const CNetObj_PlayerInfo *pInfo : GameClient()->m_Snap.m_apInfoByName)
	{
		if(pInfo != nullptr && pInfo->m_ClientId != GameClient()->m_Snap.m_LocalClientId)
			vClientIds.push_back(pInfo->m_ClientId);
	}

	// The keyboard selects the buttons, not the rows
	s_ListBox.SetActive(false);
	s_ListBox.DoStart(20.0f, vClientIds.size(), 1, 3, -1, &MainView, false);
	for(const int ClientId : vClientIds)
	{
		const CGameClient::CClientData &Client = GameClient()->m_aClients[ClientId];
		const CListboxItem Item = s_ListBox.DoNextItem(&Client);
		CUIRect Row = Item.m_Rect;
		Row.VSplitRight(s_ListBox.ScrollbarWidthMax() - s_ListBox.ScrollbarWidth(), &Row, nullptr);
		const CColumns Columns = Split(Row);
		DoPlayerToggles(ClientId, Columns.m_aToggles[0], Columns.m_aToggles[1], Columns.m_aToggles[2]);
		if(!Item.m_Visible)
			continue;

		CTeeRenderInfo TeeInfo = Client.m_RenderInfo;
		TeeInfo.m_Size = Columns.m_Tee.h;
		RenderTools()->RenderIdleTeeAtCenter(&TeeInfo, Columns.m_Tee.TopLeft() + vec2(5.0f, Columns.m_Tee.h / 2.0f));
		Ui()->DoLabel(&Columns.m_Name, Client.m_aName, 16.0f, TEXTALIGN_ML);
		TextRender()->TextColor(1.0f, 1.0f, 1.0f, 0.7f);
		Ui()->DoLabel(&Columns.m_Clan, Client.m_aClan, 16.0f, TEXTALIGN_ML);
		if(ShowSkin)
			Ui()->DoLabel(&Columns.m_Skin, Client.m_aSkinName, 16.0f, TEXTALIGN_ML);
		TextRender()->TextColor(TextRender()->DefaultTextColor());
		GameClient()->m_CountryFlags.Render(Client.m_Country, ColorRGBA(1.0f, 1.0f, 1.0f, 0.7f), Columns.m_Country.x, Columns.m_Country.y, 40.0f, Columns.m_Country.h);
	}
	s_ListBox.DoEnd();
}

void CMenus::RenderTerminalDemoDetails(CUIRect View, const CDemoItem &Item) const
{
	const auto &&DoRow = [&](const char *pLabel, const char *pValue) {
		CUIRect Row, Label;
		View.HSplitTop(20.0f, &Row, &View);
		Row.VSplitLeft(120.0f, &Label, &Row);
		TextRender()->TextColor(1.0f, 1.0f, 1.0f, 0.6f);
		Ui()->DoLabel(&Label, pLabel, 16.0f, TEXTALIGN_ML);
		TextRender()->TextColor(TextRender()->DefaultTextColor());
		Ui()->DoLabel(&Row, pValue, 16.0f, TEXTALIGN_ML);
	};
	char aBuf[SHA256_MAXSTRSIZE];
	const auto &&FormatSize = [&](float Size) {
		if(Size > 1024.0f * 1024.0f)
			str_format(aBuf, sizeof(aBuf), Localize("%.2f MiB"), Size / 1024.0f / 1024.0f);
		else
			str_format(aBuf, sizeof(aBuf), Localize("%.2f KiB"), Size / 1024.0f);
		return aBuf;
	};

	View.HSplitTop(20.0f, nullptr, &View);
	str_timestamp_ex(Item.m_Date, aBuf, sizeof(aBuf), TimestampFormat::SPACE);
	DoRow(Localize("Created"), aBuf);
	if(!Item.m_Valid)
		return;

	str_time((int64_t)Item.Length() * 100, ETimeFormat::HOURS, aBuf, sizeof(aBuf));
	DoRow(Localize("Length"), aBuf);
	str_format(aBuf, sizeof(aBuf), "%d", Item.NumMarkers());
	DoRow(Localize("Markers"), aBuf);
	DoRow(Localize("Size"), FormatSize(Item.m_Size));
	DoRow(Localize("Type"), Item.m_Info.m_aType);
	str_format(aBuf, sizeof(aBuf), "%d", Item.m_Info.m_Version);
	DoRow(Localize("Version"), aBuf);
	DoRow(Localize("Netversion"), Item.m_Info.m_aNetversion);

	View.HSplitTop(20.0f, nullptr, &View);
	DoRow(Localize("Map"), Item.m_Info.m_aMapName);
	DoRow(Localize("Map size"), Item.MapSize() == 0 ? Localize("map not included", "Demo details") : FormatSize(Item.MapSize()));
	if(Item.m_MapInfo.m_Sha256.has_value())
	{
		sha256_str(Item.m_MapInfo.m_Sha256.value(), aBuf, sizeof(aBuf));
		DoRow("SHA256", aBuf);
	}
	else
	{
		str_format(aBuf, sizeof(aBuf), "%08x", Item.m_MapInfo.m_Crc);
		DoRow("CRC32", aBuf);
	}
}

void CMenus::RenderTerminalDemoFrame(const CUIRect *pRect) const
{
	char aDemoName[IO_MAX_PATH_LENGTH];
	DemoPlayer()->GetDemoName(aDemoName, sizeof(aDemoName));
	Ui()->DrawTerminalFrame(pRect, CUi::TERMINAL_POPUP_COLOR.WithAlpha(0.9f), ColorRGBA(1.0f, 1.0f, 1.0f, 0.35f), aDemoName, nullptr);

	std::vector<CUi::CTerminalHint> vHints;
	if(m_DemoPlayerState != DEMOPLAYER_NONE)
	{
		vHints = {{"Enter", Localize("Ok")}, {"Tab", Localize("Next")}, {"Esc", Localize("Abort")}};
	}
	else
	{
		if(g_Config.m_ClDemoKeyboardShortcuts)
			vHints = {{"Space", Localize("Pause")}, {"←→", Localize("Skip")}, {"↑↓", Localize("Speed")}, {",.", Localize("Tick")}, {"0-9", Localize("Jump")}};
		vHints.push_back({"C", Localize("Close")});
		vHints.push_back({"Tab", Localize("Next")});
		vHints.push_back({"Esc", Localize("Hide")});
	}
	CUIRect Line;
	pRect->HSplitBottom(20.0f, nullptr, &Line);
	Line.VMargin(30.0f, &Line);
	Line = Ui()->DrawTerminalHints(Line, vHints, TEXTALIGN_ML);
	TextRender()->Text(Line.x - 10.0f, Line.y, 16.0f, "\u00A0");
}

void CMenus::RenderTerminalSeekBar(const CUIRect *pRect, bool Hot) const
{
	const IDemoPlayer::CInfo *pInfo = DemoPlayer()->BaseInfo();
	const float TotalTicks = std::max(pInfo->m_LastTick - pInfo->m_FirstTick, 1);
	const float CellWidth = CUIRect::SnapWidth(10.0f);
	const auto &&TickX = [&](int Tick) {
		return pRect->x + round_to_int(std::clamp((Tick - pInfo->m_FirstTick) / TotalTicks, 0.0f, 1.0f) * (pRect->w / CellWidth - 1.0f)) * CellWidth;
	};
	const float HandleX = TickX(pInfo->m_CurrentTick);
	const auto &&DrawMark = [&](int Tick, const char *pText, ColorRGBA Color) {
		if(TickX(Tick) == HandleX)
			return;
		TextRender()->TextColor(Color);
		TextRender()->Text(TickX(Tick), pRect->y, 20.0f, pText);
		TextRender()->TextColor(TextRender()->DefaultTextColor());
	};

	constexpr ColorRGBA SliceColor = ColorRGBA(1.0f, 0.45f, 0.45f, 1.0f);
	const int SliceBegin = g_Config.m_ClDemoSliceBegin;
	const int SliceEnd = g_Config.m_ClDemoSliceEnd;
	if(SliceBegin != -1 && SliceEnd != -1)
	{
		const CUIRect Slice = {TickX(SliceBegin), pRect->y, TickX(SliceEnd) + CellWidth - TickX(SliceBegin), pRect->h};
		Slice.Draw(ColorRGBA(1.0f, 0.0f, 0.0f, 0.3f), IGraphics::CORNER_NONE, 0.0f);
	}
	Ui()->DrawTerminalSlider(pRect, (pInfo->m_CurrentTick - pInfo->m_FirstTick) / TotalTicks, Hot);
	for(int Marker = 0; Marker < pInfo->m_NumTimelineMarkers; Marker++)
		DrawMark(pInfo->m_aTimelineMarkers[Marker], "◆", ColorRGBA(1.0f, 0.85f, 0.3f, 1.0f));
	if(SliceBegin != -1)
		DrawMark(SliceBegin, "[", SliceColor);
	if(SliceEnd != -1)
		DrawMark(SliceEnd, "]", SliceColor);
}

void CMenus::RenderTerminalVideoProgress()
{
#if defined(CONF_VIDEORECORDER)
	if(IVideo::Current() == nullptr || !Ui()->Terminal()->IsOffscreen())
		return;

	// Characters are only visible in the terminal and not part of the video
	Ui()->Terminal()->SetOffscreen(false);
	Ui()->MapScreen();

	const IDemoPlayer::CInfo *pInfo = DemoPlayer()->BaseInfo();
	const float Progress = std::clamp((pInfo->m_CurrentTick - pInfo->m_FirstTick) / (float)std::max(pInfo->m_LastTick - pInfo->m_FirstTick, 1), 0.0f, 1.0f);
	const std::string Title = std::string("● ") + Localize("Rendering video");
	char aProgress[8];
	str_format(aProgress, sizeof(aProgress), "%d%%", (int)(Progress * 100.0f));

	CUIRect Row = *Ui()->Screen();
	Row = {Row.x + 10.0f, Row.y + Row.h - 20.0f, Row.w - 20.0f, 20.0f};
	const CUIRect Hints = Ui()->DrawTerminalHints(Row, {{"Space", pInfo->m_Paused ? Localize("Play") : Localize("Pause")}, {"C", Localize("Stop")}}, TEXTALIGN_MR);
	TextRender()->TextColor(1.0f, 0.4f, 0.4f, 1.0f);
	TextRender()->Text(Row.x, Row.y, 20.0f, Title.c_str());
	TextRender()->TextColor(TextRender()->DefaultTextColor());
	const float LineX = Row.x + TextRender()->TextWidth(20.0f, Title.c_str()) + 20.0f;
	const float ProgressX = Hints.x - 60.0f;
	const CUIRect Line = {LineX, Row.y, ProgressX - LineX - 10.0f, Row.h};
	Ui()->DrawTerminalLine(&Line, Progress);
	TextRender()->Text(ProgressX, Row.y, 16.0f, aProgress);
	const bool Stop = !IsActive() && TerminalShortcut('c');

	Ui()->Terminal()->SetOffscreen(true);
	Ui()->MapScreen();
	if(Stop)
	{
		Client()->Disconnect();
		SetMenuPage(PAGE_DEMOS);
		DemolistOnUpdate(false);
	}
#endif
}

CUIRect CMenus::RenderTerminalPopup(CUIRect Screen, const char *pTitle, const char *pText)
{
	// Rows between the text and the lower line of the frame
	int ContentRows = 1;
	switch(m_Popup)
	{
	case POPUP_LANGUAGE:
		pTitle = Localize("Language");
		ContentRows = round_to_int(Screen.h / 20.0f) - 5;
		break;
	case POPUP_QUIT:
	case POPUP_RESTART:
		if(GameClient()->Editor()->HasUnsavedData() || GameClient()->m_TouchControls.HasEditingChanges() || m_MenusIngameTouchControls.UnsavedChanges())
			ContentRows = 6;
		break;
	case POPUP_PASSWORD:
	{
		// The name of the server is only shown if it is known
		const CServerBrowser::CServerEntry *pEntry = ServerBrowser()->Find(Client()->ServerAddress());
		ContentRows = pEntry != nullptr && pEntry->m_GotInfo ? 10 : 7;
		break;
	}
	case POPUP_RENAME_DEMO:
	case POPUP_SAVE_SKIN:
		ContentRows = 5;
		break;
	case POPUP_RENDER_DEMO:
		ContentRows = Client()->State() == IClient::STATE_ONLINE ? 11 : 9; // the player is warned about the disconnect
		break;
	case POPUP_RENDER_DONE:
		ContentRows = 5;
		break;
	case POPUP_FIRST_LAUNCH:
		ContentRows = 6;
		break;
	case POPUP_JOIN_TUTORIAL:
		ContentRows = 6;
		break;
	}

	std::string Text = pText;
	const float Width = std::min(Screen.w - 20.0f, 720.0f);
	if(TextRender()->TextWidth(20.0f, pTitle) > Width - 60.0f)
	{
		Text = std::string(pTitle) + "\n\n" + Text;
		pTitle = "";
	}

	CTextCursor Cursor;
	Cursor.m_FontSize = 16.0f;
	Cursor.m_LineWidth = Width - 60.0f;
	CTextCursor MeasureCursor = Cursor;
	MeasureCursor.m_Flags = 0;
	if(!Text.empty())
		TextRender()->TextEx(&MeasureCursor, Text.c_str());
	const float TextHeight = Text.empty() ? 0.0f : MeasureCursor.Height() + 20.0f;

	CUIRect Box = CUi::TerminalPopupRect(Screen, vec2(Width, 40.0f + TextHeight + ContentRows * 20.0f + 20.0f));
	Ui()->DrawTerminalFrame(&Box, CUi::TERMINAL_POPUP_COLOR, m_Popup == POPUP_WARNING ? ColorRGBA(1.0f, 0.4f, 0.4f, 1.0f) : Ui()->AccentColor(), pTitle, nullptr);
	Box.HSplitTop(40.0f, nullptr, &Box);
	if(!Text.empty())
	{
		CUIRect TextRect;
		Box.HSplitTop(TextHeight, &TextRect, &Box);
		const float TextWidth = MeasureCursor.m_LongestLineWidth;
		Cursor.SetPosition(TextRect.TopLeft() + vec2(MeasureCursor.m_LineCount == 1 ? CUIRect::SnapWidth((TextRect.w - TextWidth) / 2.0f) : 30.0f, 0.0f));
		TextRender()->TextEx(&Cursor, Text.c_str());
	}
	return Box;
}

void CMenus::HandleBrowserShortcuts()
{
	static constexpr char TOOLBOX_SHORTCUTS[] = {'f', 'i', 'p'};
	for(size_t Page = 0; Page < std::size(TOOLBOX_SHORTCUTS); Page++)
	{
		if(!TerminalShortcut(TOOLBOX_SHORTCUTS[Page]))
			continue;
		const bool Visible = m_ToolBoxVisible.value_or(Ui()->Screen()->w >= 1100.0f);
		m_ToolBoxVisible = !Visible || g_Config.m_UiToolboxPage != (int)Page;
		g_Config.m_UiToolboxPage = Page;
	}

	const CServerInfo *pServer = ServerBrowser()->SortedGet(m_SelectedIndex);
	if(pServer != nullptr && TerminalShortcut('b'))
	{
		if(pServer->m_Favorite != TRISTATE::NONE)
			Favorites()->Remove(pServer->m_aAddresses, pServer->m_NumAddresses);
		else
			Favorites()->Add(pServer->m_aAddresses, pServer->m_NumAddresses);
		Client()->ServerBrowserUpdate();
	}
}

void CMenus::RenderTerminalHints(CUIRect Bar, IClient::EClientState ClientState)
{
	Bar.Draw(CUi::TERMINAL_POPUP_COLOR, IGraphics::CORNER_NONE, 0.0f);
	Bar.VMargin(10.0f, &Bar);
	if(GameClient()->m_GameConsole.IsActive())
		return;

	const bool Offline = ClientState == IClient::STATE_OFFLINE;
	const int Page = Offline ? m_MenuPage : m_GamePage;
	std::vector<CUi::CTerminalHint> vHints;
	if(Ui()->IsPopupOpen())
	{
		vHints = {{"Enter", Localize("Ok")}, {"Tab", Localize("Next")}, {"Esc", Localize("Close")}};
	}
	else if(m_Popup != POPUP_NONE && (Offline || ClientState == IClient::STATE_ONLINE || ClientState == IClient::STATE_DEMOPLAYBACK))
	{
		const char *pConfirm = Localize("Ok");
		const char *pCancel = nullptr;
		switch(m_Popup)
		{
		case POPUP_CONFIRM:
			pConfirm = m_aPopupButtons[BUTTON_CONFIRM].m_aLabel;
			pCancel = m_aPopupButtons[BUTTON_CANCEL].m_aLabel;
			break;
		case POPUP_QUIT:
		case POPUP_RESTART:
		case POPUP_SAVE_SKIN:
			pConfirm = Localize("Yes");
			pCancel = Localize("No");
			break;
		case POPUP_PASSWORD:
			pConfirm = Localize("Try again");
			pCancel = Localize("Abort");
			break;
		case POPUP_FIRST_LAUNCH:
			pConfirm = Localize("Join Tutorial Server");
			pCancel = Localize("Skip Tutorial");
			break;
		case POPUP_RENAME_DEMO:
		case POPUP_RENDER_DEMO:
			pCancel = Localize("Abort");
			break;
		}
		vHints.push_back({"Enter", pConfirm});
		if(pCancel != nullptr)
			vHints.push_back({"Esc", pCancel});
		vHints.push_back({"Tab", Localize("Next")});
	}
	else if(ClientState == IClient::STATE_CONNECTING || ClientState == IClient::STATE_LOADING)
	{
		vHints = {{"Esc", Localize("Abort")}, {"F1", Localize("Console")}};
	}
	else if(CLineInput::GetActiveInput() != nullptr)
	{
		vHints = {{"Esc", Localize("Leave input")}, {"Tab", Localize("Next")}, {"^A", Localize("Select all")}, {"^C", Localize("Copy")}, {"^V", Localize("Paste")}};
	}
	else if(Offline && m_ShowStart)
	{
		vHints = {{"↑↓", Localize("Select")}, {"Enter", Localize("Open")}, {"F1", Localize("Console")}, {"Esc", Localize("Quit")}};
	}
	else
	{
		if((Offline && Page >= PAGE_INTERNET && Page <= PAGE_FAVORITE_COMMUNITY_5) || (!Offline && Page == PAGE_NETWORK))
		{
			vHints = {{"Enter", Localize("Connect")}, {"/", Localize("Search")}, {"F5", Localize("Refresh")}, {"B", Localize("Favorite")}, {"F", Localize("Filter")}, {"I", Localize("Info")}, {"P", Localize("Friends")}, {"←→", Localize("Change page")}};
		}
		else if(Page == PAGE_DEMOS)
		{
			const CDemoItem *pItem = SelectedDemo();
			if(pItem != nullptr)
				vHints.push_back({"Enter", pItem->m_IsDir ? Localize("Open") : Localize("Play")});
			if(CanEditSelectedDemo())
				vHints.push_back({"D", Localize("Delete")});
#if defined(CONF_VIDEORECORDER)
			if(pItem != nullptr && !pItem->m_IsDir)
				vHints.push_back({"R", Localize("Render")});
#endif
			vHints.push_back({"I", Localize("Info")});
			vHints.push_back({"F5", Localize("Refresh")});
		}
		else
		{
			vHints = {{"↑↓", Localize("Select")}, {"←→", Localize("Change")}, {"Enter", Localize("Ok")}};
		}
		if(Ui()->SearchVisible())
			vHints.push_back({"/", Localize("Search")});
		vHints.push_back({"Tab", Localize("Next")});
		vHints.push_back({"Esc", Offline ? Localize("Main menu") : Localize("Back to game")});
	}

	Ui()->DrawTerminalHints(Bar, vHints, TEXTALIGN_ML);
}

const char *CMenus::TerminalProblem() const
{
	const ITerminal *pTerminal = Ui()->Terminal();
	const auto &&Is = [&](const char *pName) { return str_startswith_nocase(pTerminal->Name(), pName) != nullptr; };
	if(!pTerminal->ReportsKeyRelease())
	{
		if(Is("tmux") || Is("screen"))
			return Localize("Press a key once to hold it and again to release it. Start the client outside of tmux and screen to hold keys as usual.");
		if(Is("WezTerm"))
			return Localize("Press a key once to hold it and again to release it. Set enable_kitty_keyboard = true in the configuration of WezTerm to hold keys as usual.");
		return Localize("Press a key once to hold it and again to release it. Use for example kitty, Ghostty, foot, Alacritty or iTerm2 to hold keys as usual.");
	}
	if(Is("iTerm2") && !g_Config.m_TermRightClick)
		return Localize("Enable \"Right click reported to apps, does not open menu\" in the pointer settings of iTerm2 to hook with the right mouse button.");
	return nullptr;
}

void CMenus::RenderTerminalProblem(CUIRect Screen) const
{
	const char *pProblem = TerminalProblem();
	if(pProblem == nullptr)
		return;
	SLabelProperties Props;
	Props.m_MaxWidth = Screen.w - 40.0f;
	CUIRect Bar, Mark;
	Screen.HSplitTop(TextRender()->TextBoundingBox(16.0f, pProblem, -1, Props.m_MaxWidth).m_H, &Bar, nullptr);
	Bar.Draw(ColorRGBA(0.3f, 0.2f, 0.0f, 0.9f), IGraphics::CORNER_NONE, 0.0f);
	Bar.VMargin(10.0f, &Bar);
	Bar.VSplitLeft(20.0f, &Mark, &Bar);
	TextRender()->TextColor(1.0f, 0.8f, 0.3f, 1.0f);
	Ui()->DoLabel(&Mark, "!", 20.0f, TEXTALIGN_TL);
	TextRender()->TextColor(TextRender()->DefaultTextColor());
	Ui()->DoLabel(&Bar, pProblem, 16.0f, TEXTALIGN_TL, Props);
}

void CMenus::RenderSettingsTerminal(CUIRect MainView)
{
	const ITerminal *pTerminal = Ui()->Terminal();
	const char *const apGraphics[] = {Localize("Automatic"), Localize("Half blocks"), Localize("Quadrants"), Localize("Sextants"), Localize("Octants"), Localize("Images")};
	const char *const apColors[] = {Localize("Automatic"), Localize("True color"), Localize("256 colors")};

	CUIRect Settings, Info, Hints;
	if(MainView.w >= 900.0f || !Ui()->InTerminal())
	{
		MainView.HSplitTop(220.0f, &Info, &Hints);
		Info.VSplitMid(&Settings, &Info, 20.0f);
	}
	else
	{
		MainView.HSplitTop(200.0f, &Settings, &Info);
		Info.HSplitTop(200.0f, &Info, &Hints);
	}
	RenderServerInfoSection(&Settings, Localize("Settings"));
	RenderServerInfoSection(&Info, Localize("Terminal"));

	CUIRect Row, Label;
	const auto &&DoDropDown = [&](const char *pLabel, int *pValue, const char *const *ppNames, int Num, CUi::SDropDownState &State) {
		Settings.HSplitTop(20.0f, &Row, &Settings);
		Row.VSplitMid(&Label, &Row);
		Ui()->DoLabel(&Label, pLabel, 16.0f, TEXTALIGN_ML);
		*pValue = Ui()->DoDropDown(&Row, *pValue, const_cast<const char **>(ppNames), Num, State);
	};
	static CUi::SDropDownState s_GraphicsState;
	static CScrollRegion s_GraphicsScrollRegion;
	s_GraphicsState.m_SelectionPopupContext.m_pScrollRegion = &s_GraphicsScrollRegion;
	DoDropDown(Localize("Graphics"), &g_Config.m_TermGraphics, apGraphics, std::size(apGraphics), s_GraphicsState);
	static CUi::SDropDownState s_ColorsState;
	static CScrollRegion s_ColorsScrollRegion;
	s_ColorsState.m_SelectionPopupContext.m_pScrollRegion = &s_ColorsScrollRegion;
	DoDropDown(Localize("Colors"), &g_Config.m_TermColors, apColors, std::size(apColors), s_ColorsState);

	Settings.HSplitTop(20.0f, &Row, &Settings);
	Ui()->DoScrollbarOption(&g_Config.m_TermRefreshRate, &g_Config.m_TermRefreshRate, &Row, Localize("Refresh Rate"), 10, 240, &CUi::ms_LinearScrollbarScale, CUi::SCROLLBAR_OPTION_NOCLAMPVALUE, " Hz");
	DoGraphicsCheckBoxes(&Settings);
	static CButtonContainer s_UiColorResetId;
	DoLine_ColorPicker(&s_UiColorResetId, 20.0f, 16.0f, 0.0f, &Settings, Localize("UI Color"), &g_Config.m_UiColor, color_cast<ColorRGBA>(ColorHSLA(DefaultConfig::UiColor, true)), false, nullptr, true);

	const auto &&DoInfo = [&](const char *pLabel, const char *pValue) {
		Info.HSplitTop(20.0f, &Row, &Info);
		Row.VSplitMid(&Label, &Row);
		TextRender()->TextColor(1.0f, 1.0f, 1.0f, 0.6f);
		Ui()->DoLabel(&Label, pLabel, 16.0f, TEXTALIGN_ML);
		TextRender()->TextColor(TextRender()->DefaultTextColor());
		Ui()->DoLabel(&Row, pValue, 16.0f, TEXTALIGN_ML);
	};
	char aBuf[64];
	DoInfo(Localize("Name"), pTerminal->Name());
	str_format(aBuf, sizeof(aBuf), "%d × %d", pTerminal->Columns(), pTerminal->Rows());
	DoInfo(Localize("Size"), aBuf);
	str_format(aBuf, sizeof(aBuf), "%d × %d", pTerminal->CellSize().x, pTerminal->CellSize().y);
	DoInfo(Localize("Character size"), aBuf);
	DoInfo(Localize("Graphics"), apGraphics[(int)pTerminal->Graphics()]);
	DoInfo(Localize("Colors"), apColors[(int)pTerminal->Colors()]);
	DoInfo(Localize("Hold keys"), pTerminal->ReportsKeyRelease() ? Localize("Yes") : Localize("Press again to release"));
	DoInfo(Localize("Mouse position"), pTerminal->ReportsMousePixels() ? Localize("Pixels") : Localize("Characters"));
	DoInfo(Localize("Images"), pTerminal->SupportsImages() ? Localize("Yes") : Localize("No"));

	std::string Text;
	if(const char *pProblem = TerminalProblem())
		Text = pProblem;
	if(str_startswith_nocase(pTerminal->Name(), "iTerm2") != nullptr && pTerminal->AllowsImages() && !pTerminal->SupportsImages())
	{
		if(!Text.empty())
			Text += "\n\n";
		Text += Localize("Update iTerm2 to version 3.7.3 or newer to show graphics as images.");
	}
	if(!Text.empty())
	{
		Hints.HSplitTop(160.0f, &Hints, nullptr);
		RenderServerInfoSection(&Hints, Localize("Hints"));
		SLabelProperties Props;
		Props.m_MaxWidth = Hints.w;
		Ui()->DoLabel(&Hints, Text.c_str(), 16.0f, TEXTALIGN_TL, Props);
	}
}
