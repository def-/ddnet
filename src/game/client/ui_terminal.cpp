#include "ui.h"
#include "ui_scrollregion.h"

#include <base/math.h>
#include <base/str.h>

#include <engine/graphics.h>
#include <engine/input.h>
#include <engine/keys.h>
#include <engine/shared/config.h>
#include <engine/terminal.h>
#include <engine/textrender.h>

#include <algorithm>
#include <cmath>
#include <string>

static constexpr unsigned NAVIGATION_HOTKEYS = CUi::HOTKEY_UP | CUi::HOTKEY_DOWN | CUi::HOTKEY_LEFT | CUi::HOTKEY_RIGHT |
					       CUi::HOTKEY_PAGE_UP | CUi::HOTKEY_PAGE_DOWN | CUi::HOTKEY_HOME | CUi::HOTKEY_END | CUi::HOTKEY_TAB;

static CUIRect Intersection(const CUIRect &a, const CUIRect &b)
{
	CUIRect Result;
	Result.x = std::max(a.x, b.x);
	Result.y = std::max(a.y, b.y);
	Result.w = std::max(std::min(a.x + a.w, b.x + b.w) - Result.x, 0.0f);
	Result.h = std::max(std::min(a.y + a.h, b.y + b.h) - Result.y, 0.0f);
	return Result;
}

// Distance between two ranges, zero if they overlap
static float RangeGap(float Begin1, float Size1, float Begin2, float Size2)
{
	return std::max({Begin2 - (Begin1 + Size1), Begin1 - (Begin2 + Size2), 0.0f});
}

const CUi::CFocusItem *CUi::FindFocusItem(const void *pId) const
{
	if(pId == nullptr)
		return nullptr;
	const auto Found = std::find_if(m_vFocusItems.begin(), m_vFocusItems.end(), [pId](const CFocusItem &Item) { return Item.m_pId == pId; });
	return Found == m_vFocusItems.end() ? nullptr : &*Found;
}

const CUi::CFocusItem *CUi::FocusItem() const
{
	return m_KeyboardUsed ? FindFocusItem(m_pFocusItem) : nullptr;
}

std::optional<CUi::EFocusKind> CUi::FocusKind() const
{
	const CFocusItem *pItem = FocusItem();
	return pItem == nullptr ? std::nullopt : std::make_optional(pItem->m_Kind);
}

bool CUi::ListHasFocus(const void *pId) const
{
	const std::optional<EFocusKind> Kind = FocusKind();
	return !Kind.has_value() || Kind.value() != EFocusKind::LIST || m_pFocusItem == pId;
}

void CUi::AddFocusItem(const void *pId, const CUIRect *pRect, EFocusKind Kind)
{
	if(m_FocusLayer > 0 && !IsClipped())
		m_PopupContentBottom = std::max(m_PopupContentBottom, pRect->y + pRect->h);
	if(!m_KeyboardNavigation || !Enabled())
		return;
	m_vNextFocusItems.push_back({pId, *pRect, IsClipped() ? *ClipArea() : *Screen(), Kind, m_FocusLayer, m_vpScrollRegions.empty() ? nullptr : m_vpScrollRegions.back()});
}

void CUi::SetDefaultFocusItem(const void *pId)
{
	m_pDefaultFocusItem = pId;
	if(m_KeyboardNavigation && !m_PointerUsed && FindFocusItem(m_pFocusItem) == nullptr && FindFocusItem(pId) != nullptr)
	{
		m_pFocusItem = pId;
		m_KeyboardUsed = true;
	}
}

void CUi::SetFocusItem(const CFocusItem &Item)
{
	m_KeyboardUsed = true;
	m_FocusMoved = true;
	m_pFocusItem = Item.m_pId;
	m_FocusRect = Item.m_Rect;
	if(Item.m_Kind == EFocusKind::INPUT)
		SetActiveItem(Item.m_pId);
	else
		m_pLastActiveItem = nullptr;
	if(Item.m_pScrollRegion != nullptr)
		Item.m_pScrollRegion->ScrollIntoView(Item.m_Rect);
}

void CUi::LeaveInput()
{
	m_pLastActiveItem = nullptr;
	m_pFocusItem = nullptr;
	if(CLineInput *pActiveInput = CLineInput::GetActiveInput())
		pActiveInput->Deactivate();
}

void CUi::DiscardNavigationKeys()
{
	m_HotkeysPressed &= ~(NAVIGATION_HOTKEYS & ~HOTKEY_TAB);
}

const CUi::CFocusItem *CUi::NextTabStop(int Direction) const
{
	const int NumItems = m_vFocusItems.size();
	const CFocusItem *pCurrent = FindFocusItem(m_pFocusItem);
	int Index = pCurrent != nullptr ? pCurrent - m_vFocusItems.data() : (Direction > 0 ? -1 : NumItems);
	for(int i = 0; i < NumItems; i++)
	{
		Index = (Index + Direction + NumItems) % NumItems;
		const CFocusItem &Item = m_vFocusItems[Index];
		if(Item.m_Layer == m_vPopupMenus.size() && Item.m_pId != m_pFocusItem && Item.m_Kind != EFocusKind::INACTIVE_TAB &&
			(Item.m_pScrollRegion != nullptr || Intersection(Item.m_Rect, Item.m_ClipArea).h > 0.0f))
			return &Item;
	}
	return nullptr;
}

const CUi::CFocusItem *CUi::NearestFocusItem(ivec2 Direction) const
{
	const CFocusItem *pCurrent = FindFocusItem(m_pFocusItem);
	if(pCurrent == nullptr || pCurrent->m_Layer != m_vPopupMenus.size())
		return nullptr;

	const auto &&FindNearest = [&](bool SameRegion) {
		const CUIRect &From = pCurrent->m_Rect;
		const CFocusItem *pNearest = nullptr;
		float NearestCost = 0.0f;
		for(const CFocusItem &Item : m_vFocusItems)
		{
			if(Item.m_Layer != pCurrent->m_Layer || Item.m_pId == pCurrent->m_pId)
				continue;
			const CUIRect VisibleRect = Intersection(Item.m_Rect, Item.m_ClipArea);
			if(SameRegion ? Item.m_pScrollRegion != pCurrent->m_pScrollRegion : (VisibleRect.w <= 0.0f || VisibleRect.h <= 0.0f))
				continue;

			const CUIRect &To = Item.m_Rect;
			float Distance;
			float Cost;
			if(Direction.y != 0)
			{
				Distance = Direction.y > 0 ? To.y - (From.y + From.h) : From.y - (To.y + To.h);
				Cost = Distance + 2.0f * RangeGap(From.x, From.w, To.x, To.w) + 0.05f * absolute(To.x - From.x);
			}
			else
			{
				Distance = Direction.x > 0 ? To.x - (From.x + From.w) : From.x - (To.x + To.w);
				Cost = Distance + 4.0f * RangeGap(From.y, From.h, To.y, To.h) + 0.5f * absolute(To.y - From.y);
			}
			if(Distance >= -1.0f && (pNearest == nullptr || Cost < NearestCost))
			{
				pNearest = &Item;
				NearestCost = Cost;
			}
		}
		return pNearest;
	};

	// Items outside of the visible part of the current scroll region come before all other items
	const CFocusItem *pNext = pCurrent->m_pScrollRegion != nullptr && Direction.y != 0 ? FindNearest(true) : nullptr;
	if(pNext == nullptr)
		pNext = FindNearest(false);

	const auto &&SameTabs = [&](const CFocusItem &Other) {
		return Other.m_Layer == pNext->m_Layer && (absolute(Other.m_Rect.x - pNext->m_Rect.x) < 1.0f || absolute(Other.m_Rect.y - pNext->m_Rect.y) < 1.0f);
	};
	if(pNext != nullptr && pNext->m_Kind == EFocusKind::INACTIVE_TAB && !SameTabs(*pCurrent))
	{
		for(const CFocusItem &Item : m_vFocusItems)
		{
			if(Item.m_Kind == EFocusKind::ACTIVE_TAB && SameTabs(Item))
				return &Item;
		}
	}
	return pNext;
}

const CUi::CFocusItem *CUi::NextFocusItem(unsigned Hotkeys)
{
	if((Hotkeys & HOTKEY_TAB) != 0)
		return NextTabStop(Input()->ShiftIsPressed() ? -1 : 1);
	if((Hotkeys & HOTKEY_UP) != 0)
		return NearestFocusItem(ivec2(0, -1));
	if((Hotkeys & HOTKEY_DOWN) != 0)
		return NearestFocusItem(ivec2(0, 1));
	if((Hotkeys & HOTKEY_LEFT) != 0)
		return NearestFocusItem(ivec2(-1, 0));
	if((Hotkeys & HOTKEY_RIGHT) != 0)
		return NearestFocusItem(ivec2(1, 0));
	if((Hotkeys & (HOTKEY_PAGE_UP | HOTKEY_PAGE_DOWN)) == 0)
		return nullptr;

	const void *pStart = m_pFocusItem;
	const CFocusItem *pNext = nullptr;
	for(int i = 0; i < 8; i++)
	{
		const CFocusItem *pItem = NearestFocusItem(ivec2(0, (Hotkeys & HOTKEY_PAGE_UP) != 0 ? -1 : 1));
		if(pItem == nullptr)
			break;
		pNext = pItem;
		m_pFocusItem = pItem->m_pId;
	}
	m_pFocusItem = pStart;
	return pNext;
}

void CUi::ClearHotkeys()
{
	m_SearchVisible = false;
	if(!m_KeyboardNavigation)
	{
		m_HotkeysPressed = 0;
		return;
	}

	m_vFocusItems.swap(m_vNextFocusItems);
	m_vNextFocusItems.clear();
	const unsigned Hotkeys = m_HotkeysPressed;
	m_HotkeysPressed = 0;
	m_FocusMoved = false;

	// Return to the previous item when a popup menu is closed
	if(m_vpLowerFocusItems.size() > m_vPopupMenus.size())
	{
		m_pFocusItem = m_vpLowerFocusItems[m_vPopupMenus.size()];
		m_vpLowerFocusItems.resize(m_vPopupMenus.size());
	}
	else if(m_vpLowerFocusItems.size() < m_vPopupMenus.size())
	{
		m_vpLowerFocusItems.resize(m_vPopupMenus.size(), nullptr);
		std::swap(m_vpLowerFocusItems.back(), m_pFocusItem);
	}

	const CLineInput *pActiveInput = CLineInput::GetActiveInput();
	if(pActiveInput != nullptr && FindFocusItem(pActiveInput) != nullptr)
		m_pFocusItem = pActiveInput;

	const CFocusItem *pRequestedItem = FindFocusItem(m_pRequestedFocusItem);
	m_pRequestedFocusItem = nullptr;
	const CFocusItem *pDefaultItem = m_vPopupMenus.empty() ? FindFocusItem(m_pDefaultFocusItem) : nullptr;
	m_pDefaultFocusItem = nullptr;
	if(m_vFocusItems.empty())
		return;
	const CFocusItem *pNext = nullptr;
	if(m_KeyboardUsed && pRequestedItem != nullptr)
	{
		pNext = pRequestedItem;
	}
	else if(FindFocusItem(m_pFocusItem) == nullptr)
	{
		if((Hotkeys & NAVIGATION_HOTKEYS) != 0 || (m_KeyboardUsed && !m_vPopupMenus.empty()))
		{
			// Start with the item below the mouse
			const vec2 Pointer = m_UpdatedMousePos * vec2(Screen()->w, Screen()->h) / vec2(Graphics()->WindowWidth(), Graphics()->WindowHeight());
			for(const CFocusItem &Item : m_vFocusItems)
			{
				if((Hotkeys & HOTKEY_TAB) == 0 && Item.m_Layer == m_vPopupMenus.size() && Intersection(Item.m_Rect, Item.m_ClipArea).Inside(Pointer))
					pNext = &Item;
			}
			if(pNext == nullptr && pDefaultItem != nullptr)
			{
				m_pFocusItem = pDefaultItem->m_pId;
				pNext = NextFocusItem(Hotkeys);
				if(pNext == nullptr)
					pNext = pDefaultItem;
			}
			if(pNext == nullptr)
				pNext = NextTabStop((Hotkeys & HOTKEY_TAB) != 0 && Input()->ShiftIsPressed() ? -1 : 1);
		}
	}
	else
	{
		pNext = NextFocusItem(Hotkeys);
	}
	if(pNext != nullptr)
		SetFocusItem(*pNext);
}

void CUi::UpdateFocus()
{
	if(!m_KeyboardNavigation)
		return;

	if(m_MouseButtons != 0)
	{
		m_KeyboardUsed = false;
		m_PointerUsed = true;
		if(m_LastMouseButtons == 0)
			m_pFocusItem = nullptr;
	}
	if(!m_KeyboardUsed)
	{
		m_FocusClickButton = -1;
		return;
	}

	// Nothing is below the mouse while the keyboard is used, except for the focused item
	m_MousePos = vec2(-1.0f, -1.0f);
	const CFocusItem *pItem = FocusItem();
	if(pItem == nullptr)
	{
		m_FocusClickButton = -1;
		return;
	}
	m_FocusRect = pItem->m_Rect;
	if(pItem->m_Kind == EFocusKind::INPUT || pItem->m_Kind == EFocusKind::LIST)
		return;
	const CUIRect VisibleRect = Intersection(pItem->m_Rect, pItem->m_ClipArea);
	m_MousePos = VisibleRect.TopLeft() + vec2(VisibleRect.w, VisibleRect.h) / 2.0f;
	if(m_FocusClickButton >= 0 && HotItem() == pItem->m_pId)
	{
		m_MouseButtons |= 1u << m_FocusClickButton;
		m_FocusClickButton = -1;
	}
}

bool CUi::OnFocusInput(const IInput::CEvent &Event)
{
	if(!m_KeyboardNavigation)
		return false;

	switch(Event.m_Key)
	{
	case KEY_MOUSE_WHEEL_UP:
	case KEY_MOUSE_WHEEL_DOWN:
		m_KeyboardUsed = false;
		m_PointerUsed = true;
		return false;
	case KEY_UP:
	case KEY_DOWN:
	case KEY_LEFT:
	case KEY_RIGHT:
	case KEY_PAGEUP:
	case KEY_PAGEDOWN:
	case KEY_HOME:
	case KEY_END:
	case KEY_TAB:
		m_KeyboardUsed = true;
		m_PointerUsed = false;
		return false;
	case KEY_RETURN:
	case KEY_KP_ENTER:
	case KEY_SPACE:
	{
		const std::optional<EFocusKind> Kind = FocusKind();
		if(Kind == EFocusKind::BUTTON || Kind == EFocusKind::ACTIVE_TAB || Kind == EFocusKind::INACTIVE_TAB)
			m_FocusClickButton = Input()->ShiftIsPressed() ? 1 : 0;
		else if(Kind == EFocusKind::VALUE)
			m_FocusClickButton = 1; // opens the input
		else
			return false;
		return true;
	}
	default:
		return false;
	}
}

bool CUi::CanConsumeHotkey(unsigned Hotkey) const
{
	// The navigation keys belong to the focused item
	const std::optional<EFocusKind> Kind = FocusKind();
	return (Hotkey & NAVIGATION_HOTKEYS) == 0 || !Kind.has_value() || Kind == EFocusKind::LIST || Kind == EFocusKind::INPUT;
}

int CUi::ConsumeFocusAdjustment(const void *pId)
{
	if(FocusItem() == nullptr || m_pFocusItem != pId)
		return 0;
	const unsigned Pressed = m_HotkeysPressed & (HOTKEY_LEFT | HOTKEY_RIGHT);
	m_HotkeysPressed &= ~Pressed;
	return Pressed == HOTKEY_LEFT ? -1 : (Pressed == HOTKEY_RIGHT ? 1 : 0);
}

ColorRGBA CUi::HighlightedTextColor() const
{
	return InTerminal() ? ColorRGBA(0.55f, 0.7f, 1.0f) : ColorRGBA(0.4f, 0.4f, 1.0f);
}

ColorRGBA CUi::AccentColor() const
{
	const ColorHSLA Color(g_Config.m_UiColor, true);
	return color_cast<ColorRGBA>(ColorHSLA(Color.h, Color.s < 0.05f ? 0.0f : std::max(Color.s, 0.55f), 0.55f));
}

ColorRGBA CUi::SelectedItemColor(bool Focused) const
{
	const ColorRGBA Accent = AccentColor();
	return ColorRGBA(Accent.r * 0.65f, Accent.g * 0.65f, Accent.b * 0.65f, Focused ? 0.95f : 0.45f);
}

ColorRGBA CUi::HotRowColor() const
{
	return AccentColor().WithAlpha(0.4f);
}

ColorRGBA CUi::TerminalInputColor(bool Active, bool Hot) const
{
	const ColorRGBA Accent = AccentColor();
	if(Active)
		return ColorRGBA(Accent.r * 0.4f, Accent.g * 0.4f, Accent.b * 0.4f, 0.9f);
	return ColorRGBA(0.02f, 0.03f, 0.06f, Hot ? 0.75f : 0.5f);
}

ColorRGBA CUi::TerminalButtonColor(ColorRGBA Color, bool Checked, bool Hot, bool Active) const
{
	const float Max = std::max({Color.r, Color.g, Color.b});
	const float Min = std::min({Color.r, Color.g, Color.b});
	if(Max - Min < 0.15f)
	{
		const ColorRGBA Accent = AccentColor();
		if(Active)
			return ColorRGBA(Accent.r * 0.7f, Accent.g * 0.7f, Accent.b * 0.7f, 0.95f);
		if(Hot)
			return Accent.WithAlpha(0.95f);
		if(Checked)
			return Accent.WithAlpha(0.5f);
		// Black is used for buttons in front of the menu background
		return Max < 0.1f ? TERMINAL_PANEL_COLOR.WithAlpha(0.65f) : ColorRGBA(0.72f, 0.78f, 1.0f, 0.16f);
	}
	const float Brightness = (Active ? 0.45f : (Hot ? 0.65f : 0.5f)) / Max;
	return ColorRGBA(Color.r * Brightness, Color.g * Brightness, Color.b * Brightness, Hot || Active ? 0.95f : 0.6f);
}

void CUi::DrawTerminalButton(const CUIRect *pRect, const char *pText, ColorRGBA Color, bool Checked, bool Hot, bool Active, int Align) const
{
	// Higher buttons have a small space above and below them, which has to consist of whole pixels
	const int SpaceFraction = m_pTerminal->Graphics() == ETerminalGraphics::SEXTANTS ? 3 : 2;
	const float Space = pRect->h >= 3.0f * m_CellSize.y ? m_CellSize.y / SpaceFraction : 0.0f;
	CUIRect Background = *pRect;
	Background.x = CUIRect::SnapWidth(Background.x);
	Background.y = CUIRect::SnapHeight(Background.y);
	Graphics()->DrawRect(Background.x, Background.y + Space, CUIRect::SnapWidth(Background.w), CUIRect::SnapHeight(Background.h) - 2.0f * Space, TerminalButtonColor(Color, Checked, Hot, Active), IGraphics::CORNER_NONE, 0.0f);

	CUIRect Label = *pRect;
	if((Align & TEXTALIGN_MASK_HORIZONTAL) != TEXTALIGN_CENTER)
		pRect->VMargin(m_CellSize.x, &Label);
	DoLabel(&Label, pText, TerminalFontSize(Hot || Active || Checked), Align);
}

void CUi::DrawTerminalFrame(const CUIRect *pRect, ColorRGBA BackgroundColor, ColorRGBA LineColor, const char *pTitle, const char *pInfo) const
{
	pRect->Draw(BackgroundColor, IGraphics::CORNER_NONE, 0.0f);

	const int Columns = round_to_int(pRect->w / m_CellSize.x);
	const int Rows = round_to_int(pRect->h / m_CellSize.y);
	if(Columns < 2 || Rows < 2)
		return;

	const auto &&DrawText = [&](int Column, int Row, const char *pText) {
		TextRender()->Text(pRect->x + Column * m_CellSize.x, pRect->y + Row * m_CellSize.y, TerminalFontSize(false), pText);
	};
	// Normal spaces at the end of a text would not cover the line
	const auto &&Padded = [](const char *pText) { return std::string("\u00A0") + pText + "\u00A0"; };
	std::string Line;
	for(int Column = 0; Column < Columns - 2; Column++)
		Line += "─";
	const ColorRGBA PreviousColor = TextRender()->GetTextColor();
	TextRender()->TextColor(LineColor);
	DrawText(0, 0, ("╭" + Line + "╮").c_str());
	DrawText(0, Rows - 1, ("╰" + Line + "╯").c_str());
	for(int Row = 1; Row < Rows - 1; Row++)
	{
		DrawText(0, Row, "│");
		DrawText(Columns - 1, Row, "│");
	}
	TextRender()->TextColor(PreviousColor);
	CUIRect Title = {pRect->x + 2 * m_CellSize.x, pRect->y, (Columns - 4) * m_CellSize.x, m_CellSize.y};
	if(pInfo != nullptr && pInfo[0] != '\0')
	{
		const std::string Info = Padded(pInfo);
		CUIRect InfoRect;
		Title.VSplitRight(TextRender()->TextWidth(TerminalFontSize(true), Info.c_str()), &Title, &InfoRect);
		DoLabel(&InfoRect, Info.c_str(), TerminalFontSize(true), TEXTALIGN_MR);
	}
	if(pTitle != nullptr && pTitle[0] != '\0')
		DoLabel(&Title, Padded(pTitle).c_str(), TerminalFontSize(true), TEXTALIGN_ML);
}

CUIRect CUi::TerminalPopupRect(const CUIRect &Screen, vec2 Size)
{
	CUIRect Rect;
	Rect.w = CUIRect::SnapWidth(std::min(Size.x, Screen.w));
	Rect.h = CUIRect::SnapHeight(std::min(Size.y, Screen.h));
	Rect.x = Screen.x + CUIRect::SnapWidth((Screen.w - Rect.w) / 2.0f);
	Rect.y = Screen.y + CUIRect::SnapHeight((Screen.h - Rect.h) / 2.0f);
	return Rect;
}

CUIRect CUi::DrawTerminalHints(CUIRect Rect, const std::vector<CTerminalHint> &vHints, int Align) const
{
	const float Space = 2.0f * m_CellSize.x;
	const float FontSize = TerminalFontSize(false);
	const auto &&KeyWidth = [&](const CTerminalHint &Hint) { return TextRender()->TextWidth(FontSize, Hint.m_Key.c_str()) + m_CellSize.x; };
	float Width = 0.0f;
	size_t NumFitting = 0;
	for(; NumFitting < vHints.size(); NumFitting++)
	{
		const CTerminalHint &Hint = vHints[NumFitting];
		const float NewWidth = Width + (NumFitting == 0 ? 0.0f : Space) + KeyWidth(Hint) + TextRender()->TextWidth(FontSize, Hint.m_pText);
		if(NewWidth > Rect.w + 0.1f)
			break;
		Width = NewWidth;
	}
	if((Align & TEXTALIGN_MASK_HORIZONTAL) == TEXTALIGN_RIGHT)
		Rect.VSplitRight(Width, nullptr, &Rect);
	Rect.w = Width;

	const ColorRGBA Accent = AccentColor();
	float x = Rect.x;
	for(size_t Index = 0; Index < NumFitting; Index++)
	{
		// The no-break spaces cover the lines of frames
		const CTerminalHint &Hint = vHints[Index];
		if(Hint.m_Active)
		{
			const CUIRect Background = {x - m_CellSize.x, Rect.y, KeyWidth(Hint) + TextRender()->TextWidth(FontSize, Hint.m_pText) + Space, m_CellSize.y};
			Background.Draw(Accent, IGraphics::CORNER_NONE, 0.0f);
		}
		const float KeyBrightness = Hint.m_Active ? 1.0f : 0.35f;
		TextRender()->TextColor(mix(Accent.r, 1.0f, KeyBrightness), mix(Accent.g, 1.0f, KeyBrightness), mix(Accent.b, 1.0f, KeyBrightness), 1.0f);
		TextRender()->Text(x, Rect.y, TerminalFontSize(true), (Hint.m_Key + "\u00A0").c_str());
		x += KeyWidth(Hint);
		TextRender()->TextColor(Hint.m_TextColor);
		TextRender()->Text(x, Rect.y, FontSize, (std::string(Hint.m_pText) + (Index + 1 < NumFitting ? "\u00A0\u00A0" : "\u00A0")).c_str());
		x += TextRender()->TextWidth(FontSize, Hint.m_pText) + Space;
	}
	TextRender()->TextColor(TextRender()->DefaultTextColor());
	return Rect;
}

void CUi::DrawTerminalMessage(const char *pTitle, const char *pText, ColorRGBA LineColor, const std::vector<CTerminalHint> &vHints)
{
	CTextCursor Cursor;
	Cursor.m_FontSize = 16.0f;
	Cursor.m_LineWidth = std::min(Screen()->w - 60.0f, 700.0f);
	Cursor.m_MaxLines = round_to_int(Screen()->h / 20.0f) - 6;

	CTextCursor MeasureCursor = Cursor;
	MeasureCursor.m_Flags = 0;
	TextRender()->TextEx(&MeasureCursor, pText);
	const vec2 Size = vec2(std::max(MeasureCursor.m_LongestLineWidth, 200.0f) + 40.0f, MeasureCursor.Height() + 40.0f);
	const CUIRect Frame = {CUIRect::SnapWidth((Screen()->w - Size.x) / 2.0f), CUIRect::SnapHeight(std::max((Screen()->h - Size.y) / 3.0f, 20.0f)), Size.x, Size.y};
	DrawTerminalFrame(&Frame, TERMINAL_POPUP_COLOR.WithAlpha(0.9f), LineColor, pTitle, nullptr);
	Cursor.SetPosition(Frame.TopLeft() + vec2(20.0f, 20.0f));
	TextRender()->TextEx(&Cursor, pText);

	if(vHints.empty())
		return;
	CUIRect Line;
	Frame.HSplitBottom(20.0f, nullptr, &Line);
	Line.VMargin(30.0f, &Line);
	Line = DrawTerminalHints(Line, vHints, TEXTALIGN_MR);
	TextRender()->Text(Line.x - 10.0f, Line.y, 16.0f, "\u00A0");
}

bool CUi::MoveSelectorWithArrowKeys(vec2 &Selector, const std::vector<vec2> &vPositions, vec2 EntrySize) const
{
	const auto &&IsPressed = [this](int Key) { return Input()->KeyPress(Key) ? 1.0f : 0.0f; };
	const vec2 Direction(IsPressed(KEY_RIGHT) - IsPressed(KEY_LEFT), IsPressed(KEY_DOWN) - IsPressed(KEY_UP));
	const vec2 *pNearest = nullptr;
	float NearestCost = 0.0f;
	for(const vec2 &Position : vPositions)
	{
		const vec2 Offset = (Position - Selector) / EntrySize;
		const float Distance = dot(Offset, Direction);
		const float SideDistance = absolute(dot(Offset, vec2(Direction.y, Direction.x)));
		const float Cost = Distance + 4.0f * SideDistance;
		if(Distance > 0.01f && SideDistance <= Distance && (pNearest == nullptr || Cost < NearestCost))
		{
			pNearest = &Position;
			NearestCost = Cost;
		}
	}
	if(pNearest != nullptr)
		Selector = *pNearest;
	return pNearest != nullptr;
}

void CUi::DoTerminalLabel(const void *pId, const CUIRect *pWidget, const CUIRect *pLabel, const char *pText)
{
	const bool Hot = CheckActiveItem(pId) || HotItem() == pId;
	if(DoLabel(pLabel, pText, TerminalFontSize(Hot), TEXTALIGN_ML).m_Truncated && Hot)
	{
		str_copy(m_aLabelTooltip, pText);
		DoToolTip(pId, pWidget, m_aLabelTooltip);
	}
}

std::string CUi::TerminalKeyName(const char *pKey) const
{
	static constexpr const char *const KEY_SYMBOLS[][2] = {{"left", "←"}, {"right", "→"}, {"up", "↑"}, {"down", "↓"}, {"minus", "-"}, {"equals", "="}, {"comma", ","}, {"period", "."},
		{"slash", "/"}, {"backslash", "\\"}, {"semicolon", ";"}, {"apostrophe", "'"}, {"leftbracket", "["}, {"rightbracket", "]"}, {"grave", "`"}};
	for(const auto &[pName, pSymbol] : KEY_SYMBOLS)
	{
		if(str_comp(pKey, pName) == 0)
			return pSymbol;
	}
	for(const char *pModifier : {"lalt", "lctrl", "lshift", "lgui"})
	{
		if(str_comp(pKey, pModifier) == 0)
			pKey++;
	}
	std::string Name = pKey;
	if(!Name.empty())
		Name[0] = str_uppercase(Name[0]);
	return Name;
}

void CUi::DrawTerminalLine(const CUIRect *pRect, float Progress) const
{
	const int Columns = std::max(round_to_int(pRect->w / m_CellSize.x), 1);
	const int ProgressColumns = round_to_int(Progress * Columns);
	std::string Line;
	for(int Column = 0; Column < Columns; Column++)
		Line += Column < ProgressColumns ? "━" : "─";
	SLabelProperties Props;
	Props.m_EnableWidthCheck = false;
	Props.m_vColorSplits.emplace_back(0, ProgressColumns * str_length("━"), AccentColor());
	Props.m_vColorSplits.emplace_back(ProgressColumns * str_length("━"), -1, ColorRGBA(1.0f, 1.0f, 1.0f, 0.2f));
	DoLabel(pRect, Line.c_str(), TerminalFontSize(false), TEXTALIGN_ML, Props);
}

void CUi::DrawTerminalSlider(const CUIRect *pRect, float Position, bool Hot) const
{
	const int Columns = std::max(round_to_int(pRect->w / m_CellSize.x), 1);
	const int Handle = round_to_int(std::clamp(Position, 0.0f, 1.0f) * (Columns - 1));
	std::string Line;
	for(int Column = 0; Column < Columns; Column++)
		Line += Column < Handle ? "━" : (Column == Handle ? "●" : "─");

	const int CharacterSize = str_length("━");
	const ColorRGBA Accent = AccentColor();
	SLabelProperties Props;
	Props.m_EnableWidthCheck = false;
	Props.m_vColorSplits.emplace_back(0, Handle * CharacterSize, Hot ? Accent : Accent.WithAlpha(0.8f));
	Props.m_vColorSplits.emplace_back(Handle * CharacterSize, CharacterSize, Hot ? ColorRGBA(1.0f, 1.0f, 1.0f, 1.0f) : ColorRGBA(0.85f, 0.87f, 0.95f, 1.0f));
	Props.m_vColorSplits.emplace_back((Handle + 1) * CharacterSize, -1, ColorRGBA(1.0f, 1.0f, 1.0f, 0.3f));
	DoLabel(pRect, Line.c_str(), TerminalFontSize(false), TEXTALIGN_ML, Props);
}

bool CUi::DoTerminalScrollbarOption(const void *pId, int *pOption, const CUIRect *pRect, const char *pStr, int Min, int Max, const IScrollbarScale *pScale, unsigned Flags, const char *pSuffix)
{
	const bool Infinite = (Flags & SCROLLBAR_OPTION_INFINITE) != 0;
	const auto &&UpdateDelayed = [&]() { return (Flags & SCROLLBAR_OPTION_DELAYUPDATE) != 0 && m_pLastActiveScrollbar == pId && CheckActiveItem(pId); };

	// Infinity is saved as zero and comes after the maximum
	const int ScaleMax = Infinite ? Max + 1 : Max;
	int Value = UpdateDelayed() ? m_ScrollbarValue : *pOption;
	if(Infinite && Value == 0)
		Value = ScaleMax;

	CUIRect Label, ScrollBar, ValueLabel;
	if((Flags & SCROLLBAR_OPTION_MULTILINE) != 0)
	{
		pRect->HSplitTop(20.0f, &Label, &ScrollBar);
		Label.VSplitRight(80.0f, &Label, &ValueLabel);
	}
	else
	{
		pRect->VSplitMid(&Label, &ScrollBar, 10.0f);
		ScrollBar.VSplitRight(80.0f, &ScrollBar, &ValueLabel);
	}

	const bool Hot = CheckActiveItem(pId) || HotItem() == pId;
	if(Hot)
		pRect->Draw(HotRowColor(), IGraphics::CORNER_NONE, 0.0f);
	char aValue[64];
	if(Infinite && Value == ScaleMax)
		str_copy(aValue, "∞");
	else
		str_format(aValue, sizeof(aValue), "%i%s", Value, pSuffix);
	DoTerminalLabel(pId, pRect, &Label, pStr);
	DoLabel(&ValueLabel, aValue, Hot ? 20.0f : 16.0f, TEXTALIGN_MR);

	const int Adjustment = ConsumeFocusAdjustment(pId);
	const int ClampedValue = std::clamp(Value, Min, ScaleMax);
	const int ScrolledValue = pScale->ToAbsolute(DoScrollbarH(pId, &ScrollBar, pScale->ToRelative(ClampedValue, Min, ScaleMax)), Min, ScaleMax);
	if(Adjustment != 0)
		Value = std::clamp(Value + Adjustment * (Input()->ShiftIsPressed() ? 1 : std::max((Max - Min) / 40, 1)), Min, ScaleMax);
	else if(ScrolledValue != ClampedValue || (Flags & SCROLLBAR_OPTION_NOCLAMPVALUE) == 0)
		Value = ScrolledValue;
	if(Infinite && Value == ScaleMax)
		Value = 0;

	if(UpdateDelayed())
	{
		m_ScrollbarValue = Value;
		return false;
	}
	if(*pOption == Value)
		return false;
	*pOption = Value;
	return true;
}
