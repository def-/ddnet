#include "text_terminal.h"

#include <base/dbg.h>
#include <base/math.h>
#include <base/str.h>

#include <engine/client/terminal/terminal_cells.h>
#include <engine/client/terminal/unicode_width.h>
#include <engine/font_icons.h>
#include <engine/graphics.h>
#include <engine/terminal.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

class CIconCharacter
{
public:
	const char *m_pIcon;
	char32_t m_Character;
};

// Characters which look similar to the icons and are part of most monospaced fonts
static const CIconCharacter ICON_CHARACTERS[] = {
	{FontIcon::ARROW_ROTATE_LEFT, U'↺'},
	{FontIcon::ARROW_ROTATE_RIGHT, U'↻'},
	{FontIcon::ARROW_UP_RIGHT_FROM_SQUARE, U'↗'},
	{FontIcon::ARROWS_LEFT_RIGHT, U'↔'},
	{FontIcon::ARROWS_ROTATE, U'↻'},
	{FontIcon::ARROWS_UP_DOWN, U'↕'},
	{FontIcon::BACKWARD, U'«'},
	{FontIcon::BACKWARD_FAST, U'⇤'},
	{FontIcon::BACKWARD_STEP, U'‹'},
	{FontIcon::BAN, U'⊘'},
	{FontIcon::BOOKMARK, U'◆'},
	{FontIcon::BORDER_ALL, U'⊞'},
	{FontIcon::BRUSH, U'✎'},
	{FontIcon::CAMERA, U'◉'},
	{FontIcon::CHEVRON_DOWN, U'▾'},
	{FontIcon::CHEVRON_LEFT, U'◂'},
	{FontIcon::CHEVRON_RIGHT, U'▸'},
	{FontIcon::CHEVRON_UP, U'▴'},
	{FontIcon::CIRCLE, U'●'},
	{FontIcon::CIRCLE_CHEVRON_DOWN, U'▾'},
	{FontIcon::CIRCLE_PLAY, U'▸'},
	{FontIcon::CLAPPERBOARD, U'▸'},
	{FontIcon::COMMENT, U'“'},
	{FontIcon::COMMENT_SLASH, U'⊘'},
	{FontIcon::DICE_FIVE, U'⚄'},
	{FontIcon::DICE_FOUR, U'⚃'},
	{FontIcon::DICE_ONE, U'⚀'},
	{FontIcon::DICE_SIX, U'⚅'},
	{FontIcon::DICE_THREE, U'⚂'},
	{FontIcon::DICE_TWO, U'⚁'},
	{FontIcon::EARTH_AMERICAS, U'◍'},
	{FontIcon::ELLIPSIS, U'…'},
	{FontIcon::EYE, U'◉'},
	{FontIcon::EYE_DROPPER, U'✎'},
	{FontIcon::EYE_SLASH, U'○'},
	{FontIcon::FILE, U'•'},
	{FontIcon::FILM, U'•'},
	{FontIcon::FLAG_CHECKERED, U'⚑'},
	{FontIcon::FOLDER, U'▸'},
	{FontIcon::FOLDER_OPEN, U'▾'},
	{FontIcon::FOLDER_TREE, U'▾'},
	{FontIcon::FORWARD, U'»'},
	{FontIcon::FORWARD_FAST, U'⇥'},
	{FontIcon::FORWARD_STEP, U'›'},
	{FontIcon::GEAR, U'⚙'},
	{FontIcon::HEART, U'♥'},
	{FontIcon::HEART_CRACK, U'♡'},
	{FontIcon::HOUSE, U'⌂'},
	{FontIcon::IMAGE, U'▣'},
	{FontIcon::INFO, U'i'},
	{FontIcon::KEY, U'¤'},
	{FontIcon::LAYER_GROUP, U'≡'},
	{FontIcon::LIST_UL, U'≡'},
	{FontIcon::LOCK, U'¤'},
	{FontIcon::MAGNIFYING_GLASS, U'/'},
	{FontIcon::MAP, U'▦'},
	{FontIcon::MUSIC, U'♫'},
	{FontIcon::NETWORK_WIRED, U'⌁'},
	{FontIcon::NEWSPAPER, U'≡'},
	{FontIcon::PAUSE, U'║'},
	{FontIcon::PEN_TO_SQUARE, U'✎'},
	{FontIcon::PENCIL, U'✎'},
	{FontIcon::PLAY, U'▸'},
	{FontIcon::POWER_OFF, U'×'},
	{FontIcon::REDO, U'↷'},
	{FontIcon::RIGHT_FROM_BRACKET, U'['},
	{FontIcon::RIGHT_TO_BRACKET, U']'},
	{FontIcon::SLASH, U'/'},
	{FontIcon::SORT_DOWN, U'▾'},
	{FontIcon::SORT_UP, U'▴'},
	{FontIcon::SQUARE_MINUS, U'⊟'},
	{FontIcon::SQUARE_PLUS, U'⊞'},
	{FontIcon::STAR, U'★'},
	{FontIcon::STOP, U'■'},
	{FontIcon::TERMINAL, U'>'},
	{FontIcon::TRASH, U'×'},
	{FontIcon::TRIANGLE_EXCLAMATION, U'▲'},
	{FontIcon::UNDO, U'↶'},
	{FontIcon::USER, U'☻'},
	{FontIcon::VIDEO, U'●'},
	{FontIcon::XMARK, U'×'},
};

class CTerminalTextRender : public IEngineTextRender
{
	class CSelection
	{
	public:
		int m_Row;
		int m_ColumnBegin;
		int m_ColumnEnd;
	};

	class CContainer
	{
	public:
		bool m_Used = false;
		STextContainerIndex m_PixelContainer;
		vec2 m_Position = vec2(0.0f, 0.0f);
		int m_FontRows = 1;
		// Relative to the position of the container
		std::vector<IGraphics::CTextCell> m_vCells;
		std::vector<CSelection> m_vSelections;
		STextBoundingBox m_BoundingBox = {0.0f, 0.0f, 0.0f, 0.0f};
		vec2 m_CellSize = vec2(1.0f, 1.0f); // when the bounding box was calculated
	};

	ITerminal *m_pTerminal;
	std::unique_ptr<IEngineTextRender> m_pPixelTextRender;
	IGraphics *m_pGraphics = nullptr;
	IGraphics *Graphics() const { return m_pGraphics; }

	unsigned m_RenderFlags = 0;
	ColorRGBA m_Color = DefaultTextColor();
	ColorRGBA m_OutlineColor = DefaultTextOutlineColor();
	ColorRGBA m_SelectionColor = DefaultTextSelectionColor();

	std::vector<CContainer> m_vContainers;
	std::vector<int> m_vFreeContainers;
	CContainer m_TemporaryContainer;
	std::vector<int> m_vCellGlyphs;
	std::vector<IGraphics::CTextCell> m_vRenderCells;

	vec2 CellSize() const { return Graphics()->GetScreen().Size() / vec2(m_pTerminal->Columns(), m_pTerminal->Rows()); }

	int FontRows(float FontSize) const { return std::max(round_to_int(FontSize / CellSize().y), 1); }

	bool UsesPixels(float FontSize) const
	{
		if(m_pTerminal->IsOffscreen())
			return true;
		const int Rows = FontRows(FontSize);
		switch(m_pTerminal->Graphics())
		{
		case ETerminalGraphics::IMAGES:
			return Rows >= 2;
		case ETerminalGraphics::SEXTANTS:
		case ETerminalGraphics::OCTANTS:
			return Rows >= 4;
		default:
			return Rows >= 5;
		}
	}

	CContainer &Container(const STextContainerIndex &Index)
	{
		dbg_assert(Index.Valid(), "Text container index was invalid.");
		return m_vContainers[Index.m_Index];
	}

	static char32_t DisplayedCharacter(int Character)
	{
		if(Character < ' ')
			return U' ';
		if(Character >= 0xE000 && Character <= 0xF8FF)
		{
			for(const CIconCharacter &Icon : ICON_CHARACTERS)
			{
				const char *pIcon = Icon.m_pIcon;
				if(str_utf8_decode(&pIcon) == Character)
					return Icon.m_Character;
			}
		}
		return Character;
	}

	static ColorRGBA SplitColor(const CTextCursor *pCursor, size_t &Split, int CharIndex, const ColorRGBA &DefaultColor)
	{
		while(Split < pCursor->m_vColorSplits.size() && pCursor->m_vColorSplits[Split].m_Length != -1 && CharIndex >= pCursor->m_vColorSplits[Split].m_CharIndex + pCursor->m_vColorSplits[Split].m_Length)
			Split++;
		if(Split < pCursor->m_vColorSplits.size() && CharIndex >= pCursor->m_vColorSplits[Split].m_CharIndex)
			return pCursor->m_vColorSplits[Split].m_Color;
		return DefaultColor;
	}

	// The container is optional
	void Layout(CContainer *pContainer, CTextCursor *pCursor, const char *pText, int Length)
	{
		const vec2 CellSize = this->CellSize();
		const int FontRows = this->FontRows(pCursor->m_FontSize);
		const int LineRows = FontRows + round_to_int(pCursor->m_LineSpacing / CellSize.y);
		pCursor->m_AlignedFontSize = FontRows * CellSize.y;
		pCursor->m_AlignedLineSpacing = (LineRows - FontRows) * CellSize.y;
		pCursor->m_MaxCharacterHeight = std::max(pCursor->m_MaxCharacterHeight, pCursor->m_AlignedFontSize);
		if((pCursor->m_Flags & TEXTFLAG_RENDER) == 0)
			pContainer = nullptr;

		const char *pEnd = pText + (Length < 0 ? str_length(pText) : std::min(Length, str_length(pText)));
		const bool Limited = pCursor->m_LineWidth > 0.0f;
		const bool StopAtEnd = Limited && (pCursor->m_Flags & TEXTFLAG_STOP_AT_END) != 0;
		const bool Ellipsis = Limited && !StopAtEnd && (pCursor->m_Flags & TEXTFLAG_ELLIPSIS_AT_END) != 0;
		const bool Wrap = Limited && !StopAtEnd && !Ellipsis;
		const bool HasSelectionMode = pCursor->m_CalculateSelectionMode != TEXT_CURSOR_SELECTION_MODE_NONE;
		const bool HasCursorMode = pCursor->m_CursorMode != TEXT_CURSOR_CURSOR_MODE_NONE;

		// Columns and rows are relative to the cursor
		const int LineBegin = round_to_int((pCursor->m_StartX - pCursor->m_X) / CellSize.x);
		const int LineEnd = Limited ? LineBegin + std::max((int)(pCursor->m_LineWidth / CellSize.x + 0.05f), 1) : std::numeric_limits<int>::max();
		int Column = 0;
		int Row = 0;
		int NumPendingSpaces = 0;
		int LongestLine = 0;
		ivec2 ContainerOffset(0, 0);
		if(pContainer != nullptr)
		{
			ContainerOffset.x = round_to_int((pCursor->m_X - pContainer->m_Position.x) / CellSize.x);
			ContainerOffset.y = round_to_int((pCursor->m_Y - pContainer->m_Position.y) / CellSize.y);
		}

		int PressGlyph = -1;
		int ReleaseGlyph = -1;
		ivec2 CursorPosition(-1, -1);
		m_vCellGlyphs.clear();
		const size_t FirstCell = pContainer != nullptr ? pContainer->m_vCells.size() : 0;

		const auto &&StartNewLine = [&]() {
			if(pCursor->m_MaxLines > 0 && pCursor->m_LineCount >= pCursor->m_MaxLines)
				return false;
			LongestLine = std::max(LongestLine, std::min(Column, LineEnd) - LineBegin);
			pCursor->m_LineCount++;
			Column = LineBegin;
			Row += LineRows;
			NumPendingSpaces = 0;
			return true;
		};

		const auto &&FindGlyph = [&](const vec2 &Position, int &Glyph, int Width) {
			const float Top = pCursor->m_Y + Row * CellSize.y;
			const float Bottom = Top + LineRows * CellSize.y;
			// A cell belongs to the position in front of it, also if the mouse position is only known per cell
			const float Middle = pCursor->m_X + (Column + Width * 0.6f) * CellSize.x;
			if(Glyph < 0 && (Position.y < Top || (Position.y < Bottom && Position.x < Middle)))
				Glyph = pCursor->m_GlyphCount;
		};

		size_t Split = 0;
		const auto &&AddCharacter = [&](int Character, int CharIndex) {
			const char32_t Displayed = DisplayedCharacter(Character);
			const int Width = UnicodeWidth(Displayed);
			if(HasSelectionMode || HasCursorMode)
			{
				FindGlyph(pCursor->m_PressMouse, PressGlyph, Width);
				FindGlyph(pCursor->m_ReleaseMouse, ReleaseGlyph, Width);
			}
			if(HasCursorMode)
			{
				if(pCursor->m_CursorMode == TEXT_CURSOR_CURSOR_MODE_CALCULATE ? (ReleaseGlyph == pCursor->m_GlyphCount) : (pCursor->m_CursorCharacter == pCursor->m_GlyphCount))
					CursorPosition = ivec2(Column, Row);
			}

			const ColorRGBA Color = SplitColor(pCursor, Split, CharIndex, m_Color);
			if(pContainer == nullptr || Color.a == 0.0f)
			{
				NumPendingSpaces = 0;
			}
			else if(Width == 0)
			{
				if(UnicodeIsCombining(Character) && pContainer->m_vCells.size() > FirstCell && NumPendingSpaces == 0)
				{
					IGraphics::CTextCell &Cell = pContainer->m_vCells.back();
					if(Cell.m_aCombining[0] == 0)
						Cell.m_aCombining[0] = Character;
					else if(Cell.m_aCombining[1] == 0)
						Cell.m_aCombining[1] = Character;
				}
			}
			else if(Displayed == U' ' && !HasSelectionMode)
			{
				NumPendingSpaces++;
			}
			else
			{
				IGraphics::CTextCell Cell;
				Cell.m_Row = ContainerOffset.y + Row;
				Cell.m_Color = Color;
				Cell.m_Attributes = pCursor->m_FontSize >= CellSize.y * 0.99f ? TerminalAttribute::BOLD : 0;
				const auto &&AddCell = [&](int CellColumn) {
					Cell.m_Column = ContainerOffset.x + CellColumn;
					pContainer->m_vCells.push_back(Cell);
					m_vCellGlyphs.push_back(pCursor->m_GlyphCount);
				};
				for(; NumPendingSpaces > 0; NumPendingSpaces--)
					AddCell(Column - NumPendingSpaces);
				Cell.m_Char = Displayed;
				if(Width == 2)
					Cell.m_Attributes |= TerminalAttribute::WIDE_HEAD;
				AddCell(Column);
				if(Width == 2)
				{
					Cell.m_Attributes ^= TerminalAttribute::WIDE_HEAD | TerminalAttribute::WIDE_TAIL;
					AddCell(Column + 1);
				}
			}
			Column += Width;
			pCursor->m_GlyphCount++;
		};

		const auto &&IsSeparator = [](int Character) { return Character == ' ' || Character == '\t' || Character == '\n'; };
		const auto &&CharacterWidth = [](int Character) { return UnicodeWidth(DisplayedCharacter(Character)); };
		const auto &&FitsInLine = [&](const char *pLine) {
			int Width = Column;
			while(pLine < pEnd && Width <= LineEnd)
			{
				const int Character = str_utf8_decode(&pLine);
				if(Character == '\n' && (pCursor->m_Flags & TEXTFLAG_DISALLOW_NEWLINE) == 0)
					break;
				Width += CharacterWidth(Character);
			}
			return Width <= LineEnd;
		};

		const char *pCurrent = pText;
		bool LineFits = !Ellipsis || FitsInLine(pCurrent);
		while(pCurrent < pEnd)
		{
			const char *pBatchEnd = pEnd;
			bool NewLine = false;
			if(Wrap)
			{
				const int Available = std::max(LineEnd - Column, 0);
				int WordWidth = 0;
				int NumFitting = 0;
				const char *pWordEnd = pCurrent;
				const char *pFittingEnd = pCurrent;
				while(pWordEnd < pEnd)
				{
					const int Character = str_utf8_decode(&pWordEnd);
					if(IsSeparator(Character))
						break;
					WordWidth += CharacterWidth(Character);
					if(WordWidth <= Available)
					{
						pFittingEnd = pWordEnd;
						NumFitting++;
					}
				}
				if(WordWidth <= Available)
				{
					pBatchEnd = pWordEnd;
				}
				else
				{
					NewLine = true;
					// Words are only cut if they are too long for a whole line
					pBatchEnd = WordWidth > LineEnd - LineBegin && (NumFitting > 3 || Column == LineBegin) ? pFittingEnd : pCurrent;
					if(pBatchEnd == pCurrent && Column == LineBegin)
						str_utf8_decode(&pBatchEnd);
				}
			}

			while(pCurrent < pBatchEnd)
			{
				const char *pNext = pCurrent;
				const int Character = str_utf8_decode(&pNext);
				if(Character == '\n' && (pCursor->m_Flags & TEXTFLAG_DISALLOW_NEWLINE) == 0)
				{
					if(!StartNewLine())
					{
						pCursor->m_Truncated = true;
						pCurrent = pEnd;
						break;
					}
					// Line breaks are part of the offsets of selections
					pCursor->m_GlyphCount++;
					pCursor->m_CharCount += pNext - pCurrent;
					pCurrent = pNext;
					LineFits = !Ellipsis || FitsInLine(pCurrent);
					continue;
				}
				const int Width = CharacterWidth(Character);
				if((StopAtEnd && Column + Width > LineEnd) || (!LineFits && Column + Width + 1 > LineEnd))
				{
					if(!LineFits)
						AddCharacter(0x2026, pCursor->m_CharCount);
					pCursor->m_Truncated = true;
					pCurrent = pEnd;
					break;
				}
				AddCharacter(Character, pCursor->m_CharCount);
				pCursor->m_CharCount += pNext - pCurrent;
				pCurrent = pNext;
			}

			if(NewLine && !StartNewLine())
			{
				pCursor->m_Truncated = true;
				break;
			}
		}
		LongestLine = std::max(LongestLine, std::min(Column, LineEnd) - LineBegin);

		if(HasSelectionMode || HasCursorMode)
		{
			if(PressGlyph < 0)
				PressGlyph = pCursor->m_GlyphCount;
			if(ReleaseGlyph < 0)
				ReleaseGlyph = pCursor->m_GlyphCount;
		}
		if(HasCursorMode)
		{
			if(pCursor->m_CursorMode == TEXT_CURSOR_CURSOR_MODE_CALCULATE)
				pCursor->m_CursorCharacter = ReleaseGlyph;
			if(pCursor->m_CursorCharacter == pCursor->m_GlyphCount)
				CursorPosition = ivec2(Column, Row);
			if(CursorPosition.y >= 0)
				pCursor->m_CursorRenderedPosition = vec2(pCursor->m_X + CursorPosition.x * CellSize.x, pCursor->m_Y + CursorPosition.y * CellSize.y);
		}
		if(pCursor->m_CalculateSelectionMode == TEXT_CURSOR_SELECTION_MODE_CALCULATE)
		{
			const bool HasSelection = pContainer != nullptr && PressGlyph != ReleaseGlyph;
			pCursor->m_SelectionStart = HasSelection ? PressGlyph : -1;
			pCursor->m_SelectionEnd = HasSelection ? ReleaseGlyph : -1;
		}
		if(pContainer != nullptr && HasSelectionMode)
			AddSelection(*pContainer, FirstCell, pCursor->m_SelectionStart, pCursor->m_SelectionEnd);
		if(pContainer != nullptr && CursorPosition.y >= 0)
			AddCursor(*pContainer, FirstCell, ContainerOffset + CursorPosition);

		pCursor->m_LongestLineWidth = std::max(pCursor->m_LongestLineWidth, LongestLine * CellSize.x);
		pCursor->m_X += Column * CellSize.x;
		pCursor->m_Y += Row * CellSize.y;
		if(pContainer != nullptr)
		{
			pContainer->m_BoundingBox = pCursor->BoundingBox();
			pContainer->m_CellSize = CellSize;
		}
	}

	void AddSelection(CContainer &Container, size_t FirstCell, int Start, int End) const
	{
		if(Start > End)
			std::swap(Start, End);
		for(size_t i = FirstCell; i < Container.m_vCells.size(); i++)
		{
			const int Glyph = m_vCellGlyphs[i - FirstCell];
			if(Glyph < Start || Glyph >= End)
				continue;
			IGraphics::CTextCell &Cell = Container.m_vCells[i];
			Cell.m_Color = ColorRGBA(0.0f, 0.0f, 0.0f, 1.0f);
			if(!Container.m_vSelections.empty() && Container.m_vSelections.back().m_Row == Cell.m_Row && Container.m_vSelections.back().m_ColumnEnd == Cell.m_Column)
				Container.m_vSelections.back().m_ColumnEnd++;
			else
				Container.m_vSelections.push_back({Cell.m_Row, Cell.m_Column, Cell.m_Column + 1});
		}
	}

	static void AddCursor(CContainer &Container, size_t FirstCell, ivec2 Position)
	{
		for(size_t i = FirstCell; i < Container.m_vCells.size(); i++)
		{
			IGraphics::CTextCell &Cell = Container.m_vCells[i];
			if(Cell.m_Column == Position.x && Cell.m_Row == Position.y)
			{
				Cell.m_Attributes |= TerminalAttribute::CURSOR;
				return;
			}
		}
		IGraphics::CTextCell Cell;
		Cell.m_Column = Position.x;
		Cell.m_Row = Position.y;
		Cell.m_Attributes = TerminalAttribute::CURSOR;
		Container.m_vCells.push_back(Cell);
	}

	void Render(const CContainer &Container, const ColorRGBA &TextColor, vec2 Offset)
	{
		const CScreenRect Screen = Graphics()->GetScreen();
		const vec2 CellSize = this->CellSize();
		const vec2 Position = (Container.m_Position + Offset - Screen.m_TopLeft) / CellSize;
		const int Column = round_to_int(Position.x);
		const int Row = std::floor(Position.y + Container.m_FontRows / 2.0f + 0.001f);

		if(!Container.m_vSelections.empty())
		{
			Graphics()->TextureClear();
			Graphics()->QuadsBegin();
			Graphics()->SetColor(m_SelectionColor.WithAlpha(std::max(m_SelectionColor.a, 0.8f)));
			for(const CSelection &Selection : Container.m_vSelections)
			{
				const vec2 TopLeft = Screen.m_TopLeft + vec2(Column + Selection.m_ColumnBegin, Row + Selection.m_Row) * CellSize;
				const IGraphics::CQuadItem Quad(TopLeft.x, TopLeft.y, (Selection.m_ColumnEnd - Selection.m_ColumnBegin) * CellSize.x, CellSize.y);
				Graphics()->QuadsDrawTL(&Quad, 1);
			}
			Graphics()->QuadsEnd();
			Graphics()->SetColor(1.0f, 1.0f, 1.0f, 1.0f);
		}

		m_vRenderCells = Container.m_vCells;
		for(IGraphics::CTextCell &Cell : m_vRenderCells)
		{
			Cell.m_Column += Column;
			Cell.m_Row += Row;
			Cell.m_Color = Cell.m_Color.Multiply(TextColor);
		}
		Graphics()->RenderTextCells(m_vRenderCells.data(), m_vRenderCells.size());
	}

public:
	CTerminalTextRender(ITerminal *pTerminal, std::unique_ptr<IEngineTextRender> &&pPixelTextRender) :
		m_pTerminal(pTerminal), m_pPixelTextRender(std::move(pPixelTextRender)) {}

	void Init() override
	{
		m_pGraphics = Kernel()->RequestInterface<IGraphics>();
		Kernel()->ReregisterInterface(m_pPixelTextRender.get());
		m_pPixelTextRender->Init();
	}

	void Shutdown() override
	{
		m_vContainers.clear();
		m_vFreeContainers.clear();
		m_pPixelTextRender->Shutdown();
	}

	bool LoadFonts() override { return m_pPixelTextRender->LoadFonts(); }
	void SetFontPreset(EFontPreset FontPreset) override { m_pPixelTextRender->SetFontPreset(FontPreset); }
	void SetFontLanguageVariant(const char *pLanguageFile) override { m_pPixelTextRender->SetFontLanguageVariant(pLanguageFile); }

	void SetRenderFlags(unsigned Flags) override
	{
		m_RenderFlags = Flags;
		m_pPixelTextRender->SetRenderFlags(Flags);
	}
	unsigned GetRenderFlags() const override { return m_RenderFlags; }

	void TextEx(CTextCursor *pCursor, const char *pText, int Length = -1) override
	{
		if(UsesPixels(pCursor->m_FontSize))
		{
			m_pPixelTextRender->TextEx(pCursor, pText, Length);
			return;
		}
		m_TemporaryContainer.m_vCells.clear();
		m_TemporaryContainer.m_vSelections.clear();
		m_TemporaryContainer.m_Position = vec2(pCursor->m_X, pCursor->m_Y);
		m_TemporaryContainer.m_FontRows = FontRows(pCursor->m_FontSize);
		Layout(&m_TemporaryContainer, pCursor, pText, Length);
		if(!m_TemporaryContainer.m_vCells.empty())
			Render(m_TemporaryContainer, DefaultTextColor(), vec2(0.0f, 0.0f));
	}

	bool CreateTextContainer(STextContainerIndex &TextContainerIndex, CTextCursor *pCursor, const char *pText, int Length = -1) override
	{
		dbg_assert(!TextContainerIndex.Valid(), "Text container index was not cleared.");

		CContainer NewContainer;
		NewContainer.m_Used = true;
		NewContainer.m_Position = vec2(pCursor->m_X, pCursor->m_Y);
		NewContainer.m_FontRows = FontRows(pCursor->m_FontSize);
		if(UsesPixels(pCursor->m_FontSize))
		{
			if(!m_pPixelTextRender->CreateTextContainer(NewContainer.m_PixelContainer, pCursor, pText, Length))
				return false;
		}
		else
		{
			Layout(&NewContainer, pCursor, pText, Length);
			if(NewContainer.m_vCells.empty() && (pCursor->m_Flags & TEXTFLAG_RENDER) != 0)
				return false;
		}

		if(m_vFreeContainers.empty())
		{
			TextContainerIndex.m_Index = m_vContainers.size();
			m_vContainers.push_back(std::move(NewContainer));
		}
		else
		{
			TextContainerIndex.m_Index = m_vFreeContainers.back();
			m_vFreeContainers.pop_back();
			m_vContainers[TextContainerIndex.m_Index] = std::move(NewContainer);
		}
		return true;
	}

	void AppendTextContainer(STextContainerIndex TextContainerIndex, CTextCursor *pCursor, const char *pText, int Length = -1) override
	{
		CContainer &TextContainer = Container(TextContainerIndex);
		if(TextContainer.m_PixelContainer.Valid())
			m_pPixelTextRender->AppendTextContainer(TextContainer.m_PixelContainer, pCursor, pText, Length);
		else
			Layout(&TextContainer, pCursor, pText, Length);
	}

	bool CreateOrAppendTextContainer(STextContainerIndex &TextContainerIndex, CTextCursor *pCursor, const char *pText, int Length = -1) override
	{
		if(!TextContainerIndex.Valid())
			return CreateTextContainer(TextContainerIndex, pCursor, pText, Length);
		AppendTextContainer(TextContainerIndex, pCursor, pText, Length);
		return true;
	}

	void RecreateTextContainer(STextContainerIndex &TextContainerIndex, CTextCursor *pCursor, const char *pText, int Length = -1) override
	{
		DeleteTextContainer(TextContainerIndex);
		CreateTextContainer(TextContainerIndex, pCursor, pText, Length);
	}

	void RecreateTextContainerSoft(STextContainerIndex &TextContainerIndex, CTextCursor *pCursor, const char *pText, int Length = -1) override
	{
		CContainer &TextContainer = Container(TextContainerIndex);
		if(TextContainer.m_PixelContainer.Valid())
		{
			m_pPixelTextRender->RecreateTextContainerSoft(TextContainer.m_PixelContainer, pCursor, pText, Length);
			return;
		}
		TextContainer.m_vCells.clear();
		TextContainer.m_vSelections.clear();
		Layout(&TextContainer, pCursor, pText, Length);
	}

	void DeleteTextContainer(STextContainerIndex &TextContainerIndex) override
	{
		if(!TextContainerIndex.Valid())
			return;
		CContainer &TextContainer = Container(TextContainerIndex);
		m_pPixelTextRender->DeleteTextContainer(TextContainer.m_PixelContainer);
		TextContainer = CContainer();
		m_vFreeContainers.push_back(TextContainerIndex.m_Index);
		TextContainerIndex.Reset();
	}

	void UploadTextContainer(STextContainerIndex TextContainerIndex) override
	{
		const CContainer &TextContainer = Container(TextContainerIndex);
		if(TextContainer.m_PixelContainer.Valid())
			m_pPixelTextRender->UploadTextContainer(TextContainer.m_PixelContainer);
	}

	void RenderTextContainer(STextContainerIndex TextContainerIndex, const ColorRGBA &TextColor, const ColorRGBA &TextOutlineColor) override
	{
		const CContainer &TextContainer = Container(TextContainerIndex);
		if(TextContainer.m_PixelContainer.Valid())
			m_pPixelTextRender->RenderTextContainer(TextContainer.m_PixelContainer, TextColor, TextOutlineColor);
		else
			Render(TextContainer, TextColor, vec2(0.0f, 0.0f));
	}

	void RenderTextContainer(STextContainerIndex TextContainerIndex, const ColorRGBA &TextColor, const ColorRGBA &TextOutlineColor, float X, float Y) override
	{
		CContainer &TextContainer = Container(TextContainerIndex);
		if(TextContainer.m_PixelContainer.Valid())
		{
			m_pPixelTextRender->RenderTextContainer(TextContainer.m_PixelContainer, TextColor, TextOutlineColor, X, Y);
			return;
		}
		TextContainer.m_BoundingBox.m_X = X;
		TextContainer.m_BoundingBox.m_Y = Y;
		Render(TextContainer, TextColor, vec2(X, Y));
	}

	STextBoundingBox GetBoundingBoxTextContainer(STextContainerIndex TextContainerIndex) override
	{
		const CContainer &TextContainer = Container(TextContainerIndex);
		if(TextContainer.m_PixelContainer.Valid())
			return m_pPixelTextRender->GetBoundingBoxTextContainer(TextContainer.m_PixelContainer);
		// The characters always have the same size on the screen, so the size depends on the current mapping
		STextBoundingBox BoundingBox = TextContainer.m_BoundingBox;
		BoundingBox.m_W *= CellSize().x / TextContainer.m_CellSize.x;
		BoundingBox.m_H *= CellSize().y / TextContainer.m_CellSize.y;
		return BoundingBox;
	}

	void UploadEntityLayerText(const CImageInfo &TextImage, int TexSubWidth, int TexSubHeight, const char *pText, int Length, float x, float y, int FontSize) override
	{
		m_pPixelTextRender->UploadEntityLayerText(TextImage, TexSubWidth, TexSubHeight, pText, Length, x, y, FontSize);
	}
	int AdjustFontSize(const char *pText, int TextLength, int MaxSize, int MaxWidth) const override { return m_pPixelTextRender->AdjustFontSize(pText, TextLength, MaxSize, MaxWidth); }
	float GetGlyphOffsetX(int FontSize, char TextCharacter) const override { return m_pPixelTextRender->GetGlyphOffsetX(FontSize, TextCharacter); }
	int CalculateTextWidth(const char *pText, int TextLength, int FontWidth, int FontSize) const override { return m_pPixelTextRender->CalculateTextWidth(pText, TextLength, FontWidth, FontSize); }

	void TextColor(float r, float g, float b, float a) override { TextColor(ColorRGBA(r, g, b, a)); }
	void TextColor(ColorRGBA Color) override
	{
		m_Color = Color;
		m_pPixelTextRender->TextColor(Color);
	}
	void TextOutlineColor(float r, float g, float b, float a) override { TextOutlineColor(ColorRGBA(r, g, b, a)); }
	void TextOutlineColor(ColorRGBA Color) override
	{
		m_OutlineColor = Color;
		m_pPixelTextRender->TextOutlineColor(Color);
	}
	void TextSelectionColor(float r, float g, float b, float a) override { TextSelectionColor(ColorRGBA(r, g, b, a)); }
	void TextSelectionColor(ColorRGBA Color) override
	{
		m_SelectionColor = Color;
		m_pPixelTextRender->TextSelectionColor(Color);
	}

	void Text(float x, float y, float Size, const char *pText, float LineWidth = -1.0f) override
	{
		CTextCursor Cursor;
		Cursor.SetPosition(vec2(x, y));
		Cursor.m_FontSize = Size;
		Cursor.m_LineWidth = LineWidth;
		TextEx(&Cursor, pText, -1);
	}

	float TextWidth(float Size, const char *pText, int StrLength = -1, float LineWidth = -1.0f, int Flags = 0, const STextSizeProperties &TextSizeProps = {}) override
	{
		CTextCursor Cursor;
		Cursor.m_FontSize = Size;
		Cursor.m_Flags = Flags;
		Cursor.m_LineWidth = LineWidth;
		TextEx(&Cursor, pText, StrLength);
		if(TextSizeProps.m_pHeight != nullptr)
			*TextSizeProps.m_pHeight = Cursor.Height();
		if(TextSizeProps.m_pAlignedFontSize != nullptr)
			*TextSizeProps.m_pAlignedFontSize = Cursor.m_AlignedFontSize;
		if(TextSizeProps.m_pMaxCharacterHeightInLine != nullptr)
			*TextSizeProps.m_pMaxCharacterHeightInLine = Cursor.m_MaxCharacterHeight;
		if(TextSizeProps.m_pLineCount != nullptr)
			*TextSizeProps.m_pLineCount = Cursor.m_LineCount;
		return Cursor.m_LongestLineWidth;
	}

	STextBoundingBox TextBoundingBox(float Size, const char *pText, int StrLength = -1, float LineWidth = -1.0f, float LineSpacing = 0.0f, int Flags = 0) override
	{
		CTextCursor Cursor;
		Cursor.m_FontSize = Size;
		Cursor.m_Flags = Flags;
		Cursor.m_LineWidth = LineWidth;
		Cursor.m_LineSpacing = LineSpacing;
		TextEx(&Cursor, pText, StrLength);
		return Cursor.BoundingBox();
	}

	ColorRGBA GetTextColor() const override { return m_Color; }
	ColorRGBA GetTextOutlineColor() const override { return m_OutlineColor; }
	ColorRGBA GetTextSelectionColor() const override { return m_SelectionColor; }
	vec2 CharacterSize() const override { return m_pTerminal->IsOffscreen() ? vec2(0.0f, 0.0f) : CellSize(); }
	float GraphicsLineHeight() const override { return m_pTerminal->Graphics() == ETerminalGraphics::IMAGES ? 0.0f : CharacterSize().y; }

	void OnPreWindowResize() override { m_pPixelTextRender->OnPreWindowResize(); }
	void OnWindowResize() override { m_pPixelTextRender->OnWindowResize(); }
};

IEngineTextRender *CreateTerminalTextRender(ITerminal *pTerminal, std::unique_ptr<IEngineTextRender> &&pPixelTextRender)
{
	return new CTerminalTextRender(pTerminal, std::move(pPixelTextRender));
}
