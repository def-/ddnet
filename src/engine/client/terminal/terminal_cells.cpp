#include "terminal_cells.h"

#include "unicode_width.h"

#include <base/dbg.h>
#include <base/str.h>
#include <base/vmath.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>

static constexpr int FLAT_DIFFERENCE = 3 * 3 * 7;
static constexpr int INVALID_DIFFERENCE = std::numeric_limits<int>::max();

static int Channel(uint32_t Color, int Index)
{
	return (Color >> (Index * 8)) & 255;
}

static int ColorDifference(uint32_t Color1, uint32_t Color2)
{
	if(Color1 == Color2)
		return 0;
	if(((Color1 ^ Color2) & CTerminalCell::DEFAULT_COLOR) != 0)
		return INVALID_DIFFERENCE;
	const int Red = Channel(Color1, 0) - Channel(Color2, 0);
	const int Green = Channel(Color1, 1) - Channel(Color2, 1);
	const int Blue = Channel(Color1, 2) - Channel(Color2, 2);
	return Red * Red * 2 + Green * Green * 4 + Blue * Blue;
}

class CPatternCharacter
{
public:
	int m_Pattern;
	char32_t m_Character;
};

static constexpr char32_t QUADRANT_CHARACTERS[] = {
	U' ', U'▘', U'▝', U'▀', U'▖', U'▌', U'▞', U'▛', U'▗', U'▚', U'▐', U'▜', U'▄', U'▙', U'▟', U'█'};

// Patterns which are not part of the block of octants, because they already existed.
// Characters that kitty 0.45 and foot 1.25 cannot show are left out.
static constexpr CPatternCharacter OCTANT_EXCEPTIONS[] = {
	{0b00000000, U' '},
	{0b00000001, 0},
	{0b00000010, 0},
	{0b00000011, 0x1FB82},
	{0b00000101, U'▘'},
	{0b00001010, U'▝'},
	{0b00001111, U'▀'},
	{0b00010100, 0},
	{0b00101000, 0},
	{0b00111111, 0x1FB85},
	{0b01000000, 0},
	{0b01010000, U'▖'},
	{0b01010101, U'▌'},
	{0b01011010, U'▞'},
	{0b01011111, U'▛'},
	{0b10000000, 0},
	{0b10100000, U'▗'},
	{0b10100101, U'▚'},
	{0b10101010, U'▐'},
	{0b10101111, U'▜'},
	{0b11000000, U'▂'},
	{0b11110000, U'▄'},
	{0b11110101, U'▙'},
	{0b11111010, U'▟'},
	{0b11111100, U'▆'},
	{0b11111111, U'█'},
};

static constexpr std::array<char32_t, 256> CreateOctants()
{
	std::array<char32_t, 256> aCharacters = {};
	char32_t Next = 0x1CD00;
	size_t Exception = 0;
	for(int Pattern = 0; Pattern < 256; Pattern++)
	{
		if(Exception < std::size(OCTANT_EXCEPTIONS) && OCTANT_EXCEPTIONS[Exception].m_Pattern == Pattern)
			aCharacters[Pattern] = OCTANT_EXCEPTIONS[Exception++].m_Character;
		else
			aCharacters[Pattern] = Next++;
	}
	return aCharacters;
}

static constexpr std::array<char32_t, 256> OCTANT_CHARACTERS = CreateOctants();

int CTerminalBlocks::Height(ETerminalGraphics Blocks)
{
	switch(Blocks)
	{
	case ETerminalGraphics::HALF_BLOCKS:
	case ETerminalGraphics::QUADRANTS:
		return 2;
	case ETerminalGraphics::SEXTANTS:
		return 3;
	case ETerminalGraphics::OCTANTS:
		return 4;
	default:
		break;
	}
	dbg_assert_failed("Invalid blocks: %d", (int)Blocks);
}

char32_t CTerminalBlocks::Character(ETerminalGraphics Blocks, int Pattern)
{
	switch(Blocks)
	{
	case ETerminalGraphics::HALF_BLOCKS:
	{
		static constexpr char32_t CHARACTERS[] = {U' ', U'▀', U'▄', U'█'};
		return CHARACTERS[Pattern & 3];
	}
	case ETerminalGraphics::QUADRANTS:
		return QUADRANT_CHARACTERS[Pattern & 15];
	case ETerminalGraphics::SEXTANTS:
		switch(Pattern & 63)
		{
		case 0: return U' ';
		case 21: return U'▌';
		case 42: return U'▐';
		case 63: return U'█';
		default: return 0x1FB00 + Pattern - 1 - (Pattern > 21 ? 1 : 0) - (Pattern > 42 ? 1 : 0);
		}
	case ETerminalGraphics::OCTANTS:
		return OCTANT_CHARACTERS[Pattern & 255];
	default:
		break;
	}
	dbg_assert_failed("Invalid blocks: %d", (int)Blocks);
}

void CTerminalCell::SetPixels(const uint32_t *pPixels, int NumPixels)
{
	m_aCombining[0] = 0;
	m_aCombining[1] = 0;
	m_Attributes = 0;

	const auto &&FindFarthest = [&](uint32_t Color, int &Difference) {
		int Farthest = 0;
		Difference = -1;
		for(int i = 0; i < NumPixels; i++)
		{
			const int PixelDifference = ColorDifference(pPixels[i], Color);
			if(PixelDifference > Difference)
			{
				Difference = PixelDifference;
				Farthest = i;
			}
		}
		return pPixels[Farthest];
	};

	CColorSum Sum;
	for(int i = 0; i < NumPixels; i++)
		Sum.Add(pPixels[i]);
	const uint32_t Average = Sum.Average(NumPixels);
	int Difference;
	uint32_t Foreground = FindFarthest(Average, Difference);
	if(Difference <= FLAT_DIFFERENCE)
	{
		m_Char = BLOCK_FLAG;
		m_Foreground = Average;
		m_Background = Average;
		return;
	}
	uint32_t Background = FindFarthest(Foreground, Difference);

	int Pattern = 0;
	for(int Iteration = 0; Iteration < 3; Iteration++)
	{
		int NewPattern = 0;
		int NumForeground = 0;
		CColorSum ForegroundSum;
		CColorSum BackgroundSum;
		for(int i = 0; i < NumPixels; i++)
		{
			if(ColorDifference(pPixels[i], Foreground) < ColorDifference(pPixels[i], Background))
			{
				NewPattern |= 1 << i;
				NumForeground++;
				ForegroundSum.Add(pPixels[i]);
			}
			else
			{
				BackgroundSum.Add(pPixels[i]);
			}
		}
		if(NewPattern == Pattern || NumForeground == 0 || NumForeground == NumPixels)
			break;
		Pattern = NewPattern;
		Foreground = ForegroundSum.Average(NumForeground);
		Background = BackgroundSum.Average(NumPixels - NumForeground);
	}

	if((Pattern & 1) != 0)
	{
		Pattern ^= (1 << NumPixels) - 1;
		std::swap(Foreground, Background);
	}
	m_Char = BLOCK_FLAG | Pattern;
	m_Foreground = Foreground;
	m_Background = Background;
}

void CTerminalCellEncoder::SetGraphics(ETerminalGraphics Graphics)
{
	m_Graphics = Graphics;
	Invalidate();
}

void CTerminalCellEncoder::SetColors(ETerminalColors Colors)
{
	m_Colors = Colors;
	Invalidate();
}

void CTerminalCellEncoder::SetSize(int Columns, int Rows)
{
	m_Columns = Columns;
	m_Rows = Rows;
	m_vShown.assign((size_t)Columns * Rows, CTerminalCell());
	Invalidate();
}

void CTerminalCellEncoder::Invalidate()
{
	m_Valid = false;
}

static void AppendCharacter(std::string &Output, char32_t Character)
{
	dbg_assert(!UnicodeIsControl(Character), "Control characters cannot be shown");
	if(Character < 0x80)
	{
		Output.push_back((char)Character);
		return;
	}
	char aBuf[8];
	Output.append(aBuf, str_utf8_encode(aBuf, Character));
}

static void AppendNumber(std::string &Output, int Number)
{
	char aBuf[16];
	char *pEnd = std::end(aBuf);
	char *pBegin = pEnd;
	do
	{
		*--pBegin = '0' + Number % 10;
		Number /= 10;
	} while(Number > 0);
	Output.append(pBegin, pEnd - pBegin);
}

void CTerminalCellEncoder::MoveCursor(int X, int Y, std::string &Output)
{
	if(m_CursorX == X && m_CursorY == Y)
		return;
	Output += "\x1b[";
	if(m_CursorY == Y && m_CursorX >= 0 && X > m_CursorX)
	{
		if(X - m_CursorX > 1)
			AppendNumber(Output, X - m_CursorX);
		Output += 'C';
	}
	else
	{
		AppendNumber(Output, Y + 1);
		Output += ';';
		AppendNumber(Output, X + 1);
		Output += 'H';
	}
	m_CursorX = X;
	m_CursorY = Y;
}

// Oklab, distances between these colors match the perceived differences
static vec3 PerceptualColor(ivec3 Color)
{
	const auto &&Linear = [](int Value) {
		const float Encoded = Value / 255.0f;
		return Encoded <= 0.04045f ? Encoded / 12.92f : std::pow((Encoded + 0.055f) / 1.055f, 2.4f);
	};
	const vec3 Rgb(Linear(Color.r), Linear(Color.g), Linear(Color.b));
	const float Long = std::cbrt(0.4122214708f * Rgb.r + 0.5363325363f * Rgb.g + 0.0514459929f * Rgb.b);
	const float Medium = std::cbrt(0.2119034982f * Rgb.r + 0.6806995451f * Rgb.g + 0.1073969566f * Rgb.b);
	const float Short = std::cbrt(0.0883024619f * Rgb.r + 0.2817188376f * Rgb.g + 0.6299787005f * Rgb.b);
	return vec3(
		0.2104542553f * Long + 0.7936177850f * Medium - 0.0040720468f * Short,
		1.9779984951f * Long - 2.4285922050f * Medium + 0.4505937099f * Short,
		0.0259040371f * Long + 0.7827717662f * Medium - 0.8086757660f * Short);
}

static std::vector<uint8_t> CreatePaletteTable()
{
	static constexpr int FIRST_COLOR = 16; // the ones before are chosen by the user
	std::vector<vec3> vPalette;
	vPalette.reserve(256 - FIRST_COLOR);
	const auto &&CubeLevel = [](int Level) { return Level == 0 ? 0 : 55 + Level * 40; };
	for(int i = 0; i < 6 * 6 * 6; i++)
		vPalette.push_back(PerceptualColor(ivec3(CubeLevel(i / 36), CubeLevel(i / 6 % 6), CubeLevel(i % 6))));
	for(int i = 0; i < 24; i++)
		vPalette.push_back(PerceptualColor(ivec3(8 + i * 10, 8 + i * 10, 8 + i * 10)));

	std::vector<uint8_t> vTable(32 * 32 * 32);
	const auto &&Expand = [](int Value) { return (Value << 3) | (Value >> 2); };
	for(size_t i = 0; i < vTable.size(); i++)
	{
		const vec3 Color = PerceptualColor(ivec3(Expand(i & 31), Expand((i >> 5) & 31), Expand(i >> 10)));
		float MinDifference = std::numeric_limits<float>::max();
		for(size_t k = 0; k < vPalette.size(); k++)
		{
			const float Difference = dot(vPalette[k] - Color, vPalette[k] - Color);
			if(Difference < MinDifference)
			{
				MinDifference = Difference;
				vTable[i] = FIRST_COLOR + k;
			}
		}
	}
	return vTable;
}

uint8_t CTerminalCellEncoder::PaletteColor(uint32_t Color)
{
	static const std::vector<uint8_t> s_vTable = CreatePaletteTable();
	return s_vTable[(Channel(Color, 0) >> 3) | (Channel(Color, 1) >> 3 << 5) | (Channel(Color, 2) >> 3 << 10)];
}

void CTerminalCellEncoder::SetStyle(uint32_t Foreground, uint32_t Background, uint8_t Style, std::string &Output)
{
	if(Foreground == m_Foreground && Background == m_Background && Style == m_Style)
		return;

	Output += "\x1b[";
	const size_t Begin = Output.size();
	const auto &&Append = [&](const char *pParameter) {
		if(Output.size() != Begin)
			Output += ';';
		Output += pParameter;
	};
	const auto &&AppendColor = [&](uint32_t Color, const char *pDefault, const char *pTruecolor, const char *pPalette) {
		if((Color & CTerminalCell::DEFAULT_COLOR) != 0)
		{
			Append(pDefault);
		}
		else if(m_Colors == ETerminalColors::PALETTE)
		{
			Append(pPalette);
			AppendNumber(Output, PaletteColor(Color));
		}
		else
		{
			Append(pTruecolor);
			for(int i = 0; i < 3; i++)
			{
				if(i > 0)
					Output += ';';
				AppendNumber(Output, Channel(Color, i));
			}
		}
	};
	const uint8_t ChangedStyle = Style ^ m_Style;
	const auto &&AppendStyle = [&](uint8_t Mask, const char *pEnable, const char *pDisable) {
		if((ChangedStyle & Mask) != 0)
			Append((Style & Mask) != 0 ? pEnable : pDisable);
	};
	if((ChangedStyle & (TerminalAttribute::BOLD | TerminalAttribute::DIM)) != 0)
	{
		if((m_Style & (TerminalAttribute::BOLD | TerminalAttribute::DIM)) != 0)
			Append("22");
		if((Style & TerminalAttribute::BOLD) != 0)
			Append("1");
		if((Style & TerminalAttribute::DIM) != 0)
			Append("2");
	}
	AppendStyle(TerminalAttribute::ITALIC, "3", "23");
	AppendStyle(TerminalAttribute::UNDERLINE, "4", "24");
	AppendStyle(TerminalAttribute::STRIKETHROUGH, "9", "29");
	if(Foreground != m_Foreground)
		AppendColor(Foreground, "39", "38;2;", "38;5;");
	if(Background != m_Background)
		AppendColor(Background, "49", "48;2;", "48;5;");
	Output += 'm';
	m_Foreground = Foreground;
	m_Background = Background;
	m_Style = Style;
}

bool CTerminalCellEncoder::IsSimilar(const CTerminalCell &Cell, const CTerminalCell &Shown, int Tolerance) const
{
	if(Cell == Shown)
		return true;
	if(!Cell.IsBlock() || !Shown.IsBlock())
	{
		return Cell.m_Char == Shown.m_Char &&
		       Cell.m_Attributes == Shown.m_Attributes &&
		       std::equal(std::begin(Cell.m_aCombining), std::end(Cell.m_aCombining), std::begin(Shown.m_aCombining)) &&
		       ColorDifference(Cell.m_Foreground, Shown.m_Foreground) <= Tolerance &&
		       ColorDifference(Cell.m_Background, Shown.m_Background) <= Tolerance;
	}
	const int NumPixels = CTerminalBlocks::NumPixels(m_Graphics);
	for(int i = 0; i < NumPixels; i++)
	{
		const uint32_t CellColor = ((Cell.Pattern() >> i) & 1) != 0 ? Cell.m_Foreground : Cell.m_Background;
		const uint32_t ShownColor = ((Shown.Pattern() >> i) & 1) != 0 ? Shown.m_Foreground : Shown.m_Background;
		if(ColorDifference(CellColor, ShownColor) > Tolerance)
			return false;
	}
	return true;
}

void CTerminalCellEncoder::WriteCell(CTerminalCell &Cell, int Tolerance, std::string &Output)
{
	const auto &&Reuse = [Tolerance](uint32_t Color, uint32_t Current) { return ColorDifference(Color, Current) <= Tolerance ? Current : Color; };
	if(!Cell.IsBlock())
	{
		const bool Visible = Cell.m_Char != ' ' || (Cell.m_Attributes & (TerminalAttribute::UNDERLINE | TerminalAttribute::STRIKETHROUGH)) != 0;
		SetStyle(Visible ? Reuse(Cell.m_Foreground, m_Foreground) : m_Foreground, Reuse(Cell.m_Background, m_Background), Cell.m_Attributes & TerminalAttribute::STYLE_MASK, Output);
		if(Visible)
			Cell.m_Foreground = m_Foreground;
		Cell.m_Background = m_Background;
		AppendCharacter(Output, Cell.m_Char);
		for(const char32_t Combining : Cell.m_aCombining)
		{
			if(Combining != 0)
				AppendCharacter(Output, Combining);
		}
		return;
	}

	const int FullPattern = (1 << CTerminalBlocks::NumPixels(m_Graphics)) - 1;
	const auto &&NumChanges = [&](int Pattern, uint32_t Foreground, uint32_t Background) {
		return (Pattern != 0 && ColorDifference(Foreground, m_Foreground) > Tolerance ? 1 : 0) +
		       (Pattern != FullPattern && ColorDifference(Background, m_Background) > Tolerance ? 1 : 0);
	};
	int Pattern = Cell.Pattern();
	const int Inverted = Pattern ^ FullPattern;
	// Cells with one color are always shown as background, because full blocks do not fill the cell in every font
	if(Pattern == FullPattern || CTerminalBlocks::Character(m_Graphics, Pattern) == 0 ||
		(Pattern != 0 && CTerminalBlocks::Character(m_Graphics, Inverted) != 0 && NumChanges(Inverted, Cell.m_Background, Cell.m_Foreground) < NumChanges(Pattern, Cell.m_Foreground, Cell.m_Background)))
	{
		Pattern = Inverted;
		std::swap(Cell.m_Foreground, Cell.m_Background);
	}
	SetStyle(Pattern != 0 ? Reuse(Cell.m_Foreground, m_Foreground) : m_Foreground, Pattern != FullPattern ? Reuse(Cell.m_Background, m_Background) : m_Background, 0, Output);
	Cell.m_Char = CTerminalCell::BLOCK_FLAG | Pattern;
	Cell.m_Foreground = m_Foreground;
	Cell.m_Background = m_Background;
	AppendCharacter(Output, CTerminalBlocks::Character(m_Graphics, Pattern));
}

static bool HasReliableWidth(const CTerminalCell &Cell)
{
	return Cell.m_aCombining[0] == 0 && (Cell.IsBlock() || Cell.m_Char < 0x300 || (Cell.m_Char >= 0x2500 && Cell.m_Char < 0x25A0));
}

void CTerminalCellEncoder::Encode(const CTerminalCell *pCells, int Tolerance, std::string &Output)
{
	const bool Refresh = !m_Valid;
	if(Refresh)
	{
		Output += "\x1b[0;38;2;0;0;0;48;2;0;0;0m";
		m_Foreground = 0;
		m_Background = 0;
		m_Style = 0;
		m_Valid = true;
	}
	m_CursorX = -1;
	m_CursorY = -1;
	m_NumChangedCells = 0;
	const int ColorTolerance = Tolerance * Tolerance * 7;
	const size_t OutputBegin = Output.size();
	int TextCursorX = -1;
	int TextCursorY = -1;

	for(int y = 0; y < m_Rows; y++)
	{
		for(int x = 0; x < m_Columns; x++)
		{
			const CTerminalCell &Cell = pCells[(size_t)y * m_Columns + x];
			if((Cell.m_Attributes & TerminalAttribute::CURSOR) != 0)
			{
				TextCursorX = x;
				TextCursorY = y;
			}
			CTerminalCell *pShown = &m_vShown[(size_t)y * m_Columns + x];
			const bool Wide = (Cell.m_Attributes & TerminalAttribute::WIDE_HEAD) != 0;
			const int Width = Wide ? 2 : 1;
			bool Similar = !Refresh;
			for(int i = 0; i < Width && Similar; i++)
				Similar = IsSimilar((&Cell)[i], pShown[i], ColorTolerance);
			if(!Similar)
			{
				MoveCursor(x, y, Output);
				std::copy_n(&Cell, Width, pShown);
				WriteCell(*pShown, ColorTolerance, Output);
				m_CursorX = HasReliableWidth(*pShown) && x + Width < m_Columns ? x + Width : -1;
				m_NumChangedCells += Width;
			}
			x += Width - 1;
		}
	}

	const bool TextCursorVisible = TextCursorX >= 0;
	if(Refresh || TextCursorVisible != (m_TextCursorX >= 0))
		Output += TextCursorVisible ? "\x1b[?25h" : "\x1b[?25l";
	if(TextCursorVisible && (Output.size() != OutputBegin || TextCursorX != m_TextCursorX || TextCursorY != m_TextCursorY))
	{
		m_CursorX = -1;
		MoveCursor(TextCursorX, TextCursorY, Output);
	}
	m_TextCursorX = TextCursorX;
	m_TextCursorY = TextCursorY;
}
