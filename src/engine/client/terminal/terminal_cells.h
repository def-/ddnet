#ifndef ENGINE_CLIENT_TERMINAL_TERMINAL_CELLS_H
#define ENGINE_CLIENT_TERMINAL_TERMINAL_CELLS_H

#include <engine/terminal.h>

#include <cstdint>
#include <string>
#include <vector>

namespace TerminalAttribute
{
	inline constexpr uint8_t BOLD = 1 << 0;
	inline constexpr uint8_t DIM = 1 << 1;
	inline constexpr uint8_t ITALIC = 1 << 2;
	inline constexpr uint8_t UNDERLINE = 1 << 3;
	inline constexpr uint8_t STRIKETHROUGH = 1 << 4;
	inline constexpr uint8_t STYLE_MASK = BOLD | DIM | ITALIC | UNDERLINE | STRIKETHROUGH;
	inline constexpr uint8_t CURSOR = 1 << 5; // position of the text cursor
	inline constexpr uint8_t WIDE_HEAD = 1 << 6; // character continues in the next cell
	inline constexpr uint8_t WIDE_TAIL = 1 << 7;
}

class CColorSum
{
	uint32_t m_aChannels[3] = {0, 0, 0};

public:
	void Add(uint32_t Color)
	{
		for(int i = 0; i < 3; i++)
			m_aChannels[i] += (Color >> (i * 8)) & 255;
	}
	void AddSum(const CColorSum &Other)
	{
		for(int i = 0; i < 3; i++)
			m_aChannels[i] += Other.m_aChannels[i];
	}
	uint32_t Average(uint32_t NumColors) const
	{
		uint32_t Color = 0;
		for(int i = 0; i < 3; i++)
			Color |= ((m_aChannels[i] + NumColors / 2) / NumColors) << (i * 8);
		return Color;
	}
};

// The most significant bit of the patterns is the pixel at the bottom right
class CTerminalBlocks
{
public:
	static constexpr int MAX_PIXELS = 8;

	static int Width(ETerminalGraphics Blocks) { return Blocks == ETerminalGraphics::HALF_BLOCKS ? 1 : 2; }
	static int Height(ETerminalGraphics Blocks);
	static int NumPixels(ETerminalGraphics Blocks) { return Width(Blocks) * Height(Blocks); }
	// Returns 0 if there is only a character for the inverted pattern
	static char32_t Character(ETerminalGraphics Blocks, int Pattern);
};

class CTerminalCell
{
public:
	static constexpr char32_t BLOCK_FLAG = 0x80000000;
	static constexpr uint32_t DEFAULT_COLOR = 0x01000000;

	// Unicode codepoint or BLOCK_FLAG with a pattern
	char32_t m_Char = ' ';
	char32_t m_aCombining[2] = {0, 0};
	uint32_t m_Foreground = 0;
	uint32_t m_Background = 0;
	uint8_t m_Attributes = 0;

	bool IsBlock() const { return (m_Char & BLOCK_FLAG) != 0; }
	int Pattern() const { return m_Char & 0xFF; }
	bool operator==(const CTerminalCell &Other) const = default;

	// Finds the pattern and the two colors with the least difference to the given pixels
	void SetPixels(const uint32_t *pPixels, int NumPixels);
};

class CTerminalCellEncoder
{
public:
	void SetGraphics(ETerminalGraphics Graphics);
	void SetColors(ETerminalColors Colors);
	void SetSize(int Columns, int Rows);
	void Invalidate();

	// Appends the control sequences that change the shown cells to the given cells.
	// Differences between colors up to the tolerance are not updated.
	void Encode(const CTerminalCell *pCells, int Tolerance, std::string &Output);

	int NumChangedCells() const { return m_NumChangedCells; }
	static uint8_t PaletteColor(uint32_t Color);

private:
	ETerminalGraphics m_Graphics = ETerminalGraphics::HALF_BLOCKS;
	ETerminalColors m_Colors = ETerminalColors::TRUECOLOR;
	int m_Columns = 0;
	int m_Rows = 0;
	std::vector<CTerminalCell> m_vShown;
	bool m_Valid = false;
	int m_NumChangedCells = 0;

	int m_CursorX = -1;
	int m_CursorY = -1;
	uint32_t m_Foreground = 0;
	uint32_t m_Background = 0;
	uint8_t m_Style = 0;
	int m_TextCursorX = -1;
	int m_TextCursorY = -1;

	bool IsSimilar(const CTerminalCell &Cell, const CTerminalCell &Shown, int Tolerance) const;
	void MoveCursor(int X, int Y, std::string &Output);
	void SetStyle(uint32_t Foreground, uint32_t Background, uint8_t Style, std::string &Output);
	void WriteCell(CTerminalCell &Cell, int Tolerance, std::string &Output);
};

#endif
