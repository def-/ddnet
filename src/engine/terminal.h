#ifndef ENGINE_TERMINAL_H
#define ENGINE_TERMINAL_H

#include "kernel.h"

#include <base/vmath.h>

// The values of term_graphics
enum class ETerminalGraphics
{
	AUTOMATIC,
	// Characters which split a cell into a grid of two colors
	HALF_BLOCKS,
	QUADRANTS,
	SEXTANTS,
	OCTANTS,
	IMAGES,
};

// The values of term_colors
enum class ETerminalColors
{
	AUTOMATIC,
	TRUECOLOR,
	PALETTE,
};

enum class ETerminalPointer
{
	DEFAULT,
	CROSSHAIR,
};

// The terminal that the client is running in, if it was started without a window.
class ITerminal : public IInterface
{
	MACRO_INTERFACE("terminal")
public:
	virtual bool IsOpen() const = 0;
	virtual bool IsFocused() const = 0;

	virtual const char *Name() const = 0;
	virtual int Columns() const = 0;
	virtual int Rows() const = 0;
	// Size of a cell in pixels
	virtual ivec2 CellSize() const = 0;

	// What is really used, so these are never automatic
	virtual ETerminalGraphics Graphics() const = 0;
	virtual ETerminalColors Colors() const = 0;

	// Keys can only be held if the terminal reports when they are released
	virtual bool ReportsKeyRelease() const = 0;
	virtual bool ReportsMousePixels() const = 0;
	virtual bool AllowsImages() const = 0;
	virtual bool SupportsImages() const = 0;

	// Videos and screenshots have the size and the text of the normal client instead of cells
	virtual bool IsOffscreen() const = 0;
	virtual void SetOffscreen(bool Offscreen) = 0;

	// Character that was typed since the last frame while no text input was active
	virtual int TypedCharacter() const = 0;

	virtual void SetTitle(const char *pTitle) = 0;
	virtual void SetPointer(ETerminalPointer Pointer) = 0;
};

#endif
