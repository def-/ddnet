#ifndef ENGINE_CLIENT_TERMINAL_TERMINAL_H
#define ENGINE_CLIENT_TERMINAL_TERMINAL_H

#include "terminal_cells.h"
#include "terminal_input.h"

#include <engine/terminal.h>

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

class CTerminalCapabilities
{
public:
	std::string m_Name;
	ETerminalGraphics m_Blocks = ETerminalGraphics::QUADRANTS;
	ETerminalColors m_Colors = ETerminalColors::PALETTE;
	int m_KeyboardFlags = 0;
	bool m_PixelMouse = false;
	float m_MouseScale = 1.0f; // from the unit of the mouse positions to pixels
	bool m_Images = false;
	bool m_SharedImages = false; // the terminal can access the shared memory of this computer

	void DetectFromEnvironment(const char *pTerm, const char *pColorTerm, const char *pTermProgram);
	void HandleReply(const CTerminalEvent &Event);

	bool Is(const char *pName) const;
	bool IsMultiplexer() const { return Is("tmux") || Is("screen"); }
	// Version numbers are combined to one number, for example 3.6.11 to 30611
	int Version() const;

private:
	// Chooses the features that the terminal cannot be asked for
	void DetectFromName();
};

class IEngineTerminal : public ITerminal
{
	MACRO_INTERFACE("engineterminal")
public:
	// Without images only text and block characters are used
	virtual bool Open(bool AllowImages, char *pError, size_t ErrorSize) = 0;
	// Restores the previous state of the terminal
	virtual void Close() = 0;

	virtual const CTerminalCapabilities &Capabilities() const = 0;
	virtual void SetGraphics(ETerminalGraphics Graphics, ETerminalColors Colors) = 0;
	virtual vec2 MousePosition(const CTerminalEvent &Event) const = 0;

	// Returns true if the size changed since the last call
	virtual bool UpdateSize() = 0;
	virtual bool QuitRequested() const = 0;
	virtual void TakeEvents(std::vector<CTerminalEvent> &vEvents) = 0;
	virtual void SetTypedCharacter(int Character) = 0;

	// Frames can only be shown if the terminal keeps up with them
	virtual bool IsReady() = 0;
	virtual void ShowFrame(std::string &&Frame) = 0;
	// Appends the commands that show an image below the text
	virtual void AppendImage(const uint32_t *pPixels, ivec2 Size, ivec2 NumCells, std::string &Output) = 0;
	virtual void DeleteImage() = 0;
	// Returns true if the terminal lost its content since the last call
	virtual bool TakeInvalidated() = 0;
	virtual void SetFrameRate(int FrameRate) = 0;

	virtual void Write(std::string_view Sequence) = 0;
	virtual void SetClipboard(const char *pText) = 0;
	virtual void Notify(const char *pTitle, const char *pMessage) = 0;
};

std::unique_ptr<IEngineTerminal> CreateTerminal();

// Replaces the process, because the shell only waits for this one. Only returns if this fails.
void RestartInTerminal(const char *pBinary, const char **ppArguments);

#endif
