#ifndef ENGINE_CLIENT_TEXT_TERMINAL_H
#define ENGINE_CLIENT_TEXT_TERMINAL_H

#include <engine/textrender.h>

#include <memory>

class ITerminal;

// Writes texts to the cells of the terminal. The other text render is used for
// texts that are large enough to be drawn with pixels.
IEngineTextRender *CreateTerminalTextRender(ITerminal *pTerminal, std::unique_ptr<IEngineTextRender> &&pPixelTextRender);

#endif
