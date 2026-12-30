#ifndef ENGINE_CLIENT_BACKEND_TERMINAL_BACKEND_TERMINAL_H
#define ENGINE_CLIENT_BACKEND_TERMINAL_BACKEND_TERMINAL_H

#include <engine/client/graphics_threaded.h>

class IEngineTerminal;

IGraphicsBackend *CreateTerminalGraphicsBackend(TTranslateFunc &&TranslateFunc, IEngineTerminal *pTerminal);

#endif
