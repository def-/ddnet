#ifndef ENGINE_CLIENT_TERMINAL_UNICODE_WIDTH_H
#define ENGINE_CLIENT_TERMINAL_UNICODE_WIDTH_H

// Number of terminal cells that are used by a codepoint: 0, 1 or 2.
int UnicodeWidth(int Codepoint);

bool UnicodeIsCombining(int Codepoint);

// Terminals interpret these characters as commands, also if they are encoded as UTF-8.
bool UnicodeIsControl(int Codepoint);

#endif
