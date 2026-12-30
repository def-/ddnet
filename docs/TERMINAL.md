# Playing in a terminal

The client can run in a terminal on Linux, macOS and other Unix systems, also over SSH:

```sh
./DDNet --terminal
```

Other command line arguments work as usual. Screenshots, videos and demos are the same as in a window.

## Terminals

The client detects what the terminal supports. The result is shown in the graphics settings, where it can also be changed.

| Terminal | Graphics | Keys can be held |
|---|---|---|
| kitty, Ghostty | images | yes |
| iTerm2 | images since version 3.7.3, sextants before | yes |
| WezTerm | images | with `enable_kitty_keyboard = true` |
| foot | octants | yes |
| Alacritty | sextants | yes |
| GNOME Terminal | octants | no |
| Konsole | sextants | no |
| xterm, PuTTY, urxvt, st and others | quadrants | no |
| tmux and screen in any terminal | quadrants | no |

- Sextants, octants and quadrants are characters which show 2×3, 2×4 and 2×2 pixels.
- If a terminal does not report when a key is released, the key counts as pressed for a short time. This is enough for the menus, but hard to play with.
- The terminal should have at least 80×24 characters. The editor needs at least 70×20.
- iTerm2 only reports the right mouse button if "Right click reported to apps, does not open menu" is enabled in Settings > Pointer > General.

## Keys

The menus can be used with the mouse and with the keyboard. The most important keys are shown at the bottom:

- <kbd>Tab</kbd> and the arrow keys move the focus
- <kbd>Enter</kbd> clicks, <kbd>Shift</kbd>+<kbd>Enter</kbd> clicks with the right mouse button
- <kbd>/</kbd> searches in lists
- <kbd>Esc</kbd> goes back

## Slow connections

Lower `term_refresh_rate` and prefer characters to images, for example with `term_graphics 4` for octants or `term_graphics 3` for sextants.
