# Playing in a terminal

The client can run in a terminal on Linux, macOS and other Unix systems, also over SSH:

```sh
./DDNet --terminal
```

Use `--tty` instead of `--terminal` to never show images, only text and block characters. Other command line arguments work as usual. Screenshots, videos and demos are the same as in a window.

On systems without graphics libraries, for example servers, a client that only runs in a terminal can be built. It needs no SDL, OpenGL and Vulkan, but has no sound output and no support for controllers. It never shows images unless it is started with `--terminal`:

```sh
cmake -Bbuild-tty -GNinja -DTTY_ONLY=ON
cmake --build build-tty --target game-client
build-tty/DDNet-TTY
```

Add `-DVIDEORECORDER=OFF` to build it without FFmpeg.

## Terminals

The client detects what the terminal supports. The result is shown in the graphics settings, where it can also be changed.

| Terminal | Graphics | Reports when keys are released |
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
- The terminal should have at least 80×24 characters. The editor needs at least 70×20.
- iTerm2 only reports the right mouse button if "Right click reported to apps, does not open menu" is enabled in Settings > Pointer > General.

## Keys

The menus can be used with the mouse and with the keyboard. The most important keys are shown at the bottom:

- <kbd>Tab</kbd> and the arrow keys move the focus
- <kbd>Enter</kbd> clicks, <kbd>Shift</kbd>+<kbd>Enter</kbd> clicks with the right mouse button
- <kbd>/</kbd> searches in lists
- <kbd>Esc</kbd> goes back

### Terminals that do not report when keys are released

The controls are adapted to these terminals. The most important keys are shown at the bottom during the game and the held ones are highlighted:

- Press a key once to hold it and again to release it. The opposite direction also releases it. Holding the key down works as well.
- The arrow keys aim in eight directions, <kbd>,</kbd> and <kbd>.</kbd> turn by 5 degrees. If the terminal supports the mouse, it can still be used to aim.
- <kbd>E</kbd> hooks, <kbd>F</kbd> fires, <kbd>G</kbd> shows the emoticons and <kbd>R</kbd> the spectator menu. The arrow keys and <kbd>Enter</kbd> select something there.
- <kbd>Page Up</kbd> and <kbd>Page Down</kbd> change the zoom, <kbd>Backspace</kbd> resets it. <kbd>M</kbd> shows the cursor in the scoreboard.

Keys that are bound to something else keep their function.

## Slow connections

Lower `term_refresh_rate` and prefer characters to images, for example with `term_graphics 4` for octants or `term_graphics 3` for sextants.
