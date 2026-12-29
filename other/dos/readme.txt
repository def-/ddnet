DDNet for DOS
=============

Requirements
------------
- 486 or newer with a math coprocessor. A Pentium II is recommended.
- 64 MB of memory. 32 MB work, but the game swaps to the hard disk, which
  is slow. About 25 of the 2400 official maps are very large and need
  128 MB or more.
- 80 MB on a hard disk, and 20 MB more for the swap file.
- VGA with VESA modes in 256 or 65536 colors. Without VESA only 320x200
  pixels are possible, which makes the text hard to read.
- Optional: mouse driver, Sound Blaster or compatible card, joystick at
  the game port, network card with a packet driver

Installation
------------
Unpack everything into one directory, for example C:\DDNET, and run DDNET.
Settings, demos, screenshots and downloads are stored in the directory
USER.

CONFIG.SYS should contain FILES=40 and HIMEM.SYS. The one of MS-DOS 6 only
finds 64 MB of memory, HIMEMX.EXE of FreeDOS finds more. Do not run the
game in a DOS window of Windows.

This version was tested with FreeDOS, MS-DOS 4.0 and DOSBox, but only on
emulated computers, not yet on a real one.

Mouse
-----
Load a mouse driver before the game. CTMOUSE accelerates fast movements,
start it with /R3 to turn that off. /O turns on the wheel, but on some
computers the driver then hangs or does not find the mouse.

Joystick
--------
Turn on "Enable controller" in the controls settings. Do not touch the
joystick while the game starts, because its position is used as the center.

Sound
-----
The game uses the settings in the environment variable BLASTER, for
example:

  SET BLASTER=A220 I5 D1 H5 T6

Plug and play cards must be configured first, for example with the tools
DIAGNOSE or CTCM from Creative. Without a sound card write snd_enable 0
into the file USER\AUTOEXEC.CFG to get rid of the error message.

The sounds of maps are cut after 30 seconds, because decoding them is slow.
snd_max_length 300 in USER\AUTOEXEC.CFG allows 5 minutes.

Network
-------
Load the packet driver of your network card before the game, for example:

  RTSPKT 0x60

The address is requested by DHCP. Edit WATTCP.CFG to set it yourself.
IPv6 is not supported.

The server list and downloads use HTTPS, so date and time have to be
right. Set the time zone, for example for Germany:

  SET TZ=CET-1CEST,M3.5.0,M10.5.0/3

Servers
-------
"Run server" in the menu starts a server inside the client, "Join" joins
it. This also works without a network card. The server reads its
configuration from USER\AUT3XZUC.CFG, which is the short name of
autoexec_server.cfg. An example with the same name is in DATA.

DDNETSRV is the server without the client. DDNETSRV -f MY.CFG also runs
the commands in the file MY.CFG. Stop it with Ctrl+C.

Servers on DOS have at most 16 players. Clients of version 0.7 can only
join if the configuration contains sv_sixup 1.

Speed
-----
- Use a resolution of 640x480 in the graphics settings. Higher resolutions
  also use larger textures and need 128 MB of memory.
- Set "Overlay entities" in the DDNet settings to 100. The background of
  the map is not drawn then.
- On a Pentium Pro, Pentium II or newer load a tool that enables write
  combining for the video memory, for example MTRRLFBE or FASTVID.
- SET SDL_DOS_BPP=8 uses 256 colors, for graphics cards without modes in
  65536 colors.

Files
-----
DOS only has short file names. The game calculates them from the long
names and lists the long names in the file LONGNAME.TXT of each
directory. Files from other computers, for example demos, maps and skins
with long names, need these short names as well. The program
scripts/dos/longnames.py from the source code copies a directory with
the short names.

You can delete DATA\FONTS\SOUJ8KGI.TTC (20 MB) and
DATA\FONTS\GLOANZLR.OTF (9 MB) if you do not need Chinese, Japanese and
Korean characters.

Keys
----
F1 opens the console, F10 makes a screenshot and Ctrl+Break quits. Use
Ctrl+Alt+Del if the game hangs. A changed keyboard layout (KEYB) is used
for writing text.

Not included
------------
Video export, automatic updates, Discord and Steam integration, input
methods for Asian languages and opening links or folders.

Licenses
--------
See LICENSE.TXT for DDNet. The programs also contain:

- The C library of DJGPP, https://www.delorie.com/djgpp/
- Watt-32, https://github.com/gvanem/Watt-32
  This product includes software developed by Gisle Vanem, Bergen, Norway
  and by the University of California, Berkeley and its contributors.
- curl, FreeType, libogg, libpng, Mbed TLS, Opus, opusfile, SDL, SQLite,
  WavPack and zlib

CWSDPMI.EXE is Copyright (C) 1995-2010 Charles W Sandmann. You have the
right to receive the source code and binary updates for CWSDPMI from
https://sandmann.dotster.com/cwsdpmi/
