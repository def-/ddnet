#include <base/str.h>

#include <engine/client/terminal/terminal.h>
#include <engine/client/terminal/terminal_cells.h>
#include <engine/client/terminal/terminal_held_keys.h>
#include <engine/client/terminal/terminal_input.h>
#include <engine/client/terminal/unicode_width.h>
#include <engine/keys.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using EType = CTerminalEvent::EType;
using EAction = CTerminalEvent::EAction;

static std::vector<CTerminalEvent> Parse(CTerminalInputParser &Parser, std::string_view Input)
{
	std::vector<CTerminalEvent> vEvents;
	Parser.Feed(Input.data(), Input.size(), vEvents);
	return vEvents;
}

static std::vector<CTerminalEvent> Parse(std::string_view Input)
{
	CTerminalInputParser Parser;
	return Parse(Parser, Input);
}

static void ExpectKey(const CTerminalEvent &Event, int Key, EAction Action, int Modifiers)
{
	EXPECT_EQ(Event.m_Type, EType::KEY);
	EXPECT_EQ(Event.m_Key, Key);
	EXPECT_EQ(Event.m_Action, Action);
	EXPECT_EQ(Event.m_Modifiers, Modifiers);
}

static void ExpectText(const CTerminalEvent &Event, const char *pText)
{
	EXPECT_EQ(Event.m_Type, EType::TEXT);
	EXPECT_STREQ(Event.m_Text.c_str(), pText);
}

TEST(TerminalInput, LegacyCharacters)
{
	std::vector<CTerminalEvent> vEvents = Parse("aA1!");
	ASSERT_EQ(vEvents.size(), 8u);
	ExpectKey(vEvents[0], KEY_A, EAction::PRESS, 0);
	ExpectText(vEvents[1], "a");
	ExpectKey(vEvents[2], KEY_A, EAction::PRESS, TerminalModifier::SHIFT);
	ExpectText(vEvents[3], "A");
	ExpectKey(vEvents[4], KEY_1, EAction::PRESS, 0);
	ExpectText(vEvents[5], "1");
	ExpectKey(vEvents[6], KEY_1, EAction::PRESS, TerminalModifier::SHIFT);
	ExpectText(vEvents[7], "!");
}

TEST(TerminalInput, LegacyControlCharacters)
{
	std::vector<CTerminalEvent> vEvents = Parse("\r\t\x7f\x03\x1a");
	ASSERT_EQ(vEvents.size(), 5u);
	ExpectKey(vEvents[0], KEY_RETURN, EAction::PRESS, 0);
	ExpectKey(vEvents[1], KEY_TAB, EAction::PRESS, 0);
	ExpectKey(vEvents[2], KEY_BACKSPACE, EAction::PRESS, 0);
	ExpectKey(vEvents[3], KEY_C, EAction::PRESS, TerminalModifier::CTRL);
	ExpectKey(vEvents[4], KEY_Z, EAction::PRESS, TerminalModifier::CTRL);
}

TEST(TerminalInput, Utf8SplitIntoBytes)
{
	CTerminalInputParser Parser;
	EXPECT_TRUE(Parse(Parser, "\xE2").empty());
	EXPECT_TRUE(Parse(Parser, "\x82").empty());
	EXPECT_TRUE(Parser.IsPending());
	std::vector<CTerminalEvent> vEvents = Parse(Parser, "\xAC");
	ASSERT_EQ(vEvents.size(), 1u);
	ExpectText(vEvents[0], "€");
	EXPECT_FALSE(Parser.IsPending());
}

TEST(TerminalInput, LegacyFunctionKeys)
{
	std::vector<CTerminalEvent> vEvents = Parse("\x1b[A\x1bOB\x1b[1;5C\x1b[3~\x1bOP\x1b[15~\x1b[24;2~\x1b[Z\x1bO5P");
	ASSERT_EQ(vEvents.size(), 9u);
	ExpectKey(vEvents[0], KEY_UP, EAction::PRESS, 0);
	ExpectKey(vEvents[1], KEY_DOWN, EAction::PRESS, 0);
	ExpectKey(vEvents[2], KEY_RIGHT, EAction::PRESS, TerminalModifier::CTRL);
	ExpectKey(vEvents[3], KEY_DELETE, EAction::PRESS, 0);
	ExpectKey(vEvents[4], KEY_F1, EAction::PRESS, 0);
	ExpectKey(vEvents[5], KEY_F5, EAction::PRESS, 0);
	ExpectKey(vEvents[6], KEY_F12, EAction::PRESS, TerminalModifier::SHIFT);
	ExpectKey(vEvents[7], KEY_TAB, EAction::PRESS, TerminalModifier::SHIFT);
	ExpectKey(vEvents[8], KEY_F1, EAction::PRESS, TerminalModifier::CTRL);
}

TEST(TerminalInput, EscapeNeedsFlush)
{
	CTerminalInputParser Parser;
	EXPECT_TRUE(Parse(Parser, "\x1b").empty());
	EXPECT_TRUE(Parser.IsPending());
	std::vector<CTerminalEvent> vEvents;
	Parser.Flush(vEvents);
	ASSERT_EQ(vEvents.size(), 1u);
	ExpectKey(vEvents[0], KEY_ESCAPE, EAction::PRESS, 0);
	EXPECT_FALSE(Parser.IsPending());

	vEvents = Parse(Parser, "\x1b"
				"a");
	ASSERT_EQ(vEvents.size(), 1u);
	ExpectKey(vEvents[0], KEY_A, EAction::PRESS, TerminalModifier::ALT);
}

TEST(TerminalInput, SequenceSplitIntoBytes)
{
	CTerminalInputParser Parser;
	const std::string_view Sequence = "\x1b[97;5:3u";
	for(size_t i = 0; i + 1 < Sequence.size(); i++)
		EXPECT_TRUE(Parse(Parser, Sequence.substr(i, 1)).empty());
	const std::vector<CTerminalEvent> vEvents = Parse(Parser, Sequence.substr(Sequence.size() - 1));
	ASSERT_EQ(vEvents.size(), 1u);
	ExpectKey(vEvents[0], KEY_A, EAction::RELEASE, TerminalModifier::CTRL);
}

TEST(TerminalInput, KittyKeys)
{
	CTerminalInputParser Parser;
	Parser.SetKeyboardFlags(TerminalKeyboardFlag::ALL);
	std::vector<CTerminalEvent> vEvents = Parse(Parser, "\x1b[97;;97u\x1b[97;1:2;97u\x1b[97;1:3u");
	ASSERT_EQ(vEvents.size(), 5u);
	ExpectKey(vEvents[0], KEY_A, EAction::PRESS, 0);
	ExpectText(vEvents[1], "a");
	ExpectKey(vEvents[2], KEY_A, EAction::REPEAT, 0);
	ExpectText(vEvents[3], "a");
	ExpectKey(vEvents[4], KEY_A, EAction::RELEASE, 0);

	vEvents = Parse(Parser, "\x1b[97:65;2;65u\x1b[57441;2u\x1b[57441;1:3u\x1b[32;1:3u\x1b[27u\x1b[1;1:3D\x1b[57414u");
	ASSERT_EQ(vEvents.size(), 8u);
	ExpectKey(vEvents[0], KEY_A, EAction::PRESS, TerminalModifier::SHIFT);
	ExpectText(vEvents[1], "A");
	ExpectKey(vEvents[2], KEY_LSHIFT, EAction::PRESS, TerminalModifier::SHIFT);
	ExpectKey(vEvents[3], KEY_LSHIFT, EAction::RELEASE, 0);
	ExpectKey(vEvents[4], KEY_SPACE, EAction::RELEASE, 0);
	ExpectKey(vEvents[5], KEY_ESCAPE, EAction::PRESS, 0);
	ExpectKey(vEvents[6], KEY_LEFT, EAction::RELEASE, 0);
	ExpectKey(vEvents[7], KEY_KP_ENTER, EAction::PRESS, 0);
}

TEST(TerminalInput, KittyLayoutUsesPhysicalKey)
{
	CTerminalInputParser Parser;
	Parser.SetKeyboardFlags(TerminalKeyboardFlag::ALL);
	// Cyrillic letter on the key of the letter C
	const std::vector<CTerminalEvent> vEvents = Parse(Parser, "\x1b[1089::99;;1089u");
	ASSERT_EQ(vEvents.size(), 2u);
	ExpectKey(vEvents[0], KEY_C, EAction::PRESS, 0);
	ExpectText(vEvents[1], "с");
}

TEST(TerminalInput, KittyControlHasNoText)
{
	CTerminalInputParser Parser;
	Parser.SetKeyboardFlags(TerminalKeyboardFlag::ALL);
	const std::vector<CTerminalEvent> vEvents = Parse(Parser, "\x1b[99;5u");
	ASSERT_EQ(vEvents.size(), 1u);
	ExpectKey(vEvents[0], KEY_C, EAction::PRESS, TerminalModifier::CTRL);
}

TEST(TerminalInput, KittyCapsLockIsNotALetter)
{
	CTerminalInputParser Parser;
	Parser.SetKeyboardFlags(TerminalKeyboardFlag::ALL);
	EXPECT_TRUE(Parse(Parser, "\x1b[65u").empty());
	const std::vector<CTerminalEvent> vEvents = Parse(Parser, "\x1b[65;;65u\x1b[65;1:3u");
	ASSERT_EQ(vEvents.size(), 3u);
	ExpectKey(vEvents[0], KEY_A, EAction::PRESS, 0);
	ExpectText(vEvents[1], "A");
	ExpectKey(vEvents[2], KEY_A, EAction::RELEASE, 0);
}

TEST(TerminalInput, KittyWithoutAssociatedText)
{
	CTerminalInputParser Parser;
	Parser.SetKeyboardFlags(TerminalKeyboardFlag::DISAMBIGUATE | TerminalKeyboardFlag::EVENT_TYPES | TerminalKeyboardFlag::ALL_KEYS);
	const std::vector<CTerminalEvent> vEvents = Parse(Parser, "\x1b[97u\x1b[97:65;2u\x1b[97;5u\x1b[57441;2u");
	ASSERT_EQ(vEvents.size(), 6u);
	ExpectText(vEvents[1], "a");
	ExpectText(vEvents[3], "A");
	ExpectKey(vEvents[4], KEY_A, EAction::PRESS, TerminalModifier::CTRL);
	ExpectKey(vEvents[5], KEY_LSHIFT, EAction::PRESS, TerminalModifier::SHIFT);
}

TEST(TerminalInput, Mouse)
{
	std::vector<CTerminalEvent> vEvents = Parse("\x1b[<0;10;20M\x1b[<35;11;21M\x1b[<2;11;21m\x1b[<64;1;2M\x1b[<81;1;2M\x1b[<128;3;4M");
	ASSERT_EQ(vEvents.size(), 11u);
	EXPECT_EQ(vEvents[0].m_Type, EType::MOUSE_POSITION);
	EXPECT_EQ(vEvents[0].m_X, 10);
	EXPECT_EQ(vEvents[0].m_Y, 20);
	ExpectKey(vEvents[1], KEY_MOUSE_1, EAction::PRESS, 0);
	EXPECT_EQ(vEvents[2].m_Type, EType::MOUSE_POSITION);
	EXPECT_EQ(vEvents[2].m_X, 11);
	ExpectKey(vEvents[4], KEY_MOUSE_2, EAction::RELEASE, 0);
	ExpectKey(vEvents[6], KEY_MOUSE_WHEEL_UP, EAction::CLICK, 0);
	ExpectKey(vEvents[8], KEY_MOUSE_WHEEL_DOWN, EAction::CLICK, TerminalModifier::CTRL);
	ExpectKey(vEvents[10], KEY_MOUSE_4, EAction::PRESS, 0);
	EXPECT_FALSE(vEvents[0].m_NoButtons);
	EXPECT_TRUE(vEvents[2].m_NoButtons);
	EXPECT_FALSE(vEvents[3].m_NoButtons);
}

TEST(TerminalInput, MouseLeavesWindow)
{
	EXPECT_TRUE(Parse("\x1b[<288;5;5M").empty());
}

TEST(TerminalInput, Paste)
{
	CTerminalInputParser Parser;
	EXPECT_TRUE(Parse(Parser, "\x1b[200~hello\x1b[A").empty());
	EXPECT_TRUE(Parse(Parser, " world\x1b[20").empty());
	const std::vector<CTerminalEvent> vEvents = Parse(Parser, "1~b");
	ASSERT_EQ(vEvents.size(), 3u);
	EXPECT_EQ(vEvents[0].m_Type, EType::PASTE);
	EXPECT_EQ(vEvents[0].m_Text, "hello\x1b[A world");
	ExpectKey(vEvents[1], KEY_B, EAction::PRESS, 0);
}

TEST(TerminalInput, Replies)
{
	std::vector<CTerminalEvent> vEvents = Parse(
		"\x1b[?31u\x1b[?62;4;22c\x1b[0n\x1b[?2026;2$y\x1b[4;600;800t\x1b[6;18;9t"
		"\x1bP>|iTerm2 3.6.11\x1b\\\x1b_Gi=31;OK\x1b\\\x1b[I\x1b[O");
	ASSERT_EQ(vEvents.size(), 10u);
	EXPECT_EQ(vEvents[0].m_Type, EType::REPLY_KEYBOARD_FLAGS);
	EXPECT_EQ(vEvents[0].m_vValues, std::vector<int>({31}));
	EXPECT_EQ(vEvents[1].m_Type, EType::REPLY_DEVICE_ATTRIBUTES);
	EXPECT_EQ(vEvents[1].m_vValues, std::vector<int>({62, 4, 22}));
	EXPECT_EQ(vEvents[2].m_Type, EType::REPLY_STATUS);
	EXPECT_EQ(vEvents[3].m_Type, EType::REPLY_MODE);
	EXPECT_EQ(vEvents[3].m_vValues, std::vector<int>({2026, 2}));
	EXPECT_EQ(vEvents[4].m_Type, EType::REPLY_PIXEL_SIZE);
	EXPECT_EQ(vEvents[4].m_vValues, std::vector<int>({4, 600, 800}));
	EXPECT_EQ(vEvents[5].m_Type, EType::REPLY_CELL_SIZE);
	EXPECT_EQ(vEvents[5].m_vValues, std::vector<int>({6, 18, 9}));
	EXPECT_EQ(vEvents[6].m_Type, EType::REPLY_VERSION);
	EXPECT_EQ(vEvents[6].m_Text, "iTerm2 3.6.11");
	EXPECT_EQ(vEvents[7].m_Type, EType::REPLY_GRAPHICS);
	EXPECT_EQ(vEvents[7].m_Text, "i=31;OK");
	EXPECT_EQ(vEvents[8].m_Type, EType::FOCUS);
	EXPECT_EQ(vEvents[8].m_vValues, std::vector<int>({1}));
	EXPECT_EQ(vEvents[9].m_vValues, std::vector<int>({0}));
}

TEST(TerminalInput, ReplyScale)
{
	const std::vector<CTerminalEvent> vEvents = Parse("\x1b]1337;ReportCellSize=17.0;8.0;2.0\x1b\\\x1b]1337;ReportCellSize=17.0;8.0;1.5\x07");
	ASSERT_EQ(vEvents.size(), 2u);
	EXPECT_EQ(vEvents[0].m_Type, EType::REPLY_SCALE);
	EXPECT_EQ(vEvents[0].m_vValues, std::vector<int>({200}));
	EXPECT_EQ(vEvents[1].m_Type, EType::REPLY_SCALE);
	EXPECT_EQ(vEvents[1].m_vValues, std::vector<int>({150}));
}

static CTerminalCapabilities Capabilities(const char *pTerm, const char *pColorTerm, std::string_view Replies)
{
	CTerminalCapabilities Result;
	Result.DetectFromEnvironment(pTerm, pColorTerm, "");
	for(const CTerminalEvent &Event : Parse(Replies))
		Result.HandleReply(Event);
	return Result;
}

TEST(TerminalCapabilities, Names)
{
	CTerminalCapabilities Result = Capabilities("xterm-256color", "", "");
	EXPECT_EQ(Result.m_Blocks, ETerminalGraphics::QUADRANTS);
	EXPECT_EQ(Result.m_Colors, ETerminalColors::PALETTE);
	EXPECT_EQ(Capabilities("xterm-256color", "truecolor", "").m_Colors, ETerminalColors::TRUECOLOR);
	EXPECT_EQ(Capabilities("linux", "", "").m_Blocks, ETerminalGraphics::HALF_BLOCKS);
	EXPECT_EQ(Capabilities("alacritty", "", "").m_Blocks, ETerminalGraphics::SEXTANTS);

	Result = Capabilities("xterm-kitty", "", "\x1bP>|kitty(0.39.1)\x1b\\\x1b[?0u\x1b[?1016;2$y\x1b_Gi=31;OK\x1b\\");
	EXPECT_EQ(Result.Version(), 3901);
	EXPECT_EQ(Result.m_Blocks, ETerminalGraphics::SEXTANTS);
	EXPECT_EQ(Result.m_Colors, ETerminalColors::TRUECOLOR);
	EXPECT_TRUE(Result.m_PixelMouse);
	EXPECT_TRUE(Result.m_Images);
	EXPECT_FALSE(Result.m_SharedImages);
	EXPECT_TRUE(Capabilities("xterm-kitty", "", "\x1b_Gi=31;OK\x1b\\\x1b_Gi=32;OK\x1b\\").m_SharedImages);
	EXPECT_FALSE(Capabilities("xterm-kitty", "", "\x1b_Gi=31;OK\x1b\\\x1b_Gi=32;EBADF:failed\x1b\\").m_SharedImages);
	EXPECT_EQ(Capabilities("", "", "\x1bP>|kitty(0.51.1)\x1b\\").m_Blocks, ETerminalGraphics::OCTANTS);
	EXPECT_EQ(Capabilities("", "", "\x1bP>|foot(1.29.0)\x1b\\").m_Blocks, ETerminalGraphics::OCTANTS);
	EXPECT_EQ(Capabilities("", "", "\x1bP>|VTE(7600)\x1b\\").m_Blocks, ETerminalGraphics::SEXTANTS);
	EXPECT_EQ(Capabilities("", "", "\x1bP>|VTE(8500)\x1b\\").m_Blocks, ETerminalGraphics::OCTANTS);
}

TEST(TerminalCapabilities, Multiplexer)
{
	CTerminalCapabilities Result;
	Result.DetectFromEnvironment("screen.xterm-256color", "truecolor", "iTerm.app");
	EXPECT_TRUE(Result.IsMultiplexer());
	EXPECT_EQ(Result.m_Blocks, ETerminalGraphics::QUADRANTS);
	Result.DetectFromEnvironment("xterm-256color", "", "tmux");
	EXPECT_TRUE(Result.IsMultiplexer());
	Result.DetectFromEnvironment("xterm-256color", "", "iTerm.app");
	EXPECT_FALSE(Result.IsMultiplexer());
	EXPECT_EQ(Result.m_Blocks, ETerminalGraphics::SEXTANTS);
}

TEST(TerminalCapabilities, ITerm)
{
	CTerminalCapabilities Result = Capabilities("xterm-256color", "truecolor", "\x1bP>|iTerm2 3.6.11\x1b\\\x1b[?1016;4$y\x1b_Gi=31;OK\x1b\\\x1b]1337;ReportCellSize=17.0;8.0;2.0\x1b\\");
	EXPECT_EQ(Result.Version(), 30611);
	EXPECT_EQ(Result.m_Blocks, ETerminalGraphics::SEXTANTS);
	EXPECT_TRUE(Result.m_PixelMouse);
	EXPECT_FLOAT_EQ(Result.m_MouseScale, 2.0f);
	EXPECT_FALSE(Result.m_Images);
	EXPECT_TRUE(Capabilities("", "", "\x1bP>|iTerm2 3.7.3\x1b\\\x1b_Gi=31;OK\x1b\\").m_Images);
}

TEST(TerminalInput, GarbageIsSkipped)
{
	const std::vector<CTerminalEvent> vEvents = Parse("\x1b[999;999;999q\xff\x1b[\x01"
							  "a");
	ASSERT_FALSE(vEvents.empty());
	ExpectText(vEvents.back(), "a");
}

TEST(TerminalInput, UnterminatedStringDoesNotGrowForever)
{
	CTerminalInputParser Parser;
	const std::string Chunk(4096, 'x');
	EXPECT_TRUE(Parse(Parser, "\x1b]0;").empty());
	for(int i = 0; i < 20; i++)
		Parse(Parser, Chunk);
	Parse(Parser, "\x1b\\");
	const std::vector<CTerminalEvent> vEvents = Parse(Parser, "b");
	ASSERT_FALSE(vEvents.empty());
	ExpectText(vEvents.back(), "b");
}

// Presses the key at the times and returns when it was held, all times are in milliseconds
static std::string HeldTimes(CTerminalHeldKeys &HeldKeys, int Start, const std::vector<std::pair<int, int>> &vPresses, bool Hold, int ShownKey)
{
	std::string Result;
	std::vector<CTerminalHeldKeys::CChange> vChanges;
	size_t NumPresses = 0;
	for(int Time = 0; Time < 5000; Time++)
	{
		const std::chrono::milliseconds Now(Start + Time);
		HeldKeys.Update(Now, vChanges);
		for(; NumPresses < vPresses.size() && vPresses[NumPresses].first == Time; NumPresses++)
		{
			const int Key = vPresses[NumPresses].second;
			HeldKeys.Press(Key, Now, vChanges);
			if(Hold && Key != KEY_SPACE && !vChanges.empty() && vChanges.back() == CTerminalHeldKeys::CChange{Key, CTerminalHeldKeys::EAction::PRESS})
				HeldKeys.Hold(Key);
		}
		for(const CTerminalHeldKeys::CChange &Change : vChanges)
		{
			if(Change.m_Key != ShownKey || Change.m_Action == CTerminalHeldKeys::EAction::REPEAT)
				continue;
			Result += Change.m_Action == CTerminalHeldKeys::EAction::PRESS ? (Result.empty() ? "" : " ") : "-";
			Result += std::to_string(Time);
		}
		vChanges.clear();
	}
	return Result;
}

static std::vector<std::pair<int, int>> RepeatedKey(int Key, int Delay, int Interval, int End)
{
	std::vector<std::pair<int, int>> vPresses = {{0, Key}};
	for(int Time = Delay; Time < End; Time += Interval)
		vPresses.emplace_back(Time, Key);
	return vPresses;
}

TEST(TerminalHeldKeys, ShortPress)
{
	CTerminalHeldKeys HeldKeys;
	EXPECT_EQ(HeldTimes(HeldKeys, 0, {{0, KEY_SPACE}, {180, KEY_SPACE}, {600, KEY_SPACE}}, true, KEY_SPACE), "0-60 180-240 600-660");
}

TEST(TerminalHeldKeys, TapToHoldAndRelease)
{
	CTerminalHeldKeys HeldKeys;
	EXPECT_EQ(HeldTimes(HeldKeys, 0, {{0, KEY_D}, {1000, KEY_D}, {1500, KEY_D}, {1900, KEY_D}}, true, KEY_D), "0-1000 1500-1900");
	EXPECT_EQ(HeldTimes(HeldKeys, 10000, {{0, KEY_D}, {200, KEY_A}, {1000, KEY_D}}, true, KEY_D), "0-1000");
}

TEST(TerminalHeldKeys, RepeatedKeyIsReleased)
{
	for(const auto &[Delay, Interval] : {std::pair(375, 90), std::pair(250, 33), std::pair(660, 40), std::pair(225, 25), std::pair(500, 92)})
	{
		SCOPED_TRACE(Delay);
		CTerminalHeldKeys HeldKeys;
		const std::vector<std::pair<int, int>> vPresses = RepeatedKey(KEY_D, Delay, Interval, 2000);
		// The delay is not known yet, so the first repeat looks like another press
		const std::string First = HeldTimes(HeldKeys, 0, vPresses, true, KEY_D);
		EXPECT_EQ(First.substr(0, First.rfind('-')), "0-" + std::to_string(Delay) + " " + std::to_string(Delay + Interval));

		const std::string Second = HeldTimes(HeldKeys, 10000, vPresses, true, KEY_D);
		EXPECT_EQ(Second.substr(0, 2), "0-");
		const int Released = std::stoi(Second.substr(2));
		EXPECT_GT(Released, vPresses.back().first + Interval);
		EXPECT_LE(Released, vPresses.back().first + 130);
		EXPECT_EQ(Second.find(' '), std::string::npos);
	}
}

TEST(TerminalHeldKeys, OtherKeyStopsRepeats)
{
	CTerminalHeldKeys HeldKeys;
	std::vector<std::pair<int, int>> vPresses = RepeatedKey(KEY_D, 250, 33, 1000);
	HeldTimes(HeldKeys, 0, vPresses, true, KEY_D);
	vPresses.emplace_back(vPresses.back().first + 20, KEY_SPACE);
	vPresses.emplace_back(2000, KEY_D);
	EXPECT_EQ(HeldTimes(HeldKeys, 10000, vPresses, true, KEY_D), "0-2000");
}

TEST(TerminalHeldKeys, LateRepeat)
{
	CTerminalHeldKeys HeldKeys;
	HeldTimes(HeldKeys, 0, RepeatedKey(KEY_D, 250, 33, 1000), true, KEY_D);

	std::vector<std::pair<int, int>> vPresses = {{0, KEY_D}, {250, KEY_D}, {283, KEY_D}};
	for(const int Gap : {110, 0, 33, 33, 110, 0, 33, 110})
		vPresses.emplace_back(vPresses.back().first + Gap, KEY_D);
	const std::string Times = HeldTimes(HeldKeys, 10000, vPresses, true, KEY_D);
	EXPECT_EQ(std::count(Times.begin(), Times.end(), ' '), 1) << Times;
}

TEST(TerminalUnicode, Width)
{
	EXPECT_EQ(UnicodeWidth('a'), 1);
	EXPECT_EQ(UnicodeWidth('\n'), 0);
	EXPECT_EQ(UnicodeWidth(0xE9), 1); // latin small letter e with acute
	EXPECT_EQ(UnicodeWidth(0x301), 0); // combining acute accent
	EXPECT_EQ(UnicodeWidth(0x434), 1); // cyrillic small letter de
	EXPECT_EQ(UnicodeWidth(0x4E00), 2); // cjk unified ideograph
	EXPECT_EQ(UnicodeWidth(0xAC00), 2); // hangul syllable ga
	EXPECT_EQ(UnicodeWidth(0x3042), 2); // hiragana letter a
	EXPECT_EQ(UnicodeWidth(0x1F600), 2); // grinning face
	EXPECT_EQ(UnicodeWidth(0x2580), 1); // upper half block
	EXPECT_EQ(UnicodeWidth(0x2500), 1); // box drawings light horizontal
	EXPECT_EQ(UnicodeWidth(0x1FB00), 1); // block sextant-1
	EXPECT_EQ(UnicodeWidth(0x1CD00), 1); // block octant-3
	EXPECT_EQ(UnicodeWidth(0x200B), 0); // zero width space
	EXPECT_EQ(UnicodeWidth(0x20ABC), 2); // cjk extension b
	EXPECT_TRUE(UnicodeIsCombining(0x301));
	EXPECT_FALSE(UnicodeIsCombining('\n'));
}

TEST(TerminalUnicode, Control)
{
	EXPECT_TRUE(UnicodeIsControl('\0'));
	EXPECT_TRUE(UnicodeIsControl(0x1B)); // escape
	EXPECT_TRUE(UnicodeIsControl(0x7F)); // delete
	EXPECT_TRUE(UnicodeIsControl(0x9B)); // control sequence introducer
	EXPECT_TRUE(UnicodeIsControl(0x9F)); // application program command
	EXPECT_FALSE(UnicodeIsControl(' '));
	EXPECT_FALSE(UnicodeIsControl('~'));
	EXPECT_FALSE(UnicodeIsControl(0xA0)); // no-break space
}

TEST(TerminalCells, BlockCharacters)
{
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::HALF_BLOCKS, 0b01), U'▀');
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::HALF_BLOCKS, 0b10), U'▄');
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::QUADRANTS, 0b0001), U'▘');
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::QUADRANTS, 0b1001), U'▚');
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::SEXTANTS, 0b000001), (char32_t)0x1FB00);
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::SEXTANTS, 0b010101), U'▌');
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::SEXTANTS, 0b111110), (char32_t)0x1FB3B);
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::OCTANTS, 0b00000100), (char32_t)0x1CD00);
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::OCTANTS, 0b11111110), (char32_t)0x1CDE5);
	EXPECT_EQ(CTerminalBlocks::Character(ETerminalGraphics::OCTANTS, 0b01010101), U'▌');

	for(const ETerminalGraphics Blocks : {ETerminalGraphics::HALF_BLOCKS, ETerminalGraphics::QUADRANTS, ETerminalGraphics::SEXTANTS, ETerminalGraphics::OCTANTS})
	{
		const int NumPatterns = 1 << CTerminalBlocks::NumPixels(Blocks);
		std::set<char32_t> Characters;
		int NumMissing = 0;
		for(int Pattern = 0; Pattern < NumPatterns; Pattern++)
		{
			const char32_t Character = CTerminalBlocks::Character(Blocks, Pattern);
			if(Character == 0)
			{
				NumMissing++;
				EXPECT_NE(CTerminalBlocks::Character(Blocks, Pattern ^ (NumPatterns - 1)), 0u);
			}
			else
			{
				EXPECT_TRUE(Characters.insert(Character).second) << Pattern;
			}
		}
		EXPECT_EQ(NumMissing, Blocks == ETerminalGraphics::OCTANTS ? 6 : 0);
		EXPECT_EQ(CTerminalBlocks::Character(Blocks, 0), U' ');
		EXPECT_EQ(CTerminalBlocks::Character(Blocks, NumPatterns - 1), U'█');
	}
}

static constexpr uint32_t RED = 0x0000FF;
static constexpr uint32_t GREEN = 0x00FF00;
static constexpr uint32_t BLUE = 0xFF0000;

TEST(TerminalCells, TwoColorsAreExact)
{
	CTerminalCell Cell;
	const uint32_t aPixels[] = {BLUE, RED, RED, BLUE, BLUE, BLUE, RED, RED};
	Cell.SetPixels(aPixels, 8);
	ASSERT_TRUE(Cell.IsBlock());
	for(int i = 0; i < 8; i++)
		EXPECT_EQ(((Cell.Pattern() >> i) & 1) != 0 ? Cell.m_Foreground : Cell.m_Background, aPixels[i]);
}

TEST(TerminalCells, FlatCellIsEmptyPattern)
{
	CTerminalCell Cell;
	const uint32_t aPixels[] = {0x101010, 0x111111, 0x101010, 0x101110};
	Cell.SetPixels(aPixels, 4);
	EXPECT_EQ(Cell.Pattern(), 0);
	EXPECT_EQ(Cell.m_Background, Cell.m_Foreground);
}

TEST(TerminalCells, PaletteColor)
{
	EXPECT_EQ(CTerminalCellEncoder::PaletteColor(0x000000), 16);
	EXPECT_EQ(CTerminalCellEncoder::PaletteColor(0xFFFFFF), 231);
	EXPECT_EQ(CTerminalCellEncoder::PaletteColor(RED), 196);
	EXPECT_EQ(CTerminalCellEncoder::PaletteColor(GREEN), 46);
	EXPECT_EQ(CTerminalCellEncoder::PaletteColor(BLUE), 21);
	EXPECT_EQ(CTerminalCellEncoder::PaletteColor(0x9E9E9E), 247);
	EXPECT_EQ(CTerminalCellEncoder::PaletteColor(0x346EA1), 130); // keeps the hue of brown
}

// Minimal interpreter for the sequences that are created by the encoder
class CTestScreen
{
public:
	class CCell
	{
	public:
		std::string m_Text = " ";
		std::string m_Foreground;
		std::string m_Background;
		bool m_Bold = false;
	};

	int m_Columns;
	int m_X = 0;
	int m_Y = 0;
	bool m_CursorVisible = true;
	CCell m_Style;
	std::vector<CCell> m_vCells;

	CTestScreen(int Columns, int Rows) :
		m_Columns(Columns), m_vCells((size_t)Columns * Rows) {}

	const CCell &Cell(int X, int Y) const { return m_vCells[(size_t)Y * m_Columns + X]; }

	void HandleStyle(const std::vector<std::string> &vParameters)
	{
		for(size_t i = 0; i < vParameters.size(); i++)
		{
			const std::string &Parameter = vParameters[i];
			if(Parameter == "0")
				m_Style = CCell();
			else if(Parameter == "1")
				m_Style.m_Bold = true;
			else if(Parameter == "22")
				m_Style.m_Bold = false;
			else if(Parameter == "39")
				m_Style.m_Foreground = "default";
			else if(Parameter == "49")
				m_Style.m_Background = "default";
			else if(Parameter == "38" || Parameter == "48")
			{
				ASSERT_EQ(vParameters.at(i + 1), "2");
				(Parameter == "38" ? m_Style.m_Foreground : m_Style.m_Background) = vParameters.at(i + 2) + "," + vParameters.at(i + 3) + "," + vParameters.at(i + 4);
				i += 4;
			}
			else
				FAIL() << "Unknown style " << Parameter;
		}
	}

	void Write(const std::string &Output)
	{
		size_t Position = 0;
		while(Position < Output.size())
		{
			if(Output[Position] == '\x1b')
			{
				ASSERT_EQ(Output.at(Position + 1), '[');
				Position += 2;
				std::vector<std::string> vParameters(1);
				while(Output.at(Position) < 0x40)
				{
					if(Output[Position] == ';')
						vParameters.emplace_back();
					else
						vParameters.back() += Output[Position];
					Position++;
				}
				const char Final = Output[Position++];
				if(Final == 'm')
				{
					HandleStyle(vParameters);
				}
				else if(Final == 'H')
				{
					m_Y = std::stoi(vParameters.at(0)) - 1;
					m_X = std::stoi(vParameters.at(1)) - 1;
				}
				else if(Final == 'C')
				{
					m_X += vParameters.at(0).empty() ? 1 : std::stoi(vParameters[0]);
				}
				else if((Final == 'h' || Final == 'l') && vParameters.at(0) == "?25")
				{
					m_CursorVisible = Final == 'h';
				}
				else
				{
					FAIL() << "Unknown sequence " << Final;
				}
				continue;
			}
			const unsigned char First = Output[Position];
			const int Length = First >= 0xF0 ? 4 : (First >= 0xE0 ? 3 : (First >= 0xC0 ? 2 : 1));
			CCell &Cell = m_vCells.at((size_t)m_Y * m_Columns + m_X);
			Cell = m_Style;
			Cell.m_Text = Output.substr(Position, Length);
			Position += Length;
			m_X++;
		}
	}
};

static CTerminalCell TextCell(char32_t Character, uint32_t Foreground, uint32_t Background)
{
	CTerminalCell Cell;
	Cell.m_Char = Character;
	Cell.m_Foreground = Foreground;
	Cell.m_Background = Background;
	return Cell;
}

static CTerminalCell BlockCell(int Pattern, uint32_t Foreground, uint32_t Background)
{
	return TextCell(CTerminalCell::BLOCK_FLAG | Pattern, Foreground, Background);
}

TEST(TerminalCells, EncodeWritesOnlyChanges)
{
	std::vector<CTerminalCell> vCells(12, BlockCell(0, 0, 0));
	vCells[1] = TextCell('x', RED, GREEN);
	vCells[5] = BlockCell(0b01, BLUE, RED);
	CTerminalCellEncoder Encoder;
	Encoder.SetSize(4, 3);
	CTestScreen Screen(4, 3);

	std::string Output;
	Encoder.Encode(vCells.data(), 0, Output);
	EXPECT_EQ(Encoder.NumChangedCells(), 12);
	Screen.Write(Output);
	EXPECT_EQ(Screen.Cell(1, 0).m_Text, "x");
	EXPECT_EQ(Screen.Cell(1, 0).m_Foreground, "255,0,0");
	EXPECT_EQ(Screen.Cell(1, 0).m_Background, "0,255,0");
	EXPECT_EQ(Screen.Cell(2, 0).m_Text, " ");
	EXPECT_EQ(Screen.Cell(2, 0).m_Background, "0,0,0");

	Output.clear();
	Encoder.Encode(vCells.data(), 0, Output);
	EXPECT_EQ(Output, "");
	EXPECT_EQ(Encoder.NumChangedCells(), 0);

	vCells[10] = TextCell('y', RED, 0);
	vCells[10].m_Attributes = TerminalAttribute::BOLD;
	Encoder.Encode(vCells.data(), 0, Output);
	EXPECT_EQ(Encoder.NumChangedCells(), 1);
	Screen.Write(Output);
	EXPECT_EQ(Screen.Cell(2, 2).m_Text, "y");
	EXPECT_TRUE(Screen.Cell(2, 2).m_Bold);

	vCells[11] = TextCell('z', RED, 0);
	Output.clear();
	Encoder.Encode(vCells.data(), 0, Output);
	Screen.Write(Output);
	EXPECT_EQ(Screen.Cell(3, 2).m_Text, "z");
	EXPECT_FALSE(Screen.Cell(3, 2).m_Bold);
}

TEST(TerminalCells, EncodeEverythingAfterInvalidate)
{
	const std::vector<CTerminalCell> vCells(12, TextCell('x', RED, GREEN));
	CTerminalCellEncoder Encoder;
	Encoder.SetSize(4, 3);
	std::string Output;
	Encoder.Encode(vCells.data(), 0, Output);

	Encoder.Invalidate();
	Output.clear();
	Encoder.Encode(vCells.data(), 0, Output);
	CTestScreen Screen(4, 3);
	Screen.Write(Output);
	for(int y = 0; y < 3; y++)
	{
		for(int x = 0; x < 4; x++)
		{
			EXPECT_EQ(Screen.Cell(x, y).m_Text, "x");
			EXPECT_EQ(Screen.Cell(x, y).m_Background, "0,255,0");
		}
	}
}

TEST(TerminalCells, EncodeSwapsColorsOfBlocks)
{
	std::vector<CTerminalCell> vCells = {BlockCell(0b01, RED, BLUE), BlockCell(0b01, BLUE, RED)};
	CTerminalCellEncoder Encoder;
	Encoder.SetSize(2, 1);
	std::string Output;
	Encoder.Encode(vCells.data(), 0, Output);
	CTestScreen Screen(2, 1);
	Screen.Write(Output);
	EXPECT_EQ(Screen.Cell(0, 0).m_Text, "▀");
	EXPECT_EQ(Screen.Cell(1, 0).m_Text, "▄");
	EXPECT_EQ(Screen.Cell(1, 0).m_Foreground, "255,0,0");
	EXPECT_EQ(Screen.Cell(1, 0).m_Background, "0,0,255");
}

TEST(TerminalCells, EncodeFlatCellsAsBackground)
{
	std::vector<CTerminalCell> vCells = {BlockCell(0b01, RED, BLUE), BlockCell(0b00, BLUE, RED), BlockCell(0b11, RED, BLUE)};
	CTerminalCellEncoder Encoder;
	Encoder.SetSize(3, 1);
	std::string Output;
	Encoder.Encode(vCells.data(), 0, Output);
	CTestScreen Screen(3, 1);
	Screen.Write(Output);
	for(const int x : {1, 2})
	{
		EXPECT_EQ(Screen.Cell(x, 0).m_Text, " ");
		EXPECT_EQ(Screen.Cell(x, 0).m_Background, "255,0,0");
	}
}

TEST(TerminalCells, EncodeOnlyAvailableBlocks)
{
	CTerminalCellEncoder Encoder;
	Encoder.SetGraphics(ETerminalGraphics::OCTANTS);
	Encoder.SetSize(1, 1);
	for(int Pattern = 1; Pattern < 255; Pattern++)
	{
		for(const bool Swap : {false, true})
		{
			CTerminalCell Cell = BlockCell(Pattern, Swap ? BLUE : RED, Swap ? RED : BLUE);
			Encoder.Invalidate();
			std::string Output;
			Encoder.Encode(&Cell, 0, Output);
			CTestScreen Screen(1, 1);
			Screen.Write(Output);

			const bool Inverted = Screen.Cell(0, 0).m_Foreground == (Swap ? "255,0,0" : "0,0,255");
			const char *pText = Screen.Cell(0, 0).m_Text.c_str();
			const char32_t Character = str_utf8_decode(&pText);
			EXPECT_NE(Character, 0u) << Pattern;
			EXPECT_EQ(Character, CTerminalBlocks::Character(ETerminalGraphics::OCTANTS, Inverted ? Pattern ^ 255 : Pattern)) << Pattern;
		}
	}
}

TEST(TerminalCells, EncodeTolerance)
{
	CTerminalCell Cell = BlockCell(0, 0x202020, 0x202020);
	CTerminalCellEncoder Encoder;
	Encoder.SetSize(1, 1);
	std::string Output;
	Encoder.Encode(&Cell, 4, Output);
	Output.clear();
	Cell = BlockCell(0, 0x222222, 0x222222);
	Encoder.Encode(&Cell, 4, Output);
	EXPECT_EQ(Output, "");
	Encoder.Encode(&Cell, 0, Output);
	EXPECT_EQ(Output, "\x1b[1;1H\x1b[48;2;34;34;34m ");
}

TEST(TerminalCells, EncodeTextCursor)
{
	std::vector<CTerminalCell> vCells(4, BlockCell(0, 0, 0));
	CTerminalCellEncoder Encoder;
	Encoder.SetSize(2, 2);
	CTestScreen Screen(2, 2);
	const auto &&Update = [&]() {
		std::string Output;
		Encoder.Encode(vCells.data(), 0, Output);
		Screen.Write(Output);
		return !Output.empty();
	};
	EXPECT_TRUE(Update());
	EXPECT_FALSE(Screen.m_CursorVisible);

	vCells[1].m_Attributes = TerminalAttribute::CURSOR;
	EXPECT_TRUE(Update());
	EXPECT_TRUE(Screen.m_CursorVisible);
	EXPECT_EQ(Screen.m_X, 1);
	EXPECT_EQ(Screen.m_Y, 0);
	EXPECT_FALSE(Update());

	vCells[2] = TextCell('x', RED, 0);
	EXPECT_TRUE(Update());
	EXPECT_EQ(Screen.Cell(0, 1).m_Text, "x");
	EXPECT_EQ(Screen.m_X, 1);
	EXPECT_EQ(Screen.m_Y, 0);

	vCells[1].m_Attributes = 0;
	EXPECT_TRUE(Update());
	EXPECT_FALSE(Screen.m_CursorVisible);
}

TEST(TerminalCells, EncodeWideCharacters)
{
	std::vector<CTerminalCell> vCells(4, BlockCell(0, 0, 0));
	vCells[1] = TextCell(0x4E00, RED, 0);
	vCells[1].m_Attributes = TerminalAttribute::WIDE_HEAD;
	vCells[2] = TextCell(0, RED, 0);
	vCells[2].m_Attributes = TerminalAttribute::WIDE_TAIL;
	CTerminalCellEncoder Encoder;
	Encoder.SetSize(4, 1);
	std::string Output;
	Encoder.Encode(vCells.data(), 0, Output);
	// The width is not reliable, so the cursor is moved for the next cell
	EXPECT_NE(Output.find("一\x1b[1;4H "), std::string::npos);

	// Replacing one half of the character must also update the other half
	vCells[1] = BlockCell(0, 0, 0);
	vCells[2] = BlockCell(0, 0, 0);
	Output.clear();
	Encoder.Encode(vCells.data(), 0, Output);
	EXPECT_EQ(Encoder.NumChangedCells(), 2);
}
