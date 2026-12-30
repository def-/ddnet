#include "terminal.h"

#include "unicode_width.h"

#include <base/detect.h>
#include <base/lock.h>
#include <base/log.h>
#include <base/mem.h>
#include <base/str.h>
#include <base/thread.h>
#include <base/time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <iterator>
#include <utility>

using namespace std::chrono_literals;

class CTerminalFeatures
{
public:
	const char *m_pName;
	int m_MinVersion;
	ETerminalGraphics m_Blocks;
};

// Terminals that draw the characters without gaps and independently of the font
static constexpr CTerminalFeatures TERMINAL_FEATURES[] = {
	{"alacritty", 0, ETerminalGraphics::SEXTANTS},
	{"foot", 12000, ETerminalGraphics::OCTANTS},
	{"foot", 0, ETerminalGraphics::SEXTANTS},
	{"ghostty", 10200, ETerminalGraphics::OCTANTS},
	{"ghostty", 0, ETerminalGraphics::SEXTANTS},
	{"iTerm", 0, ETerminalGraphics::SEXTANTS},
	{"kitty", 4000, ETerminalGraphics::OCTANTS},
	{"kitty", 0, ETerminalGraphics::SEXTANTS},
	{"Konsole", 0, ETerminalGraphics::SEXTANTS},
	{"linux", 0, ETerminalGraphics::HALF_BLOCKS},
	{"VTE", 78000000, ETerminalGraphics::OCTANTS},
	{"VTE", 0, ETerminalGraphics::SEXTANTS},
	{"WezTerm", 0, ETerminalGraphics::SEXTANTS},
	{"Windows Terminal", 0, ETerminalGraphics::SEXTANTS},
};

bool CTerminalCapabilities::Is(const char *pName) const
{
	return str_startswith_nocase(m_Name.c_str(), pName) != nullptr;
}

int CTerminalCapabilities::Version() const
{
	int Result = 0;
	int NumParts = 0;
	// The name can also contain digits
	const size_t Separator = m_Name.find_first_of(" (");
	const char *pCurrent = Separator != std::string::npos ? &m_Name.c_str()[Separator + 1] : "";
	while(NumParts < 3)
	{
		int Part = 0;
		for(; *pCurrent >= '0' && *pCurrent <= '9'; pCurrent++)
			Part = std::min(Part * 10 + (*pCurrent - '0'), 9999);
		Result = Result * 100 + Part;
		NumParts++;
		if(*pCurrent == '.')
			pCurrent++;
	}
	return Result;
}

void CTerminalCapabilities::DetectFromName()
{
	const int Version = this->Version();
	for(const CTerminalFeatures &Features : TERMINAL_FEATURES)
	{
		if(Is(Features.m_pName) && Version >= Features.m_MinVersion)
		{
			m_Blocks = Features.m_Blocks;
			if(m_Blocks != ETerminalGraphics::HALF_BLOCKS)
				m_Colors = ETerminalColors::TRUECOLOR;
			break;
		}
	}
	// The terminal always claims that this mode cannot be enabled
	if(Is("iTerm2 "))
		m_PixelMouse = true;
}

void CTerminalCapabilities::DetectFromEnvironment(const char *pTerm, const char *pColorTerm, const char *pTermProgram)
{
	m_Name = pTerm;
	// Screen keeps the variable of the terminal that it is started in
	if(pTermProgram[0] != '\0' && !IsMultiplexer())
		m_Name = pTermProgram;
	if(str_comp_nocase(pColorTerm, "truecolor") == 0 || str_comp_nocase(pColorTerm, "24bit") == 0 || str_find(pTerm, "direct") != nullptr)
		m_Colors = ETerminalColors::TRUECOLOR;
	DetectFromName();
}

void CTerminalCapabilities::HandleReply(const CTerminalEvent &Event)
{
	switch(Event.m_Type)
	{
	case CTerminalEvent::EType::REPLY_VERSION:
		m_Name = Event.m_Text;
		DetectFromName();
		break;
	case CTerminalEvent::EType::REPLY_SCALE:
		if(Event.m_vValues[0] > 0)
			m_MouseScale = Event.m_vValues[0] / 100.0f;
		break;
	case CTerminalEvent::EType::REPLY_KEYBOARD_FLAGS:
		m_KeyboardFlags = Event.m_vValues[0];
		m_Colors = ETerminalColors::TRUECOLOR;
		break;
	case CTerminalEvent::EType::REPLY_MODE:
		if(Event.m_vValues[0] == 1016 && !Is("iTerm2 "))
			m_PixelMouse = Event.m_vValues[1] != 0 && Event.m_vValues[1] != 4;
		break;
	case CTerminalEvent::EType::REPLY_GRAPHICS:
		// iTerm2 before 3.7.3 never frees the memory of replaced images
		if(Event.m_Text.find(";OK") != std::string::npos && !(Is("iTerm2 ") && Version() < 30703))
		{
			m_Images = true;
			m_SharedImages |= Event.m_Text.find("i=32") != std::string::npos;
		}
		break;
	default:
		break;
	}
}

#if defined(CONF_FAMILY_UNIX) && !defined(CONF_PLATFORM_ANDROID) && !defined(CONF_PLATFORM_IOS) && !defined(CONF_PLATFORM_EMSCRIPTEN)

#include <fcntl.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <termios.h>
#include <unistd.h>
#include <zlib.h>

#include <cerrno>
#include <csignal>
#include <cstdlib>

static constexpr std::string_view QUERIES =
	"\x1b[>q" // name and version
	"\x1b[?u" // keyboard flags
	"\x1b[?1016$p" // mouse positions in pixels
	"\x1b[14t" // size of the text area in pixels
	"\x1b[16t" // size of a cell in pixels
	"\x1b[c"; // every terminal replies to this one, so it marks the end of the replies
static constexpr std::string_view IMAGE_QUERY = "\x1b_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\x1b\\";

static constexpr std::string_view ENTER_SEQUENCE =
	"\x1b[22;0t" // save the title
	"\x1b[?1049h" // alternate screen
	"\x1b[?25l" // hide the cursor
	"\x1b[?7l" // no automatic line breaks
	"\x1b[?1003h\x1b[?1006h" // mouse
	"\x1b[?1004h" // focus
	"\x1b[?2004h" // paste
	"\x1b[>31u\x1b[?u" // keyboard
	"\x1b[0m\x1b[2J";

static constexpr std::string_view LEAVE_SEQUENCE =
	"\x1b\\\x1b[?2026l"
	"\x1b[<u"
	"\x1b[?2004l"
	"\x1b[?1004l"
	"\x1b[?1016l\x1b[?1006l\x1b[?1003l"
	"\x1b[?7h"
	"\x1b[0m\x1b[2J"
	"\x1b[?1049l"
	"\x1b[?25h"
	"\x1b[23;0t";

static constexpr std::string_view IMAGE_DELETE_SEQUENCE = "\x1b_Ga=d,d=I,i=1,q=2\x1b\\";
static constexpr std::string_view POINTER_CROSSHAIR_SEQUENCE = "\x1b]22;crosshair\x1b\\";
static constexpr std::string_view POINTER_DEFAULT_SEQUENCE = "\x1b]22;\x1b\\";
static constexpr std::string_view SCALE_QUERY = "\x1b]1337;ReportCellSize\x1b\\";
// Holding shift must not disable the reports of the mouse buttons
static constexpr std::string_view SHIFT_ENTER_SEQUENCE = "\x1b[>1s";
static constexpr std::string_view SHIFT_LEAVE_SEQUENCE = "\x1b[>0s";

static constexpr int CRASH_SIGNALS[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT, SIGTRAP};
static constexpr std::chrono::nanoseconds QUERY_TIMEOUT = 1500ms;
static constexpr std::chrono::nanoseconds REPLY_TIMEOUT = 1000ms;
static constexpr int ESCAPE_TIMEOUT_MILLISECONDS = 30;
static constexpr int DISCARD_TIMEOUT_MILLISECONDS = 1000;
static constexpr ivec2 DEFAULT_CELL_SIZE = ivec2(10, 20);

// The signal handlers can only access global variables
static std::atomic<int> gs_Terminal = -1;
static std::atomic<int> gs_SignalPipe = -1;
static std::atomic<bool> gs_Images = false;
static std::atomic<bool> gs_ShiftReports = false;
static termios gs_OriginalMode;
static int gs_OriginalStdout = -1;
static int gs_OriginalStderr = -1;
static struct sigaction gs_aOriginalCrashActions[std::size(CRASH_SIGNALS)];
// More than the number of frames that can be on the way to the terminal, which deletes the images after it read them
static char gs_aaSharedImages[16][32];

static void WriteBlocking(int File, std::string_view Data)
{
	int NumFailures = 0;
	while(!Data.empty() && NumFailures < 100)
	{
		const ssize_t Written = write(File, Data.data(), Data.size());
		if(Written > 0)
		{
			Data.remove_prefix(Written);
			NumFailures = 0;
			continue;
		}
		if(Written < 0 && errno != EAGAIN && errno != EINTR)
			return;
		pollfd Poll = {File, POLLOUT, 0};
		poll(&Poll, 1, 10);
		NumFailures++;
	}
}

// The replies to the last queries and the releases of keys would otherwise be read by the shell
static void DiscardInput(int File)
{
	static constexpr std::string_view REPLY_BEGIN = "\x1b[?";
	WriteBlocking(File, "\x1b[c");
	size_t Position = 0;
	pollfd Poll = {File, POLLIN, 0};
	while(poll(&Poll, 1, DISCARD_TIMEOUT_MILLISECONDS) > 0)
	{
		char aBuffer[256];
		const ssize_t Size = read(File, aBuffer, sizeof(aBuffer));
		if(Size <= 0)
			return;
		for(const char Character : std::string_view(aBuffer, Size))
		{
			if(Position == REPLY_BEGIN.size())
			{
				if(Character == 'c')
					return;
				if((Character >= '0' && Character <= '9') || Character == ';')
					continue;
				Position = 0;
			}
			Position = Character == REPLY_BEGIN[Position] ? Position + 1 : 0;
		}
	}
}

static void RestoreTerminal()
{
	const int Terminal = gs_Terminal.exchange(-1);
	if(Terminal < 0)
		return;
	if(gs_Images)
	{
		WriteBlocking(Terminal, IMAGE_DELETE_SEQUENCE);
		for(const char *pName : gs_aaSharedImages)
			shm_unlink(pName);
	}
	if(gs_ShiftReports)
		WriteBlocking(Terminal, SHIFT_LEAVE_SEQUENCE);
	WriteBlocking(Terminal, POINTER_DEFAULT_SEQUENCE);
	WriteBlocking(Terminal, LEAVE_SEQUENCE);
	DiscardInput(Terminal);
	tcsetattr(Terminal, TCSAFLUSH, &gs_OriginalMode);
	if(gs_OriginalStdout >= 0)
		dup2(gs_OriginalStdout, STDOUT_FILENO);
	if(gs_OriginalStderr >= 0)
		dup2(gs_OriginalStderr, STDERR_FILENO);
}

static void HandleCrashSignal(int Signal)
{
	RestoreTerminal();
	for(size_t i = 0; i < std::size(CRASH_SIGNALS); i++)
	{
		if(CRASH_SIGNALS[i] == Signal)
			sigaction(Signal, &gs_aOriginalCrashActions[i], nullptr);
	}
	raise(Signal);
}

static void HandleSignal(int Signal)
{
	const int PreviousError = errno;
	const char Data = (char)Signal;
	[[maybe_unused]] const ssize_t Written = write(gs_SignalPipe, &Data, 1);
	errno = PreviousError;
}

class CTerminal : public IEngineTerminal
{
	int m_File = -1;
	int m_aSignalPipe[2] = {-1, -1};
	termios m_RawMode;
	bool m_AllowImages = false;
	std::atomic<bool> m_Active = false;

	CTerminalCapabilities m_Capabilities;
	CTerminalInputParser m_Parser;
	int m_Columns = 0;
	int m_Rows = 0;
	ivec2 m_CellSize = DEFAULT_CELL_SIZE;
	ivec2 m_ReportedCellSize = ivec2(0, 0);
	bool m_Offscreen = false;
	std::atomic<ETerminalGraphics> m_Graphics = ETerminalGraphics::HALF_BLOCKS;
	std::atomic<ETerminalColors> m_Colors = ETerminalColors::PALETTE;
	size_t m_NextSharedImage = 0;

	void *m_pThread = nullptr;
	std::atomic<bool> m_Shutdown = false;
	std::atomic<bool> m_QuitRequested = false;
	int m_TypedCharacter = 0;
	std::atomic<bool> m_Focused = true;
	std::atomic<bool> m_SizeChanged = true;
	std::atomic<bool> m_Invalidated = true;

	CLock m_Lock;
	std::vector<CTerminalEvent> m_vEvents GUARDED_BY(m_Lock);
	std::string m_Title GUARDED_BY(m_Lock);
	ETerminalPointer m_Pointer GUARDED_BY(m_Lock) = ETerminalPointer::DEFAULT;
	std::string m_Output GUARDED_BY(m_Lock);
	size_t m_OutputPosition GUARDED_BY(m_Lock) = 0;
	std::deque<std::chrono::nanoseconds> m_FrameTimes GUARDED_BY(m_Lock);
	std::chrono::nanoseconds m_FrameInterval GUARDED_BY(m_Lock) = 16ms;
	std::chrono::nanoseconds m_MinLatency GUARDED_BY(m_Lock) = 1s;
	bool m_ReportsStatus GUARDED_BY(m_Lock) = true;

	static void ThreadFunction(void *pUser) NO_THREAD_SAFETY_ANALYSIS { static_cast<CTerminal *>(pUser)->Run(); }
	void Run() REQUIRES(!m_Lock);
	bool ReadInput(std::vector<CTerminalEvent> &vEvents);
	void WriteOutput() REQUIRES(!m_Lock);
	void HandleEvents(std::vector<CTerminalEvent> &vEvents) REQUIRES(!m_Lock);
	void HandleFrameReply() REQUIRES(m_Lock);
	void HandleSignals() REQUIRES(!m_Lock);
	void Enter() REQUIRES(!m_Lock);
	void WriteTitle() REQUIRES(m_Lock);
	void WritePointer() REQUIRES(m_Lock);
	void Suspend() REQUIRES(!m_Lock);
	void Query();
	void RedirectOutput();
	static void Wake();
	static bool WriteSharedImage(const char *pName, const void *pData, size_t Size);

public:
	~CTerminal() override { Close(); }
	void Shutdown() override { Close(); }

	bool Open(bool AllowImages, char *pError, size_t ErrorSize) override REQUIRES(!m_Lock);
	void Close() override;

	bool IsOpen() const override { return m_Active; }
	const char *Name() const override { return m_Capabilities.m_Name.c_str(); }
	int Columns() const override { return m_Columns; }
	int Rows() const override { return m_Rows; }
	ivec2 CellSize() const override { return m_CellSize; }
	ETerminalGraphics Graphics() const override { return m_Graphics; }
	ETerminalColors Colors() const override { return m_Colors; }
	bool ReportsKeyRelease() const override { return (m_Capabilities.m_KeyboardFlags & TerminalKeyboardFlag::EVENT_TYPES) != 0; }
	bool ReportsMousePixels() const override { return m_Capabilities.m_PixelMouse; }
	bool AllowsImages() const override { return m_AllowImages; }
	bool SupportsImages() const override { return m_Capabilities.m_Images; }
	bool IsOffscreen() const override { return m_Offscreen; }
	void SetOffscreen(bool Offscreen) override { m_Offscreen = Offscreen; }
	int TypedCharacter() const override { return m_TypedCharacter; }
	void SetTypedCharacter(int Character) override { m_TypedCharacter = Character; }
	void SetTitle(const char *pTitle) override REQUIRES(!m_Lock);
	void SetPointer(ETerminalPointer Pointer) override REQUIRES(!m_Lock);

	const CTerminalCapabilities &Capabilities() const override { return m_Capabilities; }
	void SetGraphics(ETerminalGraphics Graphics, ETerminalColors Colors) override;
	vec2 MousePosition(const CTerminalEvent &Event) const override;
	bool UpdateSize() override REQUIRES(!m_Lock);
	bool IsFocused() const override { return m_Focused; }
	bool QuitRequested() const override { return m_QuitRequested; }
	void TakeEvents(std::vector<CTerminalEvent> &vEvents) override REQUIRES(!m_Lock);

	bool IsReady() override REQUIRES(!m_Lock);
	void ShowFrame(std::string &&Frame) override REQUIRES(!m_Lock);
	void AppendImage(const uint32_t *pPixels, ivec2 Size, ivec2 NumCells, std::string &Output) override;
	void DeleteImage() override REQUIRES(!m_Lock);
	bool TakeInvalidated() override { return m_Invalidated.exchange(false); }
	void SetFrameRate(int FrameRate) override REQUIRES(!m_Lock);

	void Write(std::string_view Sequence) override REQUIRES(!m_Lock);
	void SetClipboard(const char *pText) override REQUIRES(!m_Lock);
	void Notify(const char *pTitle, const char *pMessage) override REQUIRES(!m_Lock);
};

bool CTerminal::Open(bool AllowImages, char *pError, size_t ErrorSize)
{
	if(!isatty(STDIN_FILENO) || !isatty(STDOUT_FILENO))
	{
		str_copy(pError, "The input and output have to be a terminal.", ErrorSize);
		return false;
	}

	// The file has to be opened again, so the mode of the standard input and output of the shell
	// is not changed. It cannot be opened as /dev/tty, because that cannot be polled on macOS.
	char aPath[256];
	if(ttyname_r(STDOUT_FILENO, aPath, sizeof(aPath)) != 0 || (m_File = open(aPath, O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC)) < 0 || tcgetattr(m_File, &gs_OriginalMode) != 0)
	{
		str_copy(pError, "Failed to open the terminal.", ErrorSize);
		return false;
	}
	if(pipe(m_aSignalPipe) != 0)
	{
		str_copy(pError, "Failed to create a pipe.", ErrorSize);
		return false;
	}
	for(const int File : m_aSignalPipe)
	{
		fcntl(File, F_SETFL, O_NONBLOCK);
		fcntl(File, F_SETFD, FD_CLOEXEC);
	}

	m_RawMode = gs_OriginalMode;
	cfmakeraw(&m_RawMode);
	m_RawMode.c_cc[VMIN] = 0;
	m_RawMode.c_cc[VTIME] = 0;

	const auto &&Environment = [](const char *pName) {
		const char *pValue = getenv(pName);
		return pValue != nullptr ? pValue : "";
	};
	m_Capabilities.DetectFromEnvironment(Environment("TERM"), Environment("COLORTERM"), Environment("TERM_PROGRAM"));

	gs_Terminal = m_File;
	gs_SignalPipe = m_aSignalPipe[1];
	struct sigaction Action = {};
	sigemptyset(&Action.sa_mask);
	Action.sa_handler = HandleCrashSignal;
	for(size_t i = 0; i < std::size(CRASH_SIGNALS); i++)
		sigaction(CRASH_SIGNALS[i], &Action, &gs_aOriginalCrashActions[i]);
	Action.sa_handler = HandleSignal;
	Action.sa_flags = SA_RESTART;
	for(const int Signal : {SIGWINCH, SIGHUP, SIGTERM, SIGINT, SIGTSTP})
		sigaction(Signal, &Action, nullptr);

	for(size_t i = 0; i < std::size(gs_aaSharedImages); i++)
		str_format(gs_aaSharedImages[i], sizeof(gs_aaSharedImages[i]), "/ddnet-%d-%d", (int)getpid(), (int)i);
	tcsetattr(m_File, TCSAFLUSH, &m_RawMode);
	m_AllowImages = AllowImages;
	Query();
	SetGraphics(ETerminalGraphics::AUTOMATIC, ETerminalColors::AUTOMATIC);
	RedirectOutput();
	m_Active = true;
	Enter();
	UpdateSize();
	m_pThread = thread_init(ThreadFunction, this, "terminal");
	return true;
}

static std::string Base64(const void *pData, size_t Size)
{
	std::string Encoded((Size + 2) / 3 * 4 + 1, '\0');
	str_base64(Encoded.data(), Encoded.size(), pData, Size);
	Encoded.pop_back();
	return Encoded;
}

void CTerminal::Query()
{
	if(m_AllowImages && !m_Capabilities.IsMultiplexer()) // tmux uses the text of the query as title
	{
		const char *pSharedImage = gs_aaSharedImages[0];
		if(WriteSharedImage(pSharedImage, "\0\0\0", 3))
			WriteBlocking(m_File, "\x1b_Gi=32,s=1,v=1,a=q,t=s,f=24,S=3;" + Base64(pSharedImage, str_length(pSharedImage)) + "\x1b\\");
		WriteBlocking(m_File, IMAGE_QUERY);
	}
	WriteBlocking(m_File, QUERIES);
	const std::chrono::nanoseconds End = time_get_nanoseconds() + QUERY_TIMEOUT;
	bool Finished = false;
	while(!Finished)
	{
		const std::chrono::nanoseconds Remaining = End - time_get_nanoseconds();
		pollfd Poll = {m_File, POLLIN, 0};
		if(Remaining <= 0ns || poll(&Poll, 1, std::chrono::duration_cast<std::chrono::milliseconds>(Remaining).count() + 1) == 0)
			break;
		std::vector<CTerminalEvent> vEvents;
		if(!ReadInput(vEvents))
			break;
		for(const CTerminalEvent &Event : vEvents)
		{
			m_Capabilities.HandleReply(Event);
			Finished |= Event.m_Type == CTerminalEvent::EType::REPLY_DEVICE_ATTRIBUTES;
			if(Event.m_Type == CTerminalEvent::EType::REPLY_CELL_SIZE)
				m_ReportedCellSize = ivec2(Event.m_vValues[2], Event.m_vValues[1]);
			else if(Event.m_Type == CTerminalEvent::EType::REPLY_PIXEL_SIZE && m_ReportedCellSize.x <= 0)
			{
				winsize Size = {};
				if(ioctl(m_File, TIOCGWINSZ, &Size) == 0 && Size.ws_col > 0 && Size.ws_row > 0)
					m_ReportedCellSize = ivec2(Event.m_vValues[2] / Size.ws_col, Event.m_vValues[1] / Size.ws_row);
			}
		}
	}
}

void CTerminal::RedirectOutput()
{
	// Libraries write to the standard output, which would destroy the content of the screen
	const int Null = open("/dev/null", O_WRONLY | O_CLOEXEC);
	if(Null < 0)
		return;
	gs_OriginalStdout = fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
	dup2(Null, STDOUT_FILENO);
	if(isatty(STDERR_FILENO))
	{
		gs_OriginalStderr = fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, 3);
		dup2(Null, STDERR_FILENO);
	}
	close(Null);
}

void CTerminal::Enter()
{
	const CLockScope Lock(m_Lock);
	m_Output = ENTER_SEQUENCE;
	m_OutputPosition = 0;
	if(m_Capabilities.m_PixelMouse)
		m_Output += "\x1b[?1016h";
	m_FrameTimes.clear();
	m_Invalidated = true;
	gs_Images = m_Capabilities.m_Images;
	gs_ShiftReports = m_Capabilities.Is("ghostty") || m_Capabilities.Is("XTerm");
	if(gs_ShiftReports)
		m_Output += SHIFT_ENTER_SEQUENCE;
	if(!m_Title.empty())
		WriteTitle();
	WritePointer();
}

void CTerminal::Close()
{
	if(!m_Active)
		return;
	m_Active = false;
	m_Shutdown = true;
	Wake();
	thread_wait(m_pThread);
	m_pThread = nullptr;
	RestoreTerminal();
	for(size_t i = 0; i < std::size(CRASH_SIGNALS); i++)
		sigaction(CRASH_SIGNALS[i], &gs_aOriginalCrashActions[i], nullptr);
	for(const int Signal : {SIGWINCH, SIGHUP, SIGTERM, SIGINT, SIGTSTP})
		signal(Signal, SIG_DFL);
	gs_SignalPipe = -1;
	for(int &File : m_aSignalPipe)
		close(std::exchange(File, -1));
	close(std::exchange(m_File, -1));
}

void CTerminal::Wake()
{
	const char Data = 0;
	[[maybe_unused]] const ssize_t Written = write(gs_SignalPipe, &Data, 1);
}

bool CTerminal::UpdateSize()
{
	if(!m_SizeChanged.exchange(false))
		return false;
	// The terminal can have moved or removed cells even if it has the same size again
	m_Invalidated = true;
	if(m_Capabilities.Is("iTerm2 "))
		Write(SCALE_QUERY);
	winsize Size = {};
	if(ioctl(m_File, TIOCGWINSZ, &Size) != 0 || Size.ws_col == 0 || Size.ws_row == 0)
	{
		Size.ws_col = 80;
		Size.ws_row = 24;
	}
	ivec2 CellSize(Size.ws_xpixel / Size.ws_col, Size.ws_ypixel / Size.ws_row);
	if(CellSize.x <= 1 || CellSize.y <= 1)
		CellSize = m_ReportedCellSize;
	if(CellSize.x <= 1 || CellSize.y <= 1)
		CellSize = DEFAULT_CELL_SIZE;
	if(m_Columns == Size.ws_col && m_Rows == Size.ws_row && m_CellSize == CellSize)
		return false;
	m_Columns = Size.ws_col;
	m_Rows = Size.ws_row;
	m_CellSize = CellSize;
	return true;
}

void CTerminal::Run()
{
	std::vector<CTerminalEvent> vEvents;
	while(!m_Shutdown)
	{
		pollfd aPolls[] = {{m_File, POLLIN, 0}, {m_aSignalPipe[0], POLLIN, 0}};
		{
			const CLockScope Lock(m_Lock);
			if(m_OutputPosition < m_Output.size())
				aPolls[0].events |= POLLOUT;
		}
		const int NumReady = poll(aPolls, std::size(aPolls), m_Parser.IsPending() ? ESCAPE_TIMEOUT_MILLISECONDS : -1);
		if(gs_Terminal < 0) // another thread crashed and restores the terminal
			return;
		if(NumReady < 0)
			continue;
		if(NumReady == 0)
			m_Parser.Flush(vEvents);
		if((aPolls[0].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0 && !ReadInput(vEvents))
		{
			m_QuitRequested = true;
			return;
		}
		HandleEvents(vEvents);
		if((aPolls[0].revents & POLLOUT) != 0)
			WriteOutput();
		if((aPolls[1].revents & POLLIN) != 0)
			HandleSignals();
	}
}

bool CTerminal::ReadInput(std::vector<CTerminalEvent> &vEvents)
{
	char aBuffer[4096];
	const ssize_t Size = read(m_File, aBuffer, sizeof(aBuffer));
	if(Size < 0)
		return errno == EAGAIN || errno == EINTR;
	if(Size == 0)
	{
		pollfd Poll = {m_File, POLLIN, 0};
		return poll(&Poll, 1, 0) >= 0 && (Poll.revents & (POLLHUP | POLLERR | POLLNVAL)) == 0;
	}
	m_Parser.Feed(aBuffer, Size, vEvents);
	return true;
}

void CTerminal::WriteOutput()
{
	const CLockScope Lock(m_Lock);
	while(m_OutputPosition < m_Output.size() && gs_Terminal >= 0)
	{
		const ssize_t Written = write(m_File, &m_Output[m_OutputPosition], m_Output.size() - m_OutputPosition);
		if(Written <= 0)
			return;
		m_OutputPosition += Written;
	}
	m_Output.clear();
	m_OutputPosition = 0;
}

void CTerminal::HandleEvents(std::vector<CTerminalEvent> &vEvents)
{
	if(vEvents.empty())
		return;
	const std::chrono::nanoseconds Now = time_get_nanoseconds();
	const CLockScope Lock(m_Lock);
	for(CTerminalEvent &Event : vEvents)
	{
		Event.m_Time = Now;
		switch(Event.m_Type)
		{
		case CTerminalEvent::EType::REPLY_STATUS:
			HandleFrameReply();
			break;
		case CTerminalEvent::EType::REPLY_KEYBOARD_FLAGS:
			m_Parser.SetKeyboardFlags(Event.m_vValues[0]);
			m_vEvents.push_back(std::move(Event));
			break;
		case CTerminalEvent::EType::FOCUS:
			m_Focused = Event.m_vValues[0] != 0;
			m_vEvents.push_back(std::move(Event));
			break;
		default:
			m_vEvents.push_back(std::move(Event));
			break;
		}
	}
	vEvents.clear();
}

void CTerminal::HandleFrameReply()
{
	if(m_FrameTimes.empty())
		return;
	m_MinLatency = std::min(m_MinLatency, time_get_nanoseconds() - m_FrameTimes.front());
	m_FrameTimes.pop_front();
}

void CTerminal::HandleSignals()
{
	char aSignals[64];
	const ssize_t NumSignals = read(m_aSignalPipe[0], aSignals, sizeof(aSignals));
	for(ssize_t i = 0; i < NumSignals; i++)
	{
		switch(aSignals[i])
		{
		case SIGWINCH:
			m_SizeChanged = true;
			break;
		case SIGHUP:
		case SIGTERM:
		case SIGINT:
			m_QuitRequested = true;
			break;
		case SIGTSTP:
			Suspend();
			break;
		}
	}
}

void CTerminal::Suspend()
{
	RestoreTerminal();
	kill(getpid(), SIGSTOP);
	gs_Terminal = m_File;
	tcsetattr(m_File, TCSAFLUSH, &m_RawMode);
	const int Null = open("/dev/null", O_WRONLY | O_CLOEXEC);
	if(Null >= 0)
	{
		if(gs_OriginalStdout >= 0)
			dup2(Null, STDOUT_FILENO);
		if(gs_OriginalStderr >= 0)
			dup2(Null, STDERR_FILENO);
		close(Null);
	}
	m_SizeChanged = true;
	Enter();
}

void CTerminal::TakeEvents(std::vector<CTerminalEvent> &vEvents)
{
	vEvents.clear();
	const CLockScope Lock(m_Lock);
	vEvents.swap(m_vEvents);
	for(const CTerminalEvent &Event : vEvents)
	{
		if(Event.m_Type == CTerminalEvent::EType::REPLY_KEYBOARD_FLAGS || Event.m_Type == CTerminalEvent::EType::REPLY_SCALE)
			m_Capabilities.HandleReply(Event);
	}
}

vec2 CTerminal::MousePosition(const CTerminalEvent &Event) const
{
	if(m_Capabilities.m_PixelMouse)
		return vec2(Event.m_X, Event.m_Y) * m_Capabilities.m_MouseScale;
	return (vec2(Event.m_X, Event.m_Y) - vec2(0.5f, 0.5f)) * vec2(m_CellSize.x, m_CellSize.y);
}

bool CTerminal::IsReady()
{
	const CLockScope Lock(m_Lock);
	if(!m_Output.empty())
		return false;
	if(m_FrameTimes.empty())
		return true;
	if(time_get_nanoseconds() - m_FrameTimes.front() > REPLY_TIMEOUT)
	{
		m_ReportsStatus = false;
		m_FrameTimes.clear();
		return true;
	}
	// Frames that are on the way over a slow connection are not a sign for a slow terminal
	return m_FrameTimes.size() < 2 + (size_t)std::min<int64_t>(m_MinLatency / m_FrameInterval, 8);
}

void CTerminal::ShowFrame(std::string &&Frame)
{
	if(!m_Active)
		return;
	{
		const CLockScope Lock(m_Lock);
		m_Output += "\x1b[?2026h";
		m_Output += Frame;
		m_Output += "\x1b[?2026l";
		if(m_ReportsStatus)
		{
			m_Output += "\x1b[5n";
			m_FrameTimes.push_back(time_get_nanoseconds());
		}
	}
	Wake();
}

bool CTerminal::WriteSharedImage(const char *pName, const void *pData, size_t Size)
{
	shm_unlink(pName);
	const int File = shm_open(pName, O_CREAT | O_EXCL | O_RDWR, 0600);
	if(File < 0)
		return false;
	void *pMemory = ftruncate(File, Size) == 0 ? mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_SHARED, File, 0) : MAP_FAILED;
	close(File);
	if(pMemory == MAP_FAILED)
	{
		shm_unlink(pName);
		return false;
	}
	mem_copy(pMemory, pData, Size);
	munmap(pMemory, Size);
	return true;
}

void CTerminal::AppendImage(const uint32_t *pPixels, ivec2 Size, ivec2 NumCells, std::string &Output)
{
	// Octal, because the digits would be part of hexadecimal escape sequences
	static constexpr std::string_view RESTORE_CURSOR = "\0338";
	char aHeader[128];
	str_format(aHeader, sizeof(aHeader), "\0337\x1b[H\x1b_Ga=T,q=2,i=1,p=1,z=-1,C=1,s=%d,v=%d,c=%d,r=%d", Size.x, Size.y, NumCells.x, NumCells.y);
	Output += aHeader;

	const size_t NumPixels = (size_t)Size.x * Size.y;
	if(m_Capabilities.m_SharedImages)
	{
		const char *pName = gs_aaSharedImages[m_NextSharedImage++ % std::size(gs_aaSharedImages)];
		if(WriteSharedImage(pName, pPixels, NumPixels * sizeof(uint32_t)))
		{
			str_format(aHeader, sizeof(aHeader), ",f=32,t=s,S=%d;", (int)(NumPixels * sizeof(uint32_t)));
			Output += aHeader + Base64(pName, str_length(pName)) + "\x1b\\";
			Output += RESTORE_CURSOR;
			return;
		}
	}

	std::vector<uint8_t> vColors(NumPixels * 3);
	for(size_t i = 0; i < NumPixels; i++)
	{
		vColors[i * 3] = pPixels[i] & 255;
		vColors[i * 3 + 1] = (pPixels[i] >> 8) & 255;
		vColors[i * 3 + 2] = (pPixels[i] >> 16) & 255;
	}
	uLongf CompressedSize = compressBound(vColors.size());
	std::vector<uint8_t> vCompressed(CompressedSize);
	const bool Compressed = compress2(vCompressed.data(), &CompressedSize, vColors.data(), vColors.size(), Z_BEST_SPEED) == Z_OK;
	const std::string Data = Compressed ? Base64(vCompressed.data(), CompressedSize) : Base64(vColors.data(), vColors.size());
	Output += Compressed ? ",f=24,t=d,o=z," : ",f=24,t=d,";

	static constexpr size_t MAX_CHUNK_SIZE = 4096;
	for(size_t Begin = 0; Begin < Data.size(); Begin += MAX_CHUNK_SIZE)
	{
		if(Begin > 0)
			Output += "\x1b_Gq=2,";
		Output += Begin + MAX_CHUNK_SIZE < Data.size() ? "m=1;" : "m=0;";
		Output.append(Data, Begin, MAX_CHUNK_SIZE);
		Output += "\x1b\\";
	}
	Output += RESTORE_CURSOR;
}

void CTerminal::DeleteImage()
{
	Write(IMAGE_DELETE_SEQUENCE);
}

void CTerminal::SetGraphics(ETerminalGraphics Graphics, ETerminalColors Colors)
{
	if(Graphics == ETerminalGraphics::AUTOMATIC || (Graphics == ETerminalGraphics::IMAGES && !m_Capabilities.m_Images))
		Graphics = m_Capabilities.m_SharedImages ? ETerminalGraphics::IMAGES : m_Capabilities.m_Blocks;
	m_Graphics = Graphics;
	m_Colors = Colors == ETerminalColors::AUTOMATIC ? m_Capabilities.m_Colors : Colors;
}

void CTerminal::SetFrameRate(int FrameRate)
{
	const CLockScope Lock(m_Lock);
	m_FrameInterval = std::chrono::nanoseconds(1s) / std::max(FrameRate, 1);
}

void CTerminal::Write(std::string_view Sequence)
{
	if(!m_Active)
		return;
	{
		const CLockScope Lock(m_Lock);
		m_Output += Sequence;
	}
	Wake();
}

static std::string Sanitize(const char *pText)
{
	std::string Result;
	while(*pText != '\0')
	{
		const char *pCharacter = pText;
		const int Character = str_utf8_decode(&pText);
		if(!UnicodeIsControl(Character))
			Result.append(pCharacter, pText);
	}
	return Result;
}

void CTerminal::WriteTitle()
{
	m_Output += "\x1b]2;" + Sanitize(m_Title.c_str()) + "\x1b\\";
}

void CTerminal::SetTitle(const char *pTitle)
{
	const CLockScope Lock(m_Lock);
	if(m_Title == pTitle)
		return;
	m_Title = pTitle;
	WriteTitle();
	Wake();
}

void CTerminal::WritePointer()
{
	m_Output += m_Pointer == ETerminalPointer::CROSSHAIR ? POINTER_CROSSHAIR_SEQUENCE : POINTER_DEFAULT_SEQUENCE;
}

void CTerminal::SetPointer(ETerminalPointer Pointer)
{
	const CLockScope Lock(m_Lock);
	if(m_Pointer == Pointer)
		return;
	m_Pointer = Pointer;
	WritePointer();
	Wake();
}

void CTerminal::SetClipboard(const char *pText)
{
	Write("\x1b]52;c;" + Base64(pText, str_length(pText)) + "\x1b\\");
}

void CTerminal::Notify(const char *pTitle, const char *pMessage)
{
	const std::string Title = Sanitize(pTitle);
	const std::string Message = Sanitize(pMessage);
	if(m_Capabilities.Is("kitty"))
		Write("\x1b]99;i=ddnet:d=0:p=title;" + Title + "\x1b\\\x1b]99;i=ddnet:p=body;" + Message + "\x1b\\");
	else if(m_Capabilities.Is("foot") || m_Capabilities.Is("ghostty") || m_Capabilities.Is("VTE") || m_Capabilities.Is("WezTerm"))
		Write("\x1b]777;notify;" + Title + ";" + Message + "\x1b\\");
	else
		Write("\x1b]9;" + Title + ": " + Message + "\x1b\\");
}

void RestartInTerminal(const char *pBinary, const char **ppArguments)
{
	execv(pBinary, const_cast<char *const *>(ppArguments));
}

#else

class CTerminal : public IEngineTerminal
{
	CTerminalCapabilities m_Capabilities;

public:
	bool Open(bool AllowImages, char *pError, size_t ErrorSize) override
	{
		str_copy(pError, "Terminals are not supported on this platform.", ErrorSize);
		return false;
	}
	void Close() override {}

	bool IsOpen() const override { return false; }
	const char *Name() const override { return ""; }
	int Columns() const override { return 0; }
	int Rows() const override { return 0; }
	ivec2 CellSize() const override { return ivec2(1, 1); }
	ETerminalGraphics Graphics() const override { return ETerminalGraphics::HALF_BLOCKS; }
	ETerminalColors Colors() const override { return ETerminalColors::PALETTE; }
	bool ReportsKeyRelease() const override { return false; }
	bool ReportsMousePixels() const override { return false; }
	bool AllowsImages() const override { return false; }
	bool SupportsImages() const override { return false; }
	bool IsOffscreen() const override { return false; }
	void SetOffscreen(bool Offscreen) override {}
	int TypedCharacter() const override { return 0; }
	void SetTypedCharacter(int Character) override {}
	void SetTitle(const char *pTitle) override {}
	void SetPointer(ETerminalPointer Pointer) override {}

	const CTerminalCapabilities &Capabilities() const override { return m_Capabilities; }
	void SetGraphics(ETerminalGraphics Graphics, ETerminalColors Colors) override {}
	vec2 MousePosition(const CTerminalEvent &Event) const override { return vec2(0.0f, 0.0f); }
	bool UpdateSize() override { return false; }
	bool IsFocused() const override { return false; }
	bool QuitRequested() const override { return false; }
	void TakeEvents(std::vector<CTerminalEvent> &vEvents) override {}

	bool IsReady() override { return false; }
	void ShowFrame(std::string &&Frame) override {}
	void AppendImage(const uint32_t *pPixels, ivec2 Size, ivec2 NumCells, std::string &Output) override {}
	void DeleteImage() override {}
	bool TakeInvalidated() override { return false; }
	void SetFrameRate(int FrameRate) override {}

	void Write(std::string_view Sequence) override {}
	void SetClipboard(const char *pText) override {}
	void Notify(const char *pTitle, const char *pMessage) override {}
};

void RestartInTerminal(const char *pBinary, const char **ppArguments) {}

#endif

std::unique_ptr<IEngineTerminal> CreateTerminal()
{
	return std::make_unique<CTerminal>();
}
