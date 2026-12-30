#ifndef ENGINE_CLIENT_INPUT_BASE_H
#define ENGINE_CLIENT_INPUT_BASE_H

#include <engine/input.h>
#include <engine/keys.h>

#include <cstdint>
#include <functional>
#include <vector>

class IEngineGraphics;

// The part of the input that does not depend on the source of the events. There are no
// controllers and no input method by default.
class CInputBase : public IEngineInput
{
protected:
	IEngineGraphics *m_pGraphics;

	IEngineGraphics *Graphics() const { return m_pGraphics; }

	bool m_InputGrabbed;

	bool m_MouseFocus;

	// events
	std::vector<CEvent> m_vInputEvents;
	int64_t m_LastUpdate;
	float m_UpdateTime;
	void AddKeyEvent(int Key, int Flags);
	void AddTextEvent(const char *pText);

	// quick access to input
	bool m_aCurrentKeyStates[KEY_LAST];
	bool m_aFrameKeyStates[KEY_LAST];
	uint32_t m_InputCounter;
	std::vector<CTouchFingerState> m_vTouchFingerStates;

	char m_aDropFile[IO_MAX_PATH_LENGTH];

public:
	CInputBase();

	void Init() override;
	int Update() override;
	void Shutdown() override {}

	void ConsumeEvents(std::function<void(const CEvent &Event)> Consumer) const override;
	void Clear() override;
	float GetUpdateTime() const override;

	bool ModifierIsPressed() const override { return KeyIsPressed(KEY_LCTRL) || KeyIsPressed(KEY_RCTRL) || KeyIsPressed(KEY_LGUI) || KeyIsPressed(KEY_RGUI); }
	bool ShiftIsPressed() const override { return KeyIsPressed(KEY_LSHIFT) || KeyIsPressed(KEY_RSHIFT); }
	bool AltIsPressed() const override { return KeyIsPressed(KEY_LALT) || KeyIsPressed(KEY_RALT); }
	bool KeyIsPressed(int Key) const override;
	bool KeyPress(int Key) const override;
	int FindKeyByName(const char *pKeyName) const override;

	size_t NumJoysticks() const override { return 0; }
	IJoystick *GetJoystick(size_t Index) override { return nullptr; }
	IJoystick *GetActiveJoystick() override { return nullptr; }
	void SetActiveJoystick(size_t Index) override {}

	const std::vector<CTouchFingerState> &TouchFingerStates() const override;
	void ClearTouchDeltas() override;

	const char *GetComposition() const override { return ""; }
	bool HasComposition() const override { return false; }
	int GetCompositionCursor() const override { return 0; }
	int GetCompositionLength() const override { return 0; }
	const char *GetCandidate(int Index) const override { return ""; }
	int GetCandidateCount() const override { return 0; }
	int GetCandidateSelectedIndex() const override { return -1; }

	bool GetDropFile(char *aBuf, int Len) override;
};

#endif
