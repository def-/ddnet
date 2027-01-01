#ifndef GAME_SERVER_TICK_GROUPS_H
#define GAME_SERVER_TICK_GROUPS_H

#include <atomic>
#include <vector>

class CTickGroups
{
public:
	void Init(int MaxClients);

	void Reset();

	void Connect(int ClientId1, int ClientId2) { ConnectNodes(ClientId1 + 1, ClientId2 + 1); }

	void ConnectWorld(int ClientId) { ConnectNodes(ClientId + 1, WORLD); }

	void Build(const std::vector<int> &vClientIds);

	const std::vector<int> &Groups() const { return m_vGroups; }

	int Next(int ClientId) const { return m_vNext[ClientId]; }

	const std::vector<int> &WorldGroup() const { return m_vWorldGroup; }

private:
	static constexpr int WORLD = 0;

	int Root(int Node);
	void ConnectNodes(int Node1, int Node2);

	std::vector<std::atomic<int>> m_vParents;

	std::vector<int> m_vGroups;
	std::vector<int> m_vNext;
	std::vector<int> m_vLast;
	std::vector<int> m_vWorldGroup;
};

#endif
