#include "tick_groups.h"

#include <algorithm>
#include <ranges>
#include <utility>

void CTickGroups::Init(int MaxClients)
{
	m_vParents = std::vector<std::atomic<int>>(MaxClients + 1);
	m_vNext.resize(MaxClients);
	m_vLast.resize(MaxClients + 1);
	m_vGroups.reserve(MaxClients);
	m_vWorldGroup.reserve(MaxClients);
}

void CTickGroups::Reset()
{
	for(size_t Node = 0; Node < m_vParents.size(); Node++)
		m_vParents[Node].store(Node, std::memory_order_relaxed);
}

int CTickGroups::Root(int Node)
{
	while(true)
	{
		int Parent = m_vParents[Node].load(std::memory_order_relaxed);
		if(Parent == Node)
			return Node;
		const int Grandparent = m_vParents[Parent].load(std::memory_order_relaxed);
		if(Grandparent != Parent)
			m_vParents[Node].compare_exchange_weak(Parent, Grandparent, std::memory_order_relaxed);
		Node = Grandparent;
	}
}

void CTickGroups::ConnectNodes(int Node1, int Node2)
{
	while(true)
	{
		Node1 = Root(Node1);
		Node2 = Root(Node2);
		if(Node1 == Node2)
			return;
		if(Node1 < Node2)
			std::swap(Node1, Node2);
		int Expected = Node1;
		if(m_vParents[Node1].compare_exchange_strong(Expected, Node2, std::memory_order_relaxed))
			return;
	}
}

void CTickGroups::Build(const std::vector<int> &vClientIds)
{
	m_vGroups.clear();
	m_vWorldGroup.clear();
	std::fill(m_vLast.begin(), m_vLast.end(), -1);
	for(const int ClientId : vClientIds | std::views::reverse)
	{
		const int Node = Root(ClientId + 1);
		if(Node == WORLD)
		{
			m_vWorldGroup.push_back(ClientId);
			continue;
		}
		m_vNext[ClientId] = -1;
		if(m_vLast[Node] == -1)
			m_vGroups.push_back(ClientId);
		else
			m_vNext[m_vLast[Node]] = ClientId;
		m_vLast[Node] = ClientId;
	}
}
