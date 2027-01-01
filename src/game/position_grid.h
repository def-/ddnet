#ifndef GAME_POSITION_GRID_H
#define GAME_POSITION_GRID_H

#include <base/vmath.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

class CPositionGrid
{
public:
	static constexpr int NO_LAYER = -1;

	static float RoundingMargin(vec2 From, vec2 To) { return (absolute(From.x) + absolute(From.y) + absolute(To.x) + absolute(To.y)) * 1e-6f; }

	void Init(int MaxItems);
	void Update(int Index, int Layer, vec2 Pos);
	void Remove(int Index);
	bool NeedsUpdate(int Index, int Layer, vec2 Pos) const;
	int Layer(int Index) const { return m_vItems[Index].m_Layer; }

	void Find(vec2 From, vec2 To, float Radius, int Layer, std::vector<int> &vIndices) const;

	size_t Count(vec2 Pos, float Radius, int Layer) const;

private:
	static constexpr float CELL_SIZE = 64.0f;
	static constexpr float MAX_FIND_AREA = 1024 * CELL_SIZE * CELL_SIZE;
	static constexpr float MAX_COORDINATE = 1e9f;

	class CItem
	{
	public:
		int m_X = 0;
		int m_Y = 0;
		int m_Layer = NO_LAYER;
		int m_Prev = -1;
		int m_Next = -1;
	};

	class CBucket
	{
	public:
		int m_First = -1;
		int m_NumItems = 0;
	};

	static int Cell(float Coordinate);
	size_t BucketIndex(int X, int Y, int Layer) const;
	CBucket &Bucket(const CItem &Item) { return m_vBuckets[BucketIndex(Item.m_X, Item.m_Y, Item.m_Layer)]; }

	std::vector<CItem> m_vItems;
	std::vector<CBucket> m_vBuckets;
};

class CClosestItems
{
public:
	class CItem
	{
	public:
		float m_Distance;
		int m_Index;
	};

	explicit CClosestItems(int MaxItems) :
		m_MaxItems(MaxItems) {}

	bool CanAdd(float Distance) const { return m_NumItems < m_MaxItems || Distance < m_aItems[0].m_Distance; }

	void Add(float Distance, int Index)
	{
		if(!CanAdd(Distance))
			return;
		if(m_NumItems == m_MaxItems)
		{
			std::pop_heap(m_aItems, m_aItems + m_NumItems, IsCloser);
			m_NumItems--;
		}
		m_aItems[m_NumItems] = {Distance, Index};
		m_NumItems++;
		std::push_heap(m_aItems, m_aItems + m_NumItems, IsCloser);
	}

	std::span<const CItem> Items() const { return {m_aItems, (size_t)m_NumItems}; }

	static constexpr int MAX_ITEMS = 128;

private:
	static bool IsCloser(const CItem &Left, const CItem &Right) { return Left.m_Distance < Right.m_Distance; }

	CItem m_aItems[MAX_ITEMS];
	int m_NumItems = 0;
	int m_MaxItems;
};

class CViewGrid
{
public:
	class CItem
	{
	public:
		vec2 m_Pos;
		int m_Index;
	};

	explicit CViewGrid(float CellSize) :
		m_CellSize(CellSize) {}

	void Build(const std::vector<CItem> &vItems);

	vec2 LayerOffset(int Layer) const;

	size_t Count(vec2 Min, vec2 Max) const;

	template<typename F>
	void ForEach(vec2 Min, vec2 Max, F &&Function) const
	{
		ForEachRange(Min, Max, [&](int First, int Last) {
			return ForEachItem(First, Last, Min, Max, Function);
		});
	}

	template<typename F>
	void FindClosest(vec2 Center, vec2 Radius, CClosestItems &Closest, F &&Filter) const
	{
		constexpr int MaxFiltered = 512;
		int NumFiltered = 0;
		ForEachFromCenter(Center, Radius, [&](const CItem &Item, float MinDistance) {
			const float Distance = distance_squared(Center, Item.m_Pos);
			if(Closest.CanAdd(Distance))
			{
				if(Filter(Item.m_Index))
					Closest.Add(Distance, Item.m_Index);
				else
					NumFiltered++;
			}
			return NumFiltered < MaxFiltered && Closest.CanAdd(MinDistance * MinDistance);
		});
	}

private:
	static constexpr int NUM_CELLS = 128;

	int Cell(float Coordinate) const;
	static int Bucket(int X, int Y) { return (Y & (NUM_CELLS - 1)) * NUM_CELLS + (X & (NUM_CELLS - 1)); }

	template<typename F>
	void ForEachFromCenter(vec2 Center, vec2 Radius, F &&Function) const
	{
		const vec2 Min = Center - Radius;
		const vec2 Max = Center + Radius;
		const int64_t CenterX = Cell(Center.x);
		const int64_t CenterY = Cell(Center.y);
		const int64_t NumRings = std::max({CenterX - Cell(Min.x), Cell(Max.x) - CenterX, CenterY - Cell(Min.y), Cell(Max.y) - CenterY}) + 1;
		if(NumRings > NUM_CELLS / 2)
		{
			ForEach(Min, Max, [&](const CItem &Item) { return Function(Item, 0.0f); });
			return;
		}
		for(int Ring = 0; Ring < NumRings; Ring++)
		{
			const float MinDistance = std::max(Ring - 1, 0) * m_CellSize;
			for(int Y = CenterY - Ring; Y <= CenterY + Ring; Y++)
			{
				const bool IsFullRow = Y == CenterY - Ring || Y == CenterY + Ring;
				for(int X = CenterX - Ring; X <= CenterX + Ring; X += IsFullRow ? 1 : 2 * Ring)
				{
					const int Index = Bucket(X, Y);
					if(!ForEachItem(m_vFirst[Index], m_vFirst[Index + 1], Min, Max, [&](const CItem &Item) { return Function(Item, MinDistance); }))
						return;
				}
			}
		}
	}

	template<typename F>
	bool ForEachItem(int First, int Last, vec2 Min, vec2 Max, F &&Function) const
	{
		for(int i = First; i < Last; i++)
		{
			const CItem &Item = m_vItems[i];
			if(Item.m_Pos.x >= Min.x && Item.m_Pos.x <= Max.x && Item.m_Pos.y >= Min.y && Item.m_Pos.y <= Max.y && !Function(Item))
				return false;
		}
		return true;
	}

	template<typename F>
	void ForEachRange(vec2 Min, vec2 Max, F &&Function) const
	{
		const int MinX = Cell(Min.x);
		const int MaxX = Cell(Max.x);
		const int MinY = Cell(Min.y);
		const int MaxY = Cell(Max.y);
		if((int64_t)MaxX - MinX >= NUM_CELLS || (int64_t)MaxY - MinY >= NUM_CELLS)
		{
			Function(0, (int)m_vItems.size());
			return;
		}
		for(int Y = MinY; Y <= MaxY; Y++)
		{
			const int First = Bucket(MinX, Y);
			const int Last = Bucket(MaxX, Y);
			if(First <= Last)
			{
				if(!Function(m_vFirst[First], m_vFirst[Last + 1]))
					return;
			}
			else
			{
				if(!Function(m_vFirst[First], m_vFirst[Bucket(NUM_CELLS - 1, Y) + 1]) ||
					!Function(m_vFirst[Bucket(0, Y)], m_vFirst[Last + 1]))
					return;
			}
		}
	}

	float m_CellSize;
	std::vector<CItem> m_vItems;
	std::vector<int> m_vFirst = std::vector<int>(NUM_CELLS * NUM_CELLS + 1);
};

class CLayeredViewGrid
{
public:
	explicit CLayeredViewGrid(float CellSize) :
		m_AllItems(CellSize), m_Layers(CellSize) {}

	void Clear(size_t MaxItems);
	void Add(vec2 Pos, int Index, int Layer);
	void Build();

	template<typename F>
	void FindClosest(vec2 Center, vec2 Radius, std::span<const int> Layers, CClosestItems &Closest, F &&Filter) const
	{
		if(Layers.empty())
			m_AllItems.FindClosest(Center, Radius, Closest, Filter);
		for(const int Layer : Layers)
			m_Layers.FindClosest(Center + m_Layers.LayerOffset(Layer), Radius, Closest, [&](int Index) { return m_vItemLayers[Index] == Layer && Filter(Index); });
	}

private:
	std::vector<CViewGrid::CItem> m_vItems;
	std::vector<int> m_vItemLayers;
	CViewGrid m_AllItems;
	CViewGrid m_Layers;
};

#endif
