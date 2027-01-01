#include "position_grid.h"

#include <base/dbg.h>
#include <base/math.h>

#include <algorithm>
#include <cmath>
#include <numeric>

void CPositionGrid::Init(int MaxItems)
{
	size_t NumBuckets = 1;
	while(NumBuckets < (size_t)MaxItems)
		NumBuckets *= 2;
	m_vItems.assign(MaxItems, CItem());
	m_vBuckets.assign(NumBuckets, CBucket());
}

int CPositionGrid::Cell(float Coordinate)
{
	if(!(absolute(Coordinate) < MAX_COORDINATE))
		return MAX_COORDINATE;
	return Coordinate / CELL_SIZE;
}

size_t CPositionGrid::BucketIndex(int X, int Y, int Layer) const
{
	uint32_t Hash = (uint32_t)X * 0x9E3779B1u + (uint32_t)Y * 0x85EBCA77u + (uint32_t)Layer * 0xC2B2AE3Du;
	Hash ^= Hash >> 15;
	return Hash & (m_vBuckets.size() - 1);
}

bool CPositionGrid::NeedsUpdate(int Index, int Layer, vec2 Pos) const
{
	const CItem &Item = m_vItems[Index];
	return Item.m_Layer != Layer || Item.m_X != Cell(Pos.x) || Item.m_Y != Cell(Pos.y);
}

void CPositionGrid::Update(int Index, int Layer, vec2 Pos)
{
	dbg_assert(Layer >= 0, "Invalid layer: %d", Layer);
	if(!NeedsUpdate(Index, Layer, Pos))
		return;

	Remove(Index);

	CItem &Item = m_vItems[Index];
	Item.m_X = Cell(Pos.x);
	Item.m_Y = Cell(Pos.y);
	Item.m_Layer = Layer;
	CBucket &NewBucket = Bucket(Item);
	Item.m_Prev = -1;
	Item.m_Next = NewBucket.m_First;
	if(NewBucket.m_First != -1)
		m_vItems[NewBucket.m_First].m_Prev = Index;
	NewBucket.m_First = Index;
	NewBucket.m_NumItems++;
}

void CPositionGrid::Remove(int Index)
{
	CItem &Item = m_vItems[Index];
	if(Item.m_Layer == NO_LAYER)
		return;

	CBucket &OldBucket = Bucket(Item);
	OldBucket.m_NumItems--;
	if(Item.m_Prev != -1)
		m_vItems[Item.m_Prev].m_Next = Item.m_Next;
	else
		OldBucket.m_First = Item.m_Next;
	if(Item.m_Next != -1)
		m_vItems[Item.m_Next].m_Prev = Item.m_Prev;
	Item.m_Layer = NO_LAYER;
}

void CPositionGrid::Find(vec2 From, vec2 To, float Radius, int Layer, std::vector<int> &vIndices) const
{
	const float Margin = Radius + 2.0f + RoundingMargin(From, To);
	const vec2 Min = vec2(std::min(From.x, To.x) - Margin, std::min(From.y, To.y) - Margin);
	const vec2 Max = vec2(std::max(From.x, To.x) + Margin, std::max(From.y, To.y) + Margin);

	if(!((Max.x - Min.x) * (Max.y - Min.y) < MAX_FIND_AREA) ||
		Min.x <= -MAX_COORDINATE || Min.y <= -MAX_COORDINATE || Max.x >= MAX_COORDINATE || Max.y >= MAX_COORDINATE)
	{
		for(size_t Index = 0; Index < m_vItems.size(); Index++)
			if(m_vItems[Index].m_Layer == Layer)
				vIndices.push_back(Index);
		return;
	}

	const int MinX = Cell(Min.x);
	const int MaxX = Cell(Max.x);
	const int MaxY = Cell(Max.y);
	for(int Y = Cell(Min.y); Y <= MaxY; Y++)
	{
		for(int X = MinX; X <= MaxX; X++)
		{
			for(int Index = m_vBuckets[BucketIndex(X, Y, Layer)].m_First; Index != -1; Index = m_vItems[Index].m_Next)
			{
				const CItem &Item = m_vItems[Index];
				if(Item.m_X == X && Item.m_Y == Y && Item.m_Layer == Layer)
					vIndices.push_back(Index);
			}
		}
	}
}

size_t CPositionGrid::Count(vec2 Pos, float Radius, int Layer) const
{
	size_t Num = 0;
	for(int Y = Cell(Pos.y - Radius); Y <= Cell(Pos.y + Radius); Y++)
	{
		for(int X = Cell(Pos.x - Radius); X <= Cell(Pos.x + Radius); X++)
			Num += m_vBuckets[BucketIndex(X, Y, Layer)].m_NumItems;
	}
	return Num;
}

int CViewGrid::Cell(float Coordinate) const
{
	constexpr float MaxCoordinate = 1e9f;
	if(!(absolute(Coordinate) < MaxCoordinate))
		return Coordinate < 0.0f ? -MaxCoordinate : MaxCoordinate;
	return std::floor(Coordinate / m_CellSize);
}

void CViewGrid::Build(const std::vector<CItem> &vItems)
{
	std::fill(m_vFirst.begin(), m_vFirst.end(), 0);
	for(const CItem &Item : vItems)
		m_vFirst[Bucket(Cell(Item.m_Pos.x), Cell(Item.m_Pos.y))]++;
	std::partial_sum(m_vFirst.begin(), m_vFirst.end(), m_vFirst.begin());

	m_vItems.resize(vItems.size());
	for(size_t i = vItems.size(); i-- > 0;)
		m_vItems[--m_vFirst[Bucket(Cell(vItems[i].m_Pos.x), Cell(vItems[i].m_Pos.y))]] = vItems[i];
}

vec2 CViewGrid::LayerOffset(int Layer) const
{
	const uint32_t Hash = Layer * 0x9E3779B1u;
	return vec2(Hash >> 25, (Hash >> 18) % NUM_CELLS) * m_CellSize;
}

size_t CViewGrid::Count(vec2 Min, vec2 Max) const
{
	size_t Num = 0;
	ForEachRange(Min, Max, [&](int First, int Last) {
		Num += Last - First;
		return true;
	});
	return Num;
}

void CLayeredViewGrid::Clear(size_t MaxItems)
{
	m_vItems.clear();
	m_vItemLayers.resize(MaxItems);
}

void CLayeredViewGrid::Add(vec2 Pos, int Index, int Layer)
{
	m_vItems.push_back({Pos, Index});
	m_vItemLayers[Index] = Layer;
}

void CLayeredViewGrid::Build()
{
	m_AllItems.Build(m_vItems);
	for(CViewGrid::CItem &Item : m_vItems)
		Item.m_Pos += m_Layers.LayerOffset(m_vItemLayers[Item.m_Index]);
	m_Layers.Build(m_vItems);
}
