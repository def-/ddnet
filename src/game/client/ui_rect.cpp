/* (c) Magnus Auvinen. See licence.txt in the root of the distribution for more information. */
/* If you are missing that file, acquire a complete release at teeworlds.com.                */
#include "ui_rect.h"

#include <engine/graphics.h>

#include <cmath>

IGraphics *CUIRect::ms_pGraphics = nullptr;
vec2 CUIRect::ms_CellSize = vec2(0.0f, 0.0f);

float CUIRect::SnapWidth(float Width)
{
	return ms_CellSize.x == 0.0f ? Width : std::round(Width / ms_CellSize.x) * ms_CellSize.x;
}

float CUIRect::SnapHeight(float Height)
{
	return ms_CellSize.y == 0.0f ? Height : std::round(Height / ms_CellSize.y) * ms_CellSize.y;
}

CUIRect CUIRect::Snapped() const
{
	CUIRect Result = *this;
	if(ms_CellSize.x == 0.0f)
		return Result;
	if(w >= ms_CellSize.x)
	{
		Result.x = SnapWidth(x);
		Result.w = SnapWidth(x + w) - Result.x;
	}
	if(h >= ms_CellSize.y)
	{
		Result.y = SnapHeight(y);
		Result.h = SnapHeight(y + h) - Result.y;
	}
	return Result;
}

void CUIRect::HSplitMid(CUIRect *pTop, CUIRect *pBottom, float Spacing) const
{
	CUIRect r = *this;
	const float TopHeight = SnapHeight((r.h - Spacing) / 2);
	const float BottomOffset = SnapHeight((r.h + Spacing) / 2);

	if(pTop)
	{
		pTop->x = r.x;
		pTop->y = r.y;
		pTop->w = r.w;
		pTop->h = TopHeight;
	}

	if(pBottom)
	{
		pBottom->x = r.x;
		pBottom->y = r.y + BottomOffset;
		pBottom->w = r.w;
		pBottom->h = r.h - BottomOffset;
	}
}

void CUIRect::HSplitTop(float Cut, CUIRect *pTop, CUIRect *pBottom) const
{
	CUIRect r = *this;
	Cut = SnapHeight(Cut);

	if(pTop)
	{
		pTop->x = r.x;
		pTop->y = r.y;
		pTop->w = r.w;
		pTop->h = Cut;
	}

	if(pBottom)
	{
		pBottom->x = r.x;
		pBottom->y = r.y + Cut;
		pBottom->w = r.w;
		pBottom->h = r.h - Cut;
	}
}

void CUIRect::HSplitBottom(float Cut, CUIRect *pTop, CUIRect *pBottom) const
{
	CUIRect r = *this;
	Cut = SnapHeight(Cut);

	if(pTop)
	{
		pTop->x = r.x;
		pTop->y = r.y;
		pTop->w = r.w;
		pTop->h = r.h - Cut;
	}

	if(pBottom)
	{
		pBottom->x = r.x;
		pBottom->y = r.y + r.h - Cut;
		pBottom->w = r.w;
		pBottom->h = Cut;
	}
}

void CUIRect::VSplitMid(CUIRect *pLeft, CUIRect *pRight, float Spacing) const
{
	CUIRect r = *this;
	const float LeftWidth = SnapWidth((r.w - Spacing) / 2);
	const float RightOffset = SnapWidth((r.w + Spacing) / 2);

	if(pLeft)
	{
		pLeft->x = r.x;
		pLeft->y = r.y;
		pLeft->w = LeftWidth;
		pLeft->h = r.h;
	}

	if(pRight)
	{
		pRight->x = r.x + RightOffset;
		pRight->y = r.y;
		pRight->w = r.w - RightOffset;
		pRight->h = r.h;
	}
}

void CUIRect::VSplitLeft(float Cut, CUIRect *pLeft, CUIRect *pRight) const
{
	CUIRect r = *this;
	Cut = SnapWidth(Cut);

	if(pLeft)
	{
		pLeft->x = r.x;
		pLeft->y = r.y;
		pLeft->w = Cut;
		pLeft->h = r.h;
	}

	if(pRight)
	{
		pRight->x = r.x + Cut;
		pRight->y = r.y;
		pRight->w = r.w - Cut;
		pRight->h = r.h;
	}
}

void CUIRect::VSplitRight(float Cut, CUIRect *pLeft, CUIRect *pRight) const
{
	CUIRect r = *this;
	Cut = SnapWidth(Cut);

	if(pLeft)
	{
		pLeft->x = r.x;
		pLeft->y = r.y;
		pLeft->w = r.w - Cut;
		pLeft->h = r.h;
	}

	if(pRight)
	{
		pRight->x = r.x + r.w - Cut;
		pRight->y = r.y;
		pRight->w = Cut;
		pRight->h = r.h;
	}
}

void CUIRect::Margin(vec2 Cut, CUIRect *pOtherRect) const
{
	CUIRect r = *this;
	Cut = vec2(SnapWidth(Cut.x), SnapHeight(Cut.y));

	pOtherRect->x = r.x + Cut.x;
	pOtherRect->y = r.y + Cut.y;
	pOtherRect->w = r.w - 2 * Cut.x;
	pOtherRect->h = r.h - 2 * Cut.y;
}

void CUIRect::Margin(float Cut, CUIRect *pOtherRect) const
{
	Margin(vec2(Cut, Cut), pOtherRect);
}

void CUIRect::VMargin(float Cut, CUIRect *pOtherRect) const
{
	Margin(vec2(Cut, 0.0f), pOtherRect);
}

void CUIRect::HMargin(float Cut, CUIRect *pOtherRect) const
{
	Margin(vec2(0.0f, Cut), pOtherRect);
}

bool CUIRect::Inside(vec2 Point) const
{
	return Point.x >= x && Point.x < x + w && Point.y >= y && Point.y < y + h;
}

void CUIRect::Draw(ColorRGBA Color, int Corners, float Rounding) const
{
	const CUIRect Rect = Snapped();
	ms_pGraphics->DrawRect(Rect.x, Rect.y, Rect.w, Rect.h, Color, ms_CellSize.x == 0.0f ? Corners : IGraphics::CORNER_NONE, Rounding);
}

void CUIRect::Draw4(ColorRGBA ColorTopLeft, ColorRGBA ColorTopRight, ColorRGBA ColorBottomLeft, ColorRGBA ColorBottomRight, int Corners, float Rounding) const
{
	const CUIRect Rect = Snapped();
	ms_pGraphics->DrawRect4(Rect.x, Rect.y, Rect.w, Rect.h, ColorTopLeft, ColorTopRight, ColorBottomLeft, ColorBottomRight, ms_CellSize.x == 0.0f ? Corners : IGraphics::CORNER_NONE, Rounding);
}

void CUIRect::DrawOutline(ColorRGBA Color) const
{
	const IGraphics::CLineItem aArray[] = {
		IGraphics::CLineItem(x, y, x + w, y),
		IGraphics::CLineItem(x + w, y, x + w, y + h),
		IGraphics::CLineItem(x + w, y + h, x, y + h),
		IGraphics::CLineItem(x, y + h, x, y)};
	ms_pGraphics->TextureClear();
	ms_pGraphics->LinesBegin();
	ms_pGraphics->SetColor(Color);
	ms_pGraphics->LinesDraw(aArray, std::size(aArray));
	ms_pGraphics->LinesEnd();
}
