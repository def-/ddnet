#include "image.h"

#include <base/str.h>

#include <engine/gfx/image_manipulation.h>
#include <engine/storage.h>

#include <game/mapitems.h>

CEditorImage::CEditorImage(CEditorMap *pMap) :
	CMapObject(pMap),
	m_Automapper(pMap)
{
	m_Texture.Invalidate();
}

CEditorImage::~CEditorImage()
{
	Graphics()->UnloadTexture(&m_Texture);
}

void CEditorImage::OnAttach(CEditorMap *pMap)
{
	CMapObject::OnAttach(pMap);
	m_Automapper.OnAttach(pMap);
}

void CEditorImage::AnalyseTileFlags()
{
	if(m_pData == nullptr)
		return;

	std::fill(std::begin(m_aTileFlags), std::end(m_aTileFlags), 0);

	size_t TileWidth = m_Width / 16;
	size_t TileHeight = m_Height / 16;
	if(TileWidth == TileHeight && m_Format == CImageInfo::FORMAT_RGBA)
	{
		int TileId = 0;
		for(size_t ty = 0; ty < 16; ty++)
			for(size_t tx = 0; tx < 16; tx++, TileId++)
			{
				bool Opaque = true;
				for(size_t x = 0; x < TileWidth; x++)
					for(size_t y = 0; y < TileHeight; y++)
					{
						size_t p = (ty * TileWidth + y) * m_Width + tx * TileWidth + x;
						if(m_pData[p * 4 + 3] < 250)
						{
							Opaque = false;
							break;
						}
					}

				if(Opaque)
					m_aTileFlags[TileId] |= TILEFLAG_OPAQUE;
			}
	}
}

void CEditorImage::LoadExternalData()
{
#if defined(CONF_LOW_MEMORY)
	char aFilename[IO_MAX_PATH_LENGTH];
	str_format(aFilename, sizeof(aFilename), "mapres/%s.png", m_aName);
	if(m_External && m_pData == nullptr && Graphics()->LoadPng(*this, aFilename, IStorage::TYPE_ALL))
		ConvertToRgba(*this);
#endif
}

void CEditorImage::UnloadExternalData()
{
#if defined(CONF_LOW_MEMORY)
	if(m_External)
	{
		AnalyseTileFlags();
		const size_t Width = m_Width;
		const size_t Height = m_Height;
		CImageInfo::Free();
		m_Width = Width;
		m_Height = Height;
	}
#endif
}

void CEditorImage::Free()
{
	Graphics()->UnloadTexture(&m_Texture);
	m_Automapper.Unload();
	CImageInfo::Free();
}

CEditorImage &CEditorImage::operator=(CImageInfo &&Other)
{
	CImageInfo *pThis = this;
	*pThis = std::move(Other);
	return *this;
}
