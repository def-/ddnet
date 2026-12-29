#ifndef ENGINE_CLIENT_BACKEND_SOFTWARE_BACKEND_SOFTWARE_H
#define ENGINE_CLIENT_BACKEND_SOFTWARE_BACKEND_SOFTWARE_H

#include "rasterizer.h"

#include <engine/client/backend/backend_base.h>

#include <memory>
#include <vector>

struct SDL_Surface;

class CCommandProcessorFragment_Software : public CCommandProcessorFragment_GLBase
{
	class CTexture
	{
	public:
		std::unique_ptr<CRasterTexture> m_pImage;
		std::unique_ptr<CRasterTexture> m_pLayers;

		size_t MemoryUsage() const;
	};

	class CTextVertex
	{
	public:
		vec2 m_Pos;
		vec2 m_Tex;
		uint32_t m_Color;
	};

	class CTile
	{
	public:
		uint16_t m_X;
		uint8_t m_Orientation;
		uint8_t m_Index;
	};

	class CBorderTile
	{
	public:
		ivec2 m_Pos;
		uint8_t m_Orientation;
		uint8_t m_Index;
	};

	class CTileBuffer
	{
	public:
		std::vector<CTile> m_vTiles;
		std::vector<CBorderTile> m_vBorderTiles;
	};

	SDL_Window *m_pWindow = nullptr;
	SDL_Surface *m_pSurface = nullptr;
	std::vector<uint16_t> m_vPixels;
	uint16_t *m_pPixels = nullptr;
	int m_Stride = 0;
	int m_ViewportX = 0;
	int m_ViewportY = 0;
	int m_ViewportWidth = 0;
	int m_ViewportHeight = 0;
	int m_Width = 0;
	int m_Height = 0;
	int m_MaxTextureSize = 0;

	CRasterizer m_Rasterizer;
	std::vector<CTexture> m_vTextures;
	std::vector<std::vector<uint8_t>> m_vBufferObjects;
	std::vector<int> m_vTextBufferObjects;
	std::vector<CTileBuffer> m_vTileBuffers;
	std::atomic<uint64_t> *m_pTextureMemoryUsage = nullptr;

	CTexture &Texture(int Slot);
	void SetTexture(int Slot, CTexture &&NewTexture);
	void UpdateTarget();
	bool SetState(const CCommandBuffer::SState &State, bool Layered);
	vec2 Scale(const CCommandBuffer::SState &State) const;
	bool BeginTiles(const CCommandBuffer::SState &State, const ColorRGBA &Color, ivec2 First, ivec2 Last);
	template<typename TCommand>
	void Render(const TCommand *pCommand, bool Layered);
	void ShowIndexed();
	void ReadImage(uint8_t *pData);

	void Cmd_Init(const SCommand_Init *pCommand);
	void Cmd_Texture_Create(const CCommandBuffer::SCommand_Texture_Create *pCommand);
	void Cmd_TextTextures_Create(const CCommandBuffer::SCommand_TextTextures_Create *pCommand);
	void Cmd_TextTexture_Update(const CCommandBuffer::SCommand_TextTexture_Update *pCommand);
	template<typename TCommand>
	void Cmd_CreateBufferObject(const TCommand *pCommand);
	void Cmd_UpdateBufferObject(const CCommandBuffer::SCommand_UpdateBufferObject *pCommand);
	void Cmd_CreateBufferContainer(const CCommandBuffer::SCommand_CreateBufferContainer *pCommand);
	void Cmd_DeleteBufferContainer(const CCommandBuffer::SCommand_DeleteBufferContainer *pCommand);
	void Cmd_RenderText(const CCommandBuffer::SCommand_RenderText *pCommand);
	void Cmd_RenderTileLayer(const CCommandBuffer::SCommand_RenderTileLayer *pCommand);
	void Cmd_RenderBorderTile(const CCommandBuffer::SCommand_RenderBorderTile *pCommand);
	void Cmd_Swap();
	void Cmd_VSync(const CCommandBuffer::SCommand_VSync *pCommand);
	void Cmd_MultiSampling(const CCommandBuffer::SCommand_MultiSampling *pCommand);
	void Cmd_ReadPixel(const CCommandBuffer::SCommand_TrySwapAndReadPixel *pCommand);
	void Cmd_Screenshot(const CCommandBuffer::SCommand_TrySwapAndScreenshot *pCommand);
	void Cmd_Update_Viewport(const CCommandBuffer::SCommand_Update_Viewport *pCommand);

protected:
	bool GetPresentedImageData(uint32_t &Width, uint32_t &Height, CImageInfo::EImageFormat &Format, std::vector<uint8_t> &vDstData) override;

public:
	ERunCommandReturnTypes RunCommand(const CCommandBuffer::SCommand *pBaseCommand) override;
};

#endif
