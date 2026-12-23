#include "opengl_world3d.h"

#if !defined(CONF_BACKEND_OPENGL_ES)

#include <base/dbg.h>
#include <base/log.h>
#include <base/math.h>

#include <engine/storage.h>

#include <GL/glew.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

static constexpr float TILE_SIZE = 32.0f;
static constexpr float FAR_AWAY = -9.0f; // same as in shader/3d/common.glsl

// texture units that stay bound while the layers of the map are drawn
static constexpr int UNIT_CELLS = 4;
static constexpr int UNIT_FIELD = 5;
static constexpr int UNIT_WORLD = 6;
static constexpr int UNIT_TRANSLUCENT = 8;
static constexpr int UNIT_FRONT = 10;
static constexpr int UNIT_BEHIND = 11;

// texture units of the objects
static constexpr int UNIT_PICTURE = 0;
static constexpr int UNIT_OUTLINE = 1;
static constexpr int UNIT_PAINT = 2;
static constexpr int UNIT_INFLATION = 3;
static constexpr int UNIT_EYES = 7;
static constexpr int UNIT_MARKING = 9;

static constexpr int INFLATION_SIZE = 128;
static constexpr int INFLATIONS_PER_FRAME = 2;

namespace
{
	using TVector = std::array<float, 4>;

	// has the same layout as the block in shader/3d/common.glsl
	class CFrameUniforms
	{
	public:
		TVector m_Eye;
		TVector m_View;
		TVector m_Screen;
		TVector m_Shape;
		TVector m_ShapePx;
		TVector m_Slab;
		TVector m_Sun;
		TVector m_SunColor;
		TVector m_SkyColor;
		TVector m_SideColor;
		TVector m_GroundColor;
		TVector m_FreezeColor;
		TVector m_Map;
		TVector m_Effect;
		std::array<TVector, C3DFrame::MAX_LIGHTS> m_aLightPos;
		std::array<TVector, C3DFrame::MAX_LIGHTS> m_aLightEnd;
		std::array<TVector, C3DFrame::MAX_LIGHTS> m_aLightColor;
	};
}

static TVector ToVector(const ColorRGBA &Color)
{
	return {Color.r, Color.g, Color.b, Color.a};
}

static vec2 AtDepth(const C3DFrame &Frame, vec2 Pos, float Depth)
{
	return Frame.m_Eye + (Pos - Frame.m_Eye) * (1.0f - Depth / Frame.m_EyeDistance);
}

// ------------ programs

void COpenGLWorld3D::CProgram::SetSampler(const char *pName, int Unit)
{
	const int Loc = Location(pName);
	if(Loc != -1)
		SetUniform(Loc, Unit);
}

int COpenGLWorld3D::CProgram::Location(const char *pName)
{
	const auto It = m_Locations.find(pName);
	if(It != m_Locations.end())
		return It->second;
	const int Loc = GetUniformLoc(pName);
	m_Locations[pName] = Loc;
	return Loc;
}

TWGLuint COpenGLWorld3D::LoadShader(const std::vector<const char *> &vpFiles, int Type, const std::string &Defines)
{
	std::vector<std::string> vSources;
	vSources.push_back("#version 330 core\n" + Defines);
	for(size_t i = 0; i < vpFiles.size(); ++i)
	{
		char *pSource = m_pStorage->ReadFileStr(vpFiles[i], IStorage::TYPE_ALL);
		if(pSource == nullptr)
		{
			log_error("gfx/opengl/3d", "Failed to open shader file '%s'", vpFiles[i]);
			return 0;
		}
		vSources.push_back("#line 1 " + std::to_string(i + 1) + "\n" + pSource + "\n");
		free(pSource);
	}

	std::vector<const char *> vpSources;
	vpSources.reserve(vSources.size());
	for(const std::string &Source : vSources)
		vpSources.push_back(Source.c_str());

	const TWGLuint Shader = glCreateShader(Type);
	glShaderSource(Shader, vpSources.size(), vpSources.data(), nullptr);
	glCompileShader(Shader);

	GLint Status = GL_FALSE;
	glGetShaderiv(Shader, GL_COMPILE_STATUS, &Status);
	if(Status == GL_FALSE)
	{
		char aLog[4096] = "";
		glGetShaderInfoLog(Shader, sizeof(aLog), nullptr, aLog);
		log_error("gfx/opengl/3d", "Failed to compile shader file '%s'. The compiler returned:\n%s", vpFiles.back(), aLog);
		glDeleteShader(Shader);
		return 0;
	}
	return Shader;
}

bool COpenGLWorld3D::LinkProgram(CGLSLProgram *pProgram, const std::vector<const char *> &vpVertexFiles, const std::vector<const char *> &vpFragmentFiles, const std::string &Defines)
{
	const TWGLuint VertexShader = LoadShader(vpVertexFiles, GL_VERTEX_SHADER, Defines);
	const TWGLuint FragmentShader = LoadShader(vpFragmentFiles, GL_FRAGMENT_SHADER, Defines);
	bool Success = false;
	if(VertexShader != 0 && FragmentShader != 0)
	{
		pProgram->CreateProgram();
		glAttachShader(pProgram->GetProgramId(), VertexShader);
		glAttachShader(pProgram->GetProgramId(), FragmentShader);
		Success = pProgram->LinkProgram();
		if(Success)
		{
			const GLuint Block = glGetUniformBlockIndex(pProgram->GetProgramId(), "Frame3D");
			if(Block != GL_INVALID_INDEX)
				glUniformBlockBinding(pProgram->GetProgramId(), Block, 0);
		}
	}
	if(VertexShader != 0)
		glDeleteShader(VertexShader);
	if(FragmentShader != 0)
		glDeleteShader(FragmentShader);
	return Success;
}

std::unique_ptr<COpenGLWorld3D::CProgram> COpenGLWorld3D::LoadProgram(const char *pVertexFile, const char *pFragmentFile, bool NeedsLight)
{
	std::vector<const char *> vpFragmentFiles = {"shader/3d/common.glsl"};
	if(NeedsLight)
		vpFragmentFiles.push_back("shader/3d/light.glsl");
	vpFragmentFiles.push_back(pFragmentFile);
	auto pProgram = std::make_unique<CProgram>();
	std::vector<const char *> vpVertexFiles = vpFragmentFiles;
	vpVertexFiles.back() = pVertexFile;
	if(!LinkProgram(pProgram.get(), vpVertexFiles, vpFragmentFiles, ""))
		return nullptr;
	pProgram->UseProgram();
	pProgram->SetSampler("gCellSampler", UNIT_CELLS);
	if(NeedsLight)
	{
		pProgram->SetSampler("gFieldSampler", UNIT_FIELD);
		pProgram->SetSampler("gTranslucentSampler", UNIT_TRANSLUCENT);
	}
	return pProgram;
}

bool COpenGLWorld3D::LoadLayerPrograms(int MaxQuads)
{
	static constexpr const char *VARIANT_DEFINES[] = {"#define TW_3D_SHAPE\n", "#define TW_3D_SURFACE\n", "#define TW_3D_FLAT\n"};
	static_assert(std::size(VARIANT_DEFINES) == (size_t)ELayerVariant::NUM);
	const std::vector<const char *> vpFragmentFiles = {"shader/3d/common.glsl", "shader/3d/light.glsl", "shader/3d/layer.frag"};

	const auto &&InitProgram = [&](auto *pProgram) {
		pProgram->UseProgram();
		pProgram->m_LocPos = pProgram->GetUniformLoc("gPos");
		pProgram->m_LocTextureSampler = pProgram->GetUniformLoc("gTextureSampler");
		pProgram->m_LayerLocations.m_Layer = pProgram->GetUniformLoc("gLayer");
		pProgram->m_LayerLocations.m_Area = pProgram->GetUniformLoc("gLayerArea");
		pProgram->m_LayerLocations.m_Target = pProgram->GetUniformLoc("gTarget");
		const int LocCells = pProgram->GetUniformLoc("gCellSampler");
		if(LocCells != -1)
			pProgram->SetUniform(LocCells, UNIT_CELLS);
		const int LocField = pProgram->GetUniformLoc("gFieldSampler");
		if(LocField != -1)
			pProgram->SetUniform(LocField, UNIT_FIELD);
		const int LocWorld = pProgram->GetUniformLoc("gWorldSampler");
		if(LocWorld != -1)
			pProgram->SetUniform(LocWorld, UNIT_WORLD);
		const int LocFront = pProgram->GetUniformLoc("gFrontSampler");
		if(LocFront != -1)
			pProgram->SetUniform(LocFront, UNIT_FRONT);
	};

	for(size_t Variant = 0; Variant < (size_t)ELayerVariant::NUM; ++Variant)
	{
		for(int Textured = 0; Textured < 2; ++Textured)
		{
			for(int Special = 0; Special < 2; ++Special)
			{
				std::string Defines = VARIANT_DEFINES[Variant];
				if(Textured)
					Defines += "#define TW_TILE_TEXTURED\n";
				if(Special)
					Defines += "#define TW_3D_BORDER\n";
				auto pTileProgram = std::make_unique<CTileProgram>();
				if(!LinkProgram(pTileProgram.get(), {Special ? "shader/tile_border.vert" : "shader/tile.vert"}, vpFragmentFiles, Defines))
					return false;
				InitProgram(pTileProgram.get());
				pTileProgram->m_LocColor = pTileProgram->GetUniformLoc("gVertColor");
				pTileProgram->m_LocOffset = pTileProgram->GetUniformLoc("gOffset");
				pTileProgram->m_LocScale = pTileProgram->GetUniformLoc("gScale");
				m_aaapTilePrograms[Variant][Textured][Special] = std::move(pTileProgram);

				Defines = VARIANT_DEFINES[Variant];
				Defines += "#define TW_3D_QUAD\n#define TW_MAX_QUADS " + std::to_string(MaxQuads) + "\n";
				if(Textured)
					Defines += "#define TW_QUAD_TEXTURED\n";
				if(Special)
					Defines += "#define TW_QUAD_GROUPED\n";
				auto pQuadProgram = std::make_unique<CQuadProgram>();
				if(!LinkProgram(pQuadProgram.get(), {"shader/quad.vert"}, vpFragmentFiles, Defines))
					return false;
				InitProgram(pQuadProgram.get());
				pQuadProgram->m_LocColors = pQuadProgram->GetUniformLoc("gVertColors");
				pQuadProgram->m_LocRotations = pQuadProgram->GetUniformLoc("gRotations");
				pQuadProgram->m_LocOffsets = pQuadProgram->GetUniformLoc("gOffsets");
				pQuadProgram->m_LocQuadOffset = pQuadProgram->GetUniformLoc("gQuadOffset");
				m_aaapQuadPrograms[Variant][Textured][Special] = std::move(pQuadProgram);
			}
		}
	}
	return true;
}

bool COpenGLWorld3D::Init(IStorage *pStorage, int MaxQuads)
{
	m_pStorage = pStorage;

	glGenVertexArrays(1, &m_VertexArray);
	glGenBuffers(1, &m_FrameBuffer);
	glBindBuffer(GL_UNIFORM_BUFFER, m_FrameBuffer);
	glBufferData(GL_UNIFORM_BUFFER, sizeof(CFrameUniforms), nullptr, GL_STREAM_DRAW);
	glBindBuffer(GL_UNIFORM_BUFFER, 0);
	glGenFramebuffers(1, &m_InflateFramebuffer);

	glGenSamplers(m_aSamplers.size(), m_aSamplers.data());
	for(size_t i = 0; i < m_aSamplers.size(); ++i)
	{
		const bool Linear = i != (size_t)ESampler::NEAREST;
		const bool Mipmap = i == (size_t)ESampler::MIPMAP;
		glSamplerParameteri(m_aSamplers[i], GL_TEXTURE_MIN_FILTER, Mipmap ? GL_LINEAR_MIPMAP_LINEAR : (Linear ? GL_LINEAR : GL_NEAREST));
		glSamplerParameteri(m_aSamplers[i], GL_TEXTURE_MAG_FILTER, Linear ? GL_LINEAR : GL_NEAREST);
		glSamplerParameteri(m_aSamplers[i], GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
		glSamplerParameteri(m_aSamplers[i], GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	}

	m_pHolesProgram = LoadProgram("shader/3d/full.vert", "shader/3d/field_holes.frag", false);
	m_pFillProgram = LoadProgram("shader/3d/full.vert", "shader/3d/field_fill.frag", false);
	m_pMaskProgram = LoadProgram("shader/3d/full.vert", "shader/3d/field_mask.frag", false);
	m_pSeedProgram = LoadProgram("shader/3d/full.vert", "shader/3d/field_seed.frag", false);
	m_pReduceProgram = LoadProgram("shader/3d/full.vert", "shader/3d/field_reduce.frag", false);
	m_pFloodProgram = LoadProgram("shader/3d/full.vert", "shader/3d/field_flood.frag", false);
	m_pEnlargeProgram = LoadProgram("shader/3d/full.vert", "shader/3d/field_enlarge.frag", false);
	m_pFieldProgram = LoadProgram("shader/3d/full.vert", "shader/3d/field.frag", false);
	m_pFieldSmoothProgram = LoadProgram("shader/3d/full.vert", "shader/3d/field_smooth.frag", false);
	m_pSidesProgram = LoadProgram("shader/3d/full.vert", "shader/3d/sides.frag", true);
	m_pTranslucentProgram = LoadProgram("shader/3d/full.vert", "shader/3d/translucent.frag", true);
	m_pWorldProgram = LoadProgram("shader/3d/full.vert", "shader/3d/world.frag", true);
	m_pFreezeProgram = LoadProgram("shader/3d/full.vert", "shader/3d/freeze.frag", true);
	m_pShadowProgram = LoadProgram("shader/3d/shadow.vert", "shader/3d/shadow.frag", true);
	m_pSpriteProgram = LoadProgram("shader/3d/sprite.vert", "shader/3d/sprite.frag", true);
	m_pInflateSeedProgram = LoadProgram("shader/3d/full.vert", "shader/3d/inflate_seed.frag", false);
	m_pInflateDistanceProgram = LoadProgram("shader/3d/full.vert", "shader/3d/inflate_distance.frag", false);
	m_pInflateRimProgram = LoadProgram("shader/3d/full.vert", "shader/3d/inflate_rim.frag", false);
	m_pInflateWayProgram = LoadProgram("shader/3d/full.vert", "shader/3d/inflate_way.frag", false);
	m_pInflatePaintProgram = LoadProgram("shader/3d/full.vert", "shader/3d/inflate_paint.frag", false);
	m_pInflateSmoothProgram = LoadProgram("shader/3d/full.vert", "shader/3d/inflate_smooth.frag", false);
	m_pInflateStartProgram = LoadProgram("shader/3d/full.vert", "shader/3d/inflate_start.frag", false);
	m_pInflateProgram = LoadProgram("shader/3d/full.vert", "shader/3d/inflate.frag", false);
	m_pBlurProgram = LoadProgram("shader/3d/full.vert", "shader/3d/blur.frag", false);
	m_pFinalProgram = LoadProgram("shader/3d/full.vert", "shader/3d/final.frag", false);
	m_pAntialiasProgram = LoadProgram("shader/3d/full.vert", "shader/3d/antialias.frag", false);
	m_pCopyProgram = LoadProgram("shader/3d/full.vert", "shader/3d/copy.frag", false);
	if(!m_pHolesProgram || !m_pFillProgram || !m_pMaskProgram || !m_pSeedProgram || !m_pReduceProgram || !m_pFloodProgram || !m_pEnlargeProgram || !m_pFieldProgram || !m_pFieldSmoothProgram || !m_pSidesProgram ||
		!m_pTranslucentProgram || !m_pWorldProgram || !m_pFreezeProgram || !m_pShadowProgram || !m_pSpriteProgram || !m_pInflateSeedProgram ||
		!m_pInflateDistanceProgram || !m_pInflateRimProgram || !m_pInflateWayProgram ||
		!m_pInflatePaintProgram || !m_pInflateSmoothProgram || !m_pInflateStartProgram || !m_pInflateProgram || !m_pBlurProgram || !m_pFinalProgram || !m_pAntialiasProgram || !m_pCopyProgram)
	{
		return false;
	}
	return LoadLayerPrograms(MaxQuads);
}

void COpenGLWorld3D::Shutdown()
{
	for(auto &[_, Inflation] : m_Inflations)
		DestroyInflation(&Inflation);
	m_Inflations.clear();
	DestroyTargets();
	for(TWGLuint *pTexture : {&m_MapTexture, &m_FreezeTexture, &m_FreezeShapeTexture})
	{
		if(*pTexture != 0)
			glDeleteTextures(1, pTexture);
		*pTexture = 0;
	}
	glDeleteFramebuffers(1, &m_InflateFramebuffer);
	glDeleteSamplers(m_aSamplers.size(), m_aSamplers.data());
	glDeleteBuffers(1, &m_FrameBuffer);
	glDeleteVertexArrays(1, &m_VertexArray);
}

// ------------ pictures

bool COpenGLWorld3D::CreateTarget(CTarget *pTarget, int Width, int Height, int Format, bool Mipmaps)
{
	DestroyTarget(pTarget);
	pTarget->m_Width = Width;
	pTarget->m_Height = Height;
	glGenTextures(1, &pTarget->m_Texture);
	glBindTexture(GL_TEXTURE_2D, pTarget->m_Texture);
	const bool Half = Format == GL_RGBA16F || Format == GL_RG16F;
	const GLenum Channels = Format == GL_R8 ? GL_RED : (Format == GL_RG16F || Format == GL_RG8 ? GL_RG : GL_RGBA);
	glTexImage2D(GL_TEXTURE_2D, 0, Format, Width, Height, 0, Channels, Half ? GL_HALF_FLOAT : GL_UNSIGNED_BYTE, nullptr);
	if(Mipmaps)
		glGenerateMipmap(GL_TEXTURE_2D);
	else
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
	glGenFramebuffers(1, &pTarget->m_Framebuffer);
	glBindFramebuffer(GL_FRAMEBUFFER, pTarget->m_Framebuffer);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, pTarget->m_Texture, 0);
	return glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
}

void COpenGLWorld3D::DestroyTarget(CTarget *pTarget)
{
	if(pTarget->m_Texture != 0)
		glDeleteTextures(1, &pTarget->m_Texture);
	if(pTarget->m_Framebuffer != 0)
		glDeleteFramebuffers(1, &pTarget->m_Framebuffer);
	*pTarget = CTarget();
}

bool COpenGLWorld3D::ResizeScreenTargets(int Width, int Height)
{
	if(m_Color.m_Width == Width && m_Color.m_Height == Height)
		return true;

	for(TWGLuint *pTexture : {&m_SurfaceTexture, &m_DepthTexture})
	{
		if(*pTexture != 0)
			glDeleteTextures(1, pTexture);
		*pTexture = 0;
	}
	for(TWGLuint *pFramebuffer : {&m_WorldFramebuffer, &m_LitDepthFramebuffer})
	{
		if(*pFramebuffer != 0)
			glDeleteFramebuffers(1, pFramebuffer);
		*pFramebuffer = 0;
	}

	bool Success = CreateTarget(&m_Color, Width, Height, GL_RGBA8);
	Success &= CreateTarget(&m_Lit, Width, Height, GL_RGBA16F);
	Success &= CreateTarget(&m_Final, Width, Height, GL_RGBA8);
	const auto &&Divide = [](int Size, int Divisor) { return std::max(Size / Divisor, 1); };
	Success &= CreateTarget(&m_Half, Divide(Width, 2), Divide(Height, 2), GL_RGBA16F);
	for(CTarget &Small : m_aSmall)
		Success &= CreateTarget(&Small, Divide(Width, 4), Divide(Height, 4), GL_RGBA16F);
	for(size_t i = 0; i < m_aaBloom.size(); ++i)
	{
		for(CTarget &Bloom : m_aaBloom[i])
			Success &= CreateTarget(&Bloom, Divide(Width, 4 << i), Divide(Height, 4 << i), GL_RGBA16F);
	}

	glGenTextures(1, &m_SurfaceTexture);
	glBindTexture(GL_TEXTURE_2D, m_SurfaceTexture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, Width, Height, 0, GL_RGBA, GL_HALF_FLOAT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

	glGenTextures(1, &m_DepthTexture);
	glBindTexture(GL_TEXTURE_2D, m_DepthTexture);
	glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, Width, Height, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
	glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

	const GLenum aBuffers[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
	glGenFramebuffers(1, &m_WorldFramebuffer);
	glBindFramebuffer(GL_FRAMEBUFFER, m_WorldFramebuffer);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_Color.m_Texture, 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, m_SurfaceTexture, 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, m_DepthTexture, 0);
	glDrawBuffers(2, aBuffers);
	Success &= glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;

	glGenFramebuffers(1, &m_LitDepthFramebuffer);
	glBindFramebuffer(GL_FRAMEBUFFER, m_LitDepthFramebuffer);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, m_Lit.m_Texture, 0);
	glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, m_DepthTexture, 0);
	Success &= glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
	return Success;
}

bool COpenGLWorld3D::ResizeShapeTargets(int Width, int Height)
{
	if(m_Shape.m_Width == Width && m_Shape.m_Height == Height)
		return true;
	bool Success = CreateTarget(&m_Shape, Width, Height, GL_RGBA8, true);
	Success &= CreateTarget(&m_Holes, Width, Height, GL_RG8);
	for(CTarget &Filled : m_aFilled)
		Success &= CreateTarget(&Filled, Width, Height, GL_R8, true);
	Success &= CreateTarget(&m_Mask, Width, Height, GL_R8);
	for(CTarget &Seed : m_aSeeds)
		Success &= CreateTarget(&Seed, Width, Height, GL_RGBA16F);
	for(CTarget &HalfSeed : m_aHalfSeeds)
		Success &= CreateTarget(&HalfSeed, (Width + 1) / 2, (Height + 1) / 2, GL_RGBA16F);
	for(CTarget &Field : m_aFields)
		Success &= CreateTarget(&Field, Width, Height, GL_RG16F);
	return Success;
}

bool COpenGLWorld3D::ResizeTranslucentTargets(int Width, int Height)
{
	if(m_TranslucentMask.m_Width == Width && m_TranslucentMask.m_Height == Height)
		return true;
	bool Success = CreateTarget(&m_TranslucentMask, Width, Height, GL_R8);
	for(CTarget &Field : m_aTranslucentFields)
		Success &= CreateTarget(&Field, Width, Height, GL_RG16F);
	return Success;
}

void COpenGLWorld3D::DestroyTargets()
{
	for(CTarget *pTarget : {&m_Shape, &m_Holes, &m_Mask, &m_TranslucentMask, &m_Color, &m_Behind, &m_Lit, &m_World, &m_Final, &m_Half})
		DestroyTarget(pTarget);
	for(auto *paTargets : {&m_aFilled, &m_aSeeds, &m_aHalfSeeds, &m_aFields, &m_aTranslucentFields, &m_aSmall})
	{
		for(CTarget &Target : *paTargets)
			DestroyTarget(&Target);
	}
	for(auto &aBloom : m_aaBloom)
	{
		for(CTarget &Bloom : aBloom)
			DestroyTarget(&Bloom);
	}
	for(TWGLuint *pTexture : {&m_SurfaceTexture, &m_DepthTexture})
	{
		if(*pTexture != 0)
			glDeleteTextures(1, pTexture);
		*pTexture = 0;
	}
	for(TWGLuint *pFramebuffer : {&m_WorldFramebuffer, &m_LitDepthFramebuffer})
	{
		if(*pFramebuffer != 0)
			glDeleteFramebuffers(1, pFramebuffer);
		*pFramebuffer = 0;
	}
}

void COpenGLWorld3D::Bind(int Unit, TWGLuint Texture, ESampler Sampler)
{
	glActiveTexture(GL_TEXTURE0 + Unit);
	glBindTexture(GL_TEXTURE_2D, Texture);
	glBindSampler(Unit, m_aSamplers[(size_t)Sampler]);
}

void COpenGLWorld3D::Target(TWGLuint Framebuffer, int Width, int Height)
{
	glBindFramebuffer(GL_FRAMEBUFFER, Framebuffer);
	glViewport(0, 0, Width, Height);
}

void COpenGLWorld3D::DrawFull()
{
	glDrawArrays(GL_TRIANGLES, 0, 3);
}

void COpenGLWorld3D::Halve(TWGLuint Source)
{
	Target(m_Half.m_Framebuffer, m_Half.m_Width, m_Half.m_Height);
	m_pCopyProgram->UseProgram();
	m_pCopyProgram->SetSampler("gPictureSampler", 0);
	const float aCopy[] = {1.0f, 0.0f, 0.0f, 0.0f};
	m_pCopyProgram->SetUniformVec4(m_pCopyProgram->Location("gCopy"), 1, aCopy);
	Bind(0, Source, ESampler::LINEAR);
	DrawFull();
}

void COpenGLWorld3D::Blur(TWGLuint Source, std::array<CTarget, 2> &aTargets, float Threshold, float Spread)
{
	m_pBlurProgram->UseProgram();
	m_pBlurProgram->SetSampler("gPictureSampler", 0);
	for(int i = 0; i < 2; ++i)
	{
		Target(aTargets[i].m_Framebuffer, aTargets[i].m_Width, aTargets[i].m_Height);
		const float aWay[] = {i == 0 ? Spread / aTargets[i].m_Width : 0.0f, i == 1 ? Spread / aTargets[i].m_Height : 0.0f};
		m_pBlurProgram->SetUniformVec2(m_pBlurProgram->Location("gWay"), 1, aWay);
		m_pBlurProgram->SetUniform(m_pBlurProgram->Location("gThreshold"), i == 0 ? Threshold : 0.0f);
		Bind(0, i == 0 ? Source : aTargets[0].m_Texture, ESampler::LINEAR);
		DrawFull();
	}
}

// ------------ frame

void COpenGLWorld3D::SetMap(int Width, int Height, const C3DCell *pCells, const uint8_t *pFreezeColors, const uint8_t *pFreezeShapes)
{
	m_MapWidth = Width;
	m_MapHeight = Height;
	m_MapHasFreeze = false;
	for(size_t i = 0; i < (size_t)Width * Height && !m_MapHasFreeze; ++i)
		m_MapHasFreeze = (pCells[i].m_Flags & Map3DFlag::FREEZE) != 0;

	GLint Alignment;
	glGetIntegerv(GL_UNPACK_ALIGNMENT, &Alignment);
	glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
	glActiveTexture(GL_TEXTURE0);
	const auto &&Upload = [](TWGLuint *pTexture, int UploadWidth, int UploadHeight, GLint Format, GLenum Channels, const uint8_t *pData) {
		if(*pTexture == 0)
			glGenTextures(1, pTexture);
		glBindTexture(GL_TEXTURE_2D, *pTexture);
		glTexImage2D(GL_TEXTURE_2D, 0, Format, UploadWidth, UploadHeight, 0, Channels, GL_UNSIGNED_BYTE, pData);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
	};
	static_assert(sizeof(C3DCell) == 4);
	Upload(&m_MapTexture, Width, Height, GL_RGBA8, GL_RGBA, reinterpret_cast<const uint8_t *>(pCells));
	const uint8_t aNoColor[] = {0, 0, 0, 0};
	Upload(&m_FreezeTexture, m_MapHasFreeze ? Width : 1, m_MapHasFreeze ? Height : 1, GL_RGBA8, GL_RGBA, m_MapHasFreeze ? pFreezeColors : aNoColor);
	const int ShapesSize = m_MapHasFreeze ? Freeze3DShape::PICTURE_SIZE : 1;
	Upload(&m_FreezeShapeTexture, ShapesSize, ShapesSize, GL_R8, GL_RED, m_MapHasFreeze ? pFreezeShapes : aNoColor);
	glPixelStorei(GL_UNPACK_ALIGNMENT, Alignment);
}

void COpenGLWorld3D::UploadFrame()
{
	const C3DFrame &F = m_Frame;
	const float S = 1.0f / TILE_SIZE;
	const vec2 View = (F.m_ViewBottomRight - F.m_ViewTopLeft) * S;
	const vec2 Shape = (F.m_ShapeBottomRight - F.m_ShapeTopLeft) * S;
	const vec3 Sun = normalize(F.m_SunDirection);

	CFrameUniforms Uniforms;
	Uniforms.m_Eye = {F.m_Eye.x * S, F.m_Eye.y * S, F.m_EyeDistance * S, 0.0f};
	Uniforms.m_View = {F.m_ViewTopLeft.x * S, F.m_ViewTopLeft.y * S, View.x, View.y};
	Uniforms.m_Screen = {(float)m_Width, (float)m_Height, 1.0f / m_Width, 1.0f / m_Height};
	Uniforms.m_Shape = {F.m_ShapeTopLeft.x * S, F.m_ShapeTopLeft.y * S, Shape.x, Shape.y};
	Uniforms.m_ShapePx = {(float)m_Shape.m_Width, (float)m_Shape.m_Height, Shape.x / m_Shape.m_Width, F.m_ShapeRange * S};
	Uniforms.m_Slab = {F.m_FrontDepth * S, F.m_BackDepth * S, F.m_FreezeDepth * S, F.m_EdgeRadius * S};
	Uniforms.m_Sun = {Sun.x, Sun.y, Sun.z, F.m_Shadows};
	Uniforms.m_SunColor = ToVector(F.m_SunColor);
	Uniforms.m_SkyColor = ToVector(F.m_SkyColor);
	Uniforms.m_SideColor = ToVector(F.m_SideColor);
	Uniforms.m_GroundColor = ToVector(F.m_GroundColor);
	Uniforms.m_FreezeColor = ToVector(F.m_FreezeColor);
	Uniforms.m_Map = {(float)m_MapWidth, (float)m_MapHeight, F.m_Time, (float)F.m_NumLights};
	Uniforms.m_Effect = {F.m_Occlusion, F.m_HasTranslucentTerrain ? 1.0f : 0.0f, F.m_HasHalfTranslucentTerrain ? 1.0f : 0.0f, F.m_HasDarkTerrain ? 1.0f : 0.0f};
	for(int i = 0; i < C3DFrame::MAX_LIGHTS; ++i)
	{
		const C3DLight &Light = F.m_aLights[i];
		Uniforms.m_aLightPos[i] = {Light.m_Pos.x * S, Light.m_Pos.y * S, Light.m_Pos.z * S, Light.m_Radius * S};
		Uniforms.m_aLightEnd[i] = {Light.m_End.x * S, Light.m_End.y * S, Light.m_End.z * S, 0.0f};
		Uniforms.m_aLightColor[i] = {Light.m_Color.r * Light.m_Color.a, Light.m_Color.g * Light.m_Color.a, Light.m_Color.b * Light.m_Color.a, 0.0f};
	}

	glBindBuffer(GL_UNIFORM_BUFFER, m_FrameBuffer);
	glBufferData(GL_UNIFORM_BUFFER, sizeof(Uniforms), &Uniforms, GL_STREAM_DRAW);
	glBindBufferBase(GL_UNIFORM_BUFFER, 0, m_FrameBuffer);
}

bool COpenGLWorld3D::Begin(const C3DFrame &Frame, int ScreenX, int ScreenY, int ScreenWidth, int ScreenHeight, const ColorRGBA &ClearColor)
{
	m_Active = false;
	if(m_MapTexture == 0 || ScreenWidth <= 0 || ScreenHeight <= 0 || Frame.m_ShapeWidth <= 0 || Frame.m_ShapeHeight <= 0)
		return true;

	m_Frame = Frame;
	m_Frame.m_RenderScale = std::clamp(m_Frame.m_RenderScale, 0.25f, 2.0f);
	m_Frame.m_NumLights = std::clamp(m_Frame.m_NumLights, 0, C3DFrame::MAX_LIGHTS);
	m_Layer = C3DLayer();
	m_ScreenX = ScreenX;
	m_ScreenY = ScreenY;
	m_ScreenWidth = ScreenWidth;
	m_ScreenHeight = ScreenHeight;
	m_ClearColor = ClearColor;
	m_Width = std::max(round_to_int(ScreenWidth * m_Frame.m_RenderScale), 1);
	m_Height = std::max(round_to_int(ScreenHeight * m_Frame.m_RenderScale), 1);

	glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &m_ScreenFramebuffer);
	glActiveTexture(GL_TEXTURE0);
	glBindSampler(0, 0);
	const auto &&HasSize = [&](const CTarget &Screen) { return Screen.m_Width == m_Width && Screen.m_Height == m_Height; };
	if(!ResizeScreenTargets(m_Width, m_Height) || !ResizeShapeTargets(Frame.m_ShapeWidth, Frame.m_ShapeHeight) ||
		(m_Frame.m_CoversTees && !HasSize(m_World) && !CreateTarget(&m_World, m_Width, m_Height, GL_RGBA16F)) ||
		(m_Frame.NeedsBehindTerrain() && !HasSize(m_Behind) && !CreateTarget(&m_Behind, m_Width, m_Height, GL_RGBA8)) ||
		(m_Frame.m_HasTranslucentTerrain && !ResizeTranslucentTargets(m_aHalfSeeds[0].m_Width, m_aHalfSeeds[0].m_Height)))
	{
		log_error("gfx/opengl/3d", "Failed to create the pictures for the 3D rendering. Size=%dx%d Shape=%dx%d", m_Width, m_Height, Frame.m_ShapeWidth, Frame.m_ShapeHeight);
		DestroyTargets();
		glBindFramebuffer(GL_FRAMEBUFFER, m_ScreenFramebuffer);
		return false;
	}

	UploadFrame();
	Bind(UNIT_CELLS, m_MapTexture, ESampler::NEAREST);
	Bind(UNIT_FIELD, m_aFields[1].m_Texture, ESampler::LINEAR);
	// these are not always read, but they have to be valid
	Bind(UNIT_WORLD, m_MapTexture, ESampler::NEAREST);
	Bind(UNIT_FRONT, m_MapTexture, ESampler::NEAREST);
	Bind(UNIT_BEHIND, m_Frame.NeedsBehindTerrain() ? m_Behind.m_Texture : m_MapTexture, ESampler::NEAREST);
	Bind(UNIT_TRANSLUCENT, m_Frame.m_HasTranslucentTerrain ? m_aTranslucentFields[1].m_Texture : m_MapTexture, ESampler::LINEAR);
	m_InflationsLeft = INFLATIONS_PER_FRAME;
	m_Active = true;
	return true;
}

void COpenGLWorld3D::StartPass(E3DPass Pass)
{
	m_Pass = Pass;
	glBindVertexArray(m_VertexArray);
	glDisable(GL_SCISSOR_TEST);
	glDisable(GL_DEPTH_TEST);
	glDisable(GL_BLEND);
	glDepthRange(0.0, 1.0);
	glDepthMask(GL_TRUE);

	const auto &&Copy = [&](const CTarget &From, const CTarget &To) {
		glBindFramebuffer(GL_READ_FRAMEBUFFER, From.m_Framebuffer);
		glBindFramebuffer(GL_DRAW_FRAMEBUFFER, To.m_Framebuffer);
		glBlitFramebuffer(0, 0, m_Width, m_Height, 0, 0, m_Width, m_Height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
	};
	switch(Pass)
	{
	case E3DPass::TERRAIN_SHAPE:
	{
		Target(m_Shape.m_Framebuffer, m_Shape.m_Width, m_Shape.m_Height);
		const float aNothing[] = {0.0f, 0.0f, 0.0f, 0.0f};
		glClearBufferfv(GL_COLOR, 0, aNothing);
		break;
	}
	case E3DPass::BACKGROUND:
	{
		FillSmallHoles();
		CalculateField(false);
		if(m_Frame.m_HasTranslucentTerrain)
			CalculateField(true);
		Target(m_WorldFramebuffer, m_Width, m_Height);
		const float aColor[] = {m_ClearColor.r, m_ClearColor.g, m_ClearColor.b, 1.0f};
		const float aSurface[] = {0.0f, 0.0f, FAR_AWAY, 0.0f};
		const float Depth = 1.0f;
		glClearBufferfv(GL_COLOR, 0, aColor);
		glClearBufferfv(GL_COLOR, 1, aSurface);
		glClearBufferfv(GL_DEPTH, 0, &Depth);
		Target(m_Color.m_Framebuffer, m_Width, m_Height);
		break;
	}
	case E3DPass::BEHIND_TERRAIN:
		Copy(m_Color, m_Behind);
		Target(m_Behind.m_Framebuffer, m_Width, m_Height);
		break;
	case E3DPass::BACK_LAYERS:
		if(m_Frame.m_Blur > 0.0f)
		{
			Halve(m_Color.m_Texture);
			Blur(m_Half.m_Texture, m_aSmall, 0.0f, 1.0f);
		}
		Target(m_WorldFramebuffer, m_Width, m_Height);
		DrawSides(false);
		glDepthMask(GL_FALSE);
		break;
	case E3DPass::TERRAIN_FRONT:
	{
		LightWorld(false);
		if(m_Frame.m_HasHalfTranslucentTerrain)
			DrawSides(true);
		if(m_Frame.m_HasTranslucentTerrain)
			DrawTranslucentSides();
		Target(m_WorldFramebuffer, m_Width, m_Height);
		const float aNothing[] = {0.0f, 0.0f, 0.0f, 0.0f};
		glClearBufferfv(GL_COLOR, 0, aNothing);
		glDepthMask(GL_FALSE);
		break;
	}
	case E3DPass::WORLD:
	{
		LightWorld(true);
		if(m_Frame.m_CoversTees)
		{
			Copy(m_Lit, m_World);
			Bind(UNIT_WORLD, m_World.m_Texture, ESampler::NEAREST);
		}
		Target(m_LitDepthFramebuffer, m_Width, m_Height);
		const float Depth = 1.0f;
		glClearBufferfv(GL_DEPTH, 0, &Depth);
		break;
	}
	case E3DPass::FRONT_LAYERS:
		Bind(UNIT_FRONT, m_Color.m_Texture, ESampler::NEAREST);
		Target(m_Lit.m_Framebuffer, m_Width, m_Height);
		if(m_MapHasFreeze && m_Frame.m_FreezeColor.a > 0.0f)
			FillFreeze();
		break;
	}
}

void COpenGLWorld3D::FillSmallHoles()
{
	const auto &&CreateMipmap = [](const CTarget &Source) {
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, Source.m_Texture);
		glGenerateMipmap(GL_TEXTURE_2D);
	};
	CreateMipmap(m_Shape);
	// The second time fills the places where long holes cross each other
	const CTarget *pSource = &m_Shape;
	for(CTarget &Filled : m_aFilled)
	{
		const TVector Channel = pSource == &m_Shape ? TVector{0.0f, 0.0f, 0.0f, 1.0f} : TVector{1.0f, 0.0f, 0.0f, 0.0f};
		for(CProgram *pProgram : {m_pHolesProgram.get(), m_pFillProgram.get()})
		{
			const bool Fill = pProgram == m_pFillProgram.get();
			pProgram->UseProgram();
			pProgram->SetSampler("gOpacitySampler", 0);
			pProgram->SetUniformVec4(pProgram->Location("gChannel"), 1, Channel.data());
			Bind(0, pSource->m_Texture, ESampler::MIPMAP);
			if(Fill)
			{
				pProgram->SetSampler("gHoleSampler", 1);
				Bind(1, m_Holes.m_Texture, ESampler::NEAREST);
			}
			const CTarget &Result = Fill ? Filled : m_Holes;
			Target(Result.m_Framebuffer, Result.m_Width, Result.m_Height);
			DrawFull();
		}
		CreateMipmap(Filled);
		pSource = &Filled;
	}
}

void COpenGLWorld3D::CalculateField(bool Translucent)
{
	const CTarget &Mask = Translucent ? m_TranslucentMask : m_Mask;
	const std::array<CTarget, 2> &aFields = Translucent ? m_aTranslucentFields : m_aFields;
	const float WidthInTiles = (m_Frame.m_ShapeBottomRight.x - m_Frame.m_ShapeTopLeft.x) / TILE_SIZE;
	const float aFieldPx[] = {(float)Mask.m_Width, (float)Mask.m_Height, WidthInTiles / Mask.m_Width, m_Frame.m_ShapeRange / TILE_SIZE};
	const auto &&Draw = [&](CProgram *pProgram, const CTarget &Result) {
		const int LocFieldPx = pProgram->Location("gFieldPx");
		if(LocFieldPx != -1)
			pProgram->SetUniformVec4(LocFieldPx, 1, aFieldPx);
		Target(Result.m_Framebuffer, Result.m_Width, Result.m_Height);
		DrawFull();
	};

	m_pMaskProgram->UseProgram();
	m_pMaskProgram->SetSampler("gFilledSampler", 0);
	m_pMaskProgram->SetUniform(m_pMaskProgram->Location("gTranslucent"), Translucent ? 1.0f : 0.0f);
	Bind(0, m_aFilled.back().m_Texture, ESampler::MIPMAP);
	Draw(m_pMaskProgram.get(), Mask);

	// Every step of flooding looks at all pixels, so it is always done with half of the size.
	m_pSeedProgram->UseProgram();
	m_pSeedProgram->SetSampler("gMaskSampler", 0);
	m_pSeedProgram->SetSampler("gFreezeShapeSampler", 1);
	Bind(0, Mask.m_Texture, ESampler::NEAREST);
	Bind(1, m_FreezeShapeTexture, ESampler::LINEAR);
	Draw(m_pSeedProgram.get(), Translucent ? m_aHalfSeeds[0] : m_aSeeds[0]);
	if(!Translucent)
	{
		m_pReduceProgram->UseProgram();
		m_pReduceProgram->SetSampler("gSeedSampler", 0);
		Bind(0, m_aSeeds[0].m_Texture, ESampler::NEAREST);
		Draw(m_pReduceProgram.get(), m_aHalfSeeds[0]);
	}

	const float TexelSize = (m_Frame.m_ShapeBottomRight.x - m_Frame.m_ShapeTopLeft.x) / m_aHalfSeeds[0].m_Width;
	const float Range = m_Frame.m_ShapeRange / std::max(TexelSize, 0.01f);
	int Step = 1;
	while(Step * 2 - 1 < Range && Step < 512)
		Step *= 2;

	m_pFloodProgram->UseProgram();
	m_pFloodProgram->SetSampler("gSeedSampler", 0);
	int Source = 0;
	for(; Step >= 1; Step /= 2)
	{
		m_pFloodProgram->SetUniform(m_pFloodProgram->Location("gStep"), Step);
		Bind(0, m_aHalfSeeds[Source].m_Texture, ESampler::NEAREST);
		Source = 1 - Source;
		Draw(m_pFloodProgram.get(), m_aHalfSeeds[Source]);
	}

	if(!Translucent)
	{
		m_pEnlargeProgram->UseProgram();
		m_pEnlargeProgram->SetSampler("gSeedSampler", 0);
		m_pEnlargeProgram->SetSampler("gHalfSampler", 1);
		Bind(0, m_aSeeds[0].m_Texture, ESampler::NEAREST);
		Bind(1, m_aHalfSeeds[Source].m_Texture, ESampler::NEAREST);
		Draw(m_pEnlargeProgram.get(), m_aSeeds[1]);
	}

	m_pFieldProgram->UseProgram();
	m_pFieldProgram->SetSampler("gSeedSampler", 0);
	m_pFieldProgram->SetSampler("gMaskSampler", 1);
	m_pFieldProgram->SetSampler("gFreezeShapeSampler", 2);
	Bind(0, Translucent ? m_aHalfSeeds[Source].m_Texture : m_aSeeds[1].m_Texture, ESampler::NEAREST);
	Bind(1, Mask.m_Texture, ESampler::NEAREST);
	Bind(2, m_FreezeShapeTexture, ESampler::LINEAR);
	Draw(m_pFieldProgram.get(), aFields[0]);

	m_pFieldSmoothProgram->UseProgram();
	m_pFieldSmoothProgram->SetSampler("gFieldSampler", 0);
	Bind(0, aFields[0].m_Texture, ESampler::LINEAR);
	Draw(m_pFieldSmoothProgram.get(), aFields[1]);
}

void COpenGLWorld3D::DrawSides(bool HalfTranslucent)
{
	if(HalfTranslucent)
	{
		// on top of everything behind them, which already has its light
		Target(m_Lit.m_Framebuffer, m_Width, m_Height);
		glEnable(GL_BLEND);
		glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	}
	else
	{
		glEnable(GL_DEPTH_TEST);
		glDepthFunc(GL_ALWAYS);
	}
	m_pSidesProgram->UseProgram();
	m_pSidesProgram->SetSampler("gShapeSampler", 0);
	m_pSidesProgram->SetSampler("gSurfaceSampler", 1);
	m_pSidesProgram->SetUniform(m_pSidesProgram->Location("gHalfTranslucent"), HalfTranslucent ? 1.0f : 0.0f);
	Bind(0, m_Shape.m_Texture, ESampler::MIPMAP);
	// the surfaces are not read while they are drawn, but there has to be a valid picture
	Bind(1, HalfTranslucent ? m_SurfaceTexture : m_MapTexture, ESampler::NEAREST);
	DrawFull();
	glDepthFunc(GL_LEQUAL);
	glDisable(GL_DEPTH_TEST);
	glDisable(GL_BLEND);
}

void COpenGLWorld3D::DrawTranslucentSides()
{
	Target(m_Lit.m_Framebuffer, m_Width, m_Height);
	glEnable(GL_BLEND);
	glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	m_pTranslucentProgram->UseProgram();
	m_pTranslucentProgram->SetSampler("gSurfaceSampler", 0);
	m_pTranslucentProgram->SetSampler("gShapeSampler", 1);
	Bind(0, m_SurfaceTexture, ESampler::NEAREST);
	Bind(1, m_Shape.m_Texture, ESampler::MIPMAP);
	DrawFull();
	glDisable(GL_BLEND);
}

void COpenGLWorld3D::LightWorld(bool Front)
{
	Target(m_Lit.m_Framebuffer, m_Width, m_Height);
	if(Front)
	{
		glEnable(GL_BLEND);
		glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	}
	m_pWorldProgram->UseProgram();
	m_pWorldProgram->SetSampler("gColorSampler", 0);
	m_pWorldProgram->SetSampler("gSurfaceSampler", 1);
	m_pWorldProgram->SetSampler("gBlurSampler", 2);
	m_pWorldProgram->SetSampler("gShapeSampler", 3);
	m_pWorldProgram->SetSampler("gBehindSampler", UNIT_BEHIND);
	m_pWorldProgram->SetUniform(m_pWorldProgram->Location("gBlurAmount"), std::clamp(m_Frame.m_Blur, 0.0f, 1.0f));
	m_pWorldProgram->SetUniform(m_pWorldProgram->Location("gFront"), Front ? 1.0f : 0.0f);
	Bind(0, m_Color.m_Texture, ESampler::NEAREST);
	Bind(1, m_SurfaceTexture, ESampler::NEAREST);
	Bind(2, m_aSmall[1].m_Texture, ESampler::LINEAR);
	Bind(3, m_Shape.m_Texture, ESampler::MIPMAP);
	DrawFull();
	glDisable(GL_BLEND);

	if(Front && m_MapHasFreeze)
	{
		Halve(m_Lit.m_Texture);
		Blur(m_Half.m_Texture, m_aSmall, 0.0f, 1.0f);
	}
}

void COpenGLWorld3D::FillFreeze()
{
	glEnable(GL_BLEND);
	glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	m_pFreezeProgram->UseProgram();
	m_pFreezeProgram->SetSampler("gSurfaceSampler", 0);
	m_pFreezeProgram->SetSampler("gDepthSampler", 1);
	m_pFreezeProgram->SetSampler("gBlurSampler", 2);
	m_pFreezeProgram->SetSampler("gFreezeSampler", 3);
	Bind(0, m_SurfaceTexture, ESampler::NEAREST);
	Bind(1, m_DepthTexture, ESampler::NEAREST);
	Bind(2, m_aSmall[1].m_Texture, ESampler::LINEAR);
	Bind(3, m_FreezeTexture, ESampler::NEAREST);
	DrawFull();
	glDisable(GL_BLEND);
}

void COpenGLWorld3D::End()
{
	glBindVertexArray(m_VertexArray);
	glDisable(GL_SCISSOR_TEST);
	glDisable(GL_DEPTH_TEST);
	glDisable(GL_BLEND);
	glDepthRange(0.0, 1.0);
	glDepthMask(GL_TRUE);
	m_Active = false;

	if(m_Frame.m_DebugView != 0)
	{
		class CDebugView
		{
		public:
			TWGLuint m_Texture;
			TVector m_Copy;
		};
		const CDebugView aViews[] = {
			{m_Shape.m_Texture, {1.0f, 0.0f, 0.0f, 0.0f}},
			{m_Shape.m_Texture, {1.0f, 0.0f, 1.0f, 0.0f}},
			{m_aFields[1].m_Texture, {0.5f, 0.5f, 0.0f, 0.0f}},
			{m_Color.m_Texture, {1.0f, 0.0f, 0.0f, 0.0f}},
			{m_SurfaceTexture, {0.5f, 0.5f, 0.0f, 0.0f}},
			{m_Lit.m_Texture, {1.0f, 0.0f, 0.0f, 0.0f}},
		};
		const CDebugView &View = aViews[std::clamp(m_Frame.m_DebugView, 1, (int)std::size(aViews)) - 1];
		glBindFramebuffer(GL_FRAMEBUFFER, m_ScreenFramebuffer);
		glViewport(m_ScreenX, m_ScreenY, m_ScreenWidth, m_ScreenHeight);
		m_pCopyProgram->UseProgram();
		m_pCopyProgram->SetSampler("gPictureSampler", 0);
		m_pCopyProgram->SetUniformVec4(m_pCopyProgram->Location("gCopy"), 1, View.m_Copy.data());
		Bind(0, View.m_Texture, ESampler::LINEAR);
		DrawFull();
		return;
	}

	// glow around bright things
	const bool Bloom = m_Frame.m_Bloom > 0.0f;
	if(Bloom)
	{
		Halve(m_Lit.m_Texture);
		Blur(m_Half.m_Texture, m_aaBloom[0], 0.92f, 1.0f);
		for(size_t i = 1; i < m_aaBloom.size(); ++i)
			Blur(m_aaBloom[i - 1][1].m_Texture, m_aaBloom[i], 0.0f, 1.0f);
		glEnable(GL_BLEND);
		glBlendFunc(GL_ONE, GL_ONE);
		m_pCopyProgram->UseProgram();
		m_pCopyProgram->SetSampler("gPictureSampler", 0);
		const float aCopy[] = {0.8f, 0.0f, 0.0f, 0.0f};
		m_pCopyProgram->SetUniformVec4(m_pCopyProgram->Location("gCopy"), 1, aCopy);
		for(size_t i = m_aaBloom.size() - 1; i > 0; --i)
		{
			Target(m_aaBloom[i - 1][1].m_Framebuffer, m_aaBloom[i - 1][1].m_Width, m_aaBloom[i - 1][1].m_Height);
			Bind(0, m_aaBloom[i][1].m_Texture, ESampler::LINEAR);
			DrawFull();
		}
		glDisable(GL_BLEND);
	}

	Target(m_Final.m_Framebuffer, m_Width, m_Height);
	m_pFinalProgram->UseProgram();
	m_pFinalProgram->SetSampler("gPictureSampler", 0);
	m_pFinalProgram->SetSampler("gBloomSampler", 1);
	const float aFinal[] = {m_Frame.m_Bloom * 0.35f, m_Frame.m_Vignette, 0.0f, 0.0f};
	m_pFinalProgram->SetUniformVec4(m_pFinalProgram->Location("gFinal"), 1, aFinal);
	Bind(0, m_Lit.m_Texture, ESampler::NEAREST);
	Bind(1, Bloom ? m_aaBloom[0][1].m_Texture : m_Lit.m_Texture, ESampler::LINEAR);
	DrawFull();

	glBindFramebuffer(GL_FRAMEBUFFER, m_ScreenFramebuffer);
	glViewport(m_ScreenX, m_ScreenY, m_ScreenWidth, m_ScreenHeight);
	CProgram *pProgram = m_Frame.m_Antialiasing ? m_pAntialiasProgram.get() : m_pCopyProgram.get();
	pProgram->UseProgram();
	pProgram->SetSampler("gPictureSampler", 0);
	if(m_Frame.m_Antialiasing)
	{
		const float aPixel[] = {1.0f / m_Width, 1.0f / m_Height};
		pProgram->SetUniformVec2(pProgram->Location("gPixel"), 1, aPixel);
	}
	else
	{
		const float aCopy[] = {1.0f, 0.0f, 0.0f, 0.0f};
		pProgram->SetUniformVec4(pProgram->Location("gCopy"), 1, aCopy);
	}
	Bind(0, m_Final.m_Texture, ESampler::LINEAR);
	DrawFull();
}

// ------------ layers of the map

void COpenGLWorld3D::SetLayer(const C3DLayer &Layer)
{
	m_Layer = Layer;
}

bool COpenGLWorld3D::GetLayerVariant(ELayerVariant &Variant) const
{
	switch(m_Pass)
	{
	case E3DPass::TERRAIN_SHAPE:
		Variant = ELayerVariant::SHAPE;
		return true;
	case E3DPass::BACK_LAYERS:
	case E3DPass::TERRAIN_FRONT:
		Variant = ELayerVariant::SURFACE;
		return true;
	case E3DPass::FRONT_LAYERS:
	case E3DPass::BACKGROUND:
	case E3DPass::BEHIND_TERRAIN:
	case E3DPass::WORLD:
		Variant = ELayerVariant::FLAT;
		return true;
	}
	return false;
}

COpenGLWorld3D::CTileProgram *COpenGLWorld3D::TileProgram(bool Textured, bool Border)
{
	ELayerVariant Variant;
	if(!m_Active || !GetLayerVariant(Variant))
		return nullptr;
	return m_aaapTilePrograms[(size_t)Variant][Textured ? 1 : 0][Border ? 1 : 0].get();
}

COpenGLWorld3D::CQuadProgram *COpenGLWorld3D::QuadProgram(bool Textured, bool Grouped)
{
	ELayerVariant Variant;
	if(!m_Active || !GetLayerVariant(Variant))
		return nullptr;
	return m_aaapQuadPrograms[(size_t)Variant][Textured ? 1 : 0][Grouped ? 1 : 0].get();
}

void COpenGLWorld3D::PrepareLayer(const CLayerLocations &Locations)
{
	const bool Shape = m_Pass == E3DPass::TERRAIN_SHAPE;
	const int Width = Shape ? m_Shape.m_Width : m_Width;
	const int Height = Shape ? m_Shape.m_Height : m_Height;
	const float S = 1.0f / TILE_SIZE;

	glUniform4f(Locations.m_Layer, m_Layer.m_Depth * S, m_Layer.m_Index, (float)m_Layer.m_Part, m_Layer.m_Shade);
	glUniform2i(Locations.m_Area, m_Layer.m_AreaMask, m_Layer.m_AreaBits);

	vec2 TopLeft = m_Frame.m_ShapeTopLeft;
	vec2 BottomRight = m_Frame.m_ShapeBottomRight;
	if(!Shape)
	{
		TopLeft = AtDepth(m_Frame, m_Frame.m_ViewTopLeft, m_Layer.m_Depth);
		BottomRight = AtDepth(m_Frame, m_Frame.m_ViewBottomRight, m_Layer.m_Depth);
	}
	// the first row of pixels is at the bottom
	const float aTarget[] = {TopLeft.x * S, BottomRight.y * S, (BottomRight.x - TopLeft.x) * S / Width, (TopLeft.y - BottomRight.y) * S / Height};
	glUniform4fv(Locations.m_Target, 1, aTarget);

	if(Shape)
		glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
	else if(m_Pass == E3DPass::TERRAIN_FRONT)
		glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);

	if(m_Layer.m_Clip)
	{
		const int Left = std::clamp(round_to_int(m_Layer.m_ClipTopLeft.x * Width), 0, Width);
		const int Right = std::clamp(round_to_int(m_Layer.m_ClipBottomRight.x * Width), Left, Width);
		const int Top = std::clamp(round_to_int(m_Layer.m_ClipTopLeft.y * Height), 0, Height);
		const int Bottom = std::clamp(round_to_int(m_Layer.m_ClipBottomRight.y * Height), Top, Height);
		glScissor(Left, Height - Bottom, Right - Left, Bottom - Top);
		glEnable(GL_SCISSOR_TEST);
	}
	else
	{
		glDisable(GL_SCISSOR_TEST);
	}

	if(m_Pass == E3DPass::BACK_LAYERS)
	{
		// same as in shader/3d/sides.frag
		const double Depth = (8.0 - m_Layer.m_Depth * S) / 64.0;
		glEnable(GL_DEPTH_TEST);
		glDepthRange(Depth, Depth);
	}
}

// ------------ objects

void COpenGLWorld3D::DrawShadows(const C3DShadow *pShadows, int Num)
{
	glBindVertexArray(m_VertexArray);
	glDisable(GL_SCISSOR_TEST);
	glDisable(GL_DEPTH_TEST);
	glEnable(GL_BLEND);
	glBlendFunc(GL_DST_COLOR, GL_ZERO);
	m_pShadowProgram->UseProgram();
	m_pShadowProgram->SetSampler("gSurfaceSampler", 0);
	Bind(0, m_SurfaceTexture, ESampler::NEAREST);
	for(int i = 0; i < Num; ++i)
	{
		const float S = 1.0f / TILE_SIZE;
		const float aBall[] = {pShadows[i].m_Pos.x * S, pShadows[i].m_Pos.y * S, pShadows[i].m_Pos.z * S, pShadows[i].m_Radius * S};
		m_pShadowProgram->SetUniformVec4(m_pShadowProgram->Location("gBall"), 1, aBall);
		m_pShadowProgram->SetUniform(m_pShadowProgram->Location("gStrength"), pShadows[i].m_Strength);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	}
}

void COpenGLWorld3D::DestroyInflation(CInflation *pInflation)
{
	for(TWGLuint *pTexture : {&pInflation->m_Shape, &pInflation->m_Paint})
	{
		if(*pTexture != 0)
			glDeleteTextures(1, pTexture);
	}
	*pInflation = CInflation();
}

void COpenGLWorld3D::OnTextureDestroy(int Slot)
{
	for(auto It = m_Inflations.begin(); It != m_Inflations.end();)
	{
		if(std::get<0>(It->first) == Slot || std::get<1>(It->first) == Slot)
		{
			DestroyInflation(&It->second);
			It = m_Inflations.erase(It);
		}
		else
		{
			++It;
		}
	}
}

COpenGLWorld3D::CInflationKey COpenGLWorld3D::InflationKey(const C3DSprite &Sprite)
{
	return {Sprite.m_Picture.m_Texture, Sprite.m_Shape.m_Texture, Sprite.m_Picture.m_aPart[0], Sprite.m_Picture.m_aPart[1]};
}

COpenGLWorld3D::CInflation COpenGLWorld3D::Inflate(const C3DSprite &Sprite, const CSpriteTextures &Textures)
{
	const auto &&CreateGrid = [](int Width, int Height, int Format) {
		TWGLuint Grid;
		glGenTextures(1, &Grid);
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, Grid);
		glTexImage2D(GL_TEXTURE_2D, 0, Format, Width, Height, 0, GL_RGBA, GL_FLOAT, nullptr);
		return Grid;
	};
	const auto &&TargetGrid = [&](TWGLuint Grid, int Width, int Height) {
		glBindFramebuffer(GL_FRAMEBUFFER, m_InflateFramebuffer);
		glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Grid, 0);
		glViewport(0, 0, Width, Height);
	};
	const float Rim = Sprite.m_Rim / std::max(Sprite.m_Size.x, 1.0f);
	const int PictureWidth = std::max(round_to_int(Textures.m_Picture.m_Width * Sprite.m_Picture.m_aPart[2]), 1);
	const int PictureHeight = std::max(round_to_int(Textures.m_Picture.m_Height * Sprite.m_Picture.m_aPart[3]), 1);
	const float Aspect = PictureHeight / (float)PictureWidth;
	const auto &&GridHeight = [&](int GridWidth) { return std::max(round_to_int(GridWidth * Aspect), 2); };

	// long pictures get more points in their direction, the number of all points is always about the same
	const int Width = std::clamp(round_to_int(INFLATION_SIZE / std::sqrt(std::max(Aspect, 0.01f))), 4, 2 * INFLATION_SIZE);
	const int Height = GridHeight(Width);

	const bool HasShape = Textures.m_Shape.m_Texture != 0;
	const C3DPicture &Shape = HasShape ? Sprite.m_Shape : Sprite.m_Picture;
	const TWGLuint ShapeTexture = HasShape ? Textures.m_Shape.m_Texture : Textures.m_Picture.m_Texture;
	const auto &&UsePictures = [&](CProgram *pProgram, ESampler Sampler) {
		pProgram->UseProgram();
		pProgram->SetSampler("gTextureSampler", 0);
		pProgram->SetSampler("gOutlineSampler", 1);
		pProgram->SetUniformVec4(pProgram->Location("gPicture"), 1, Sprite.m_Picture.m_aPart.data());
		pProgram->SetUniformVec4(pProgram->Location("gOutline"), 1, Shape.m_aPart.data());
		Bind(0, Textures.m_Picture.m_Texture, Sampler);
		Bind(1, ShapeTexture, Sampler);
	};

	// Everything that has to be known about the shape is determined at the full size. Two grids are used
	// in turns.
	std::array<TWGLuint, 2> aShapes = {CreateGrid(Width, Height, GL_RGBA32F), CreateGrid(Width, Height, GL_RGBA32F)};
	int CurrentShape = 0;
	UsePictures(m_pInflateSeedProgram.get(), ESampler::MIPMAP);
	const float aSeed[] = {Sprite.m_FlatOutline ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f};
	m_pInflateSeedProgram->SetUniformVec4(m_pInflateSeedProgram->Location("gSeed"), 1, aSeed);
	TargetGrid(aShapes[CurrentShape], Width, Height);
	DrawFull();
	const auto &&DrawShape = [&](CProgram *pProgram, const char *pSampler, bool LastSteps) {
		pProgram->UseProgram();
		pProgram->SetSampler(pSampler, 0);
		const float aGrid[] = {(float)Width, (float)Height, Rim, LastSteps ? 1.0f : 0.0f};
		pProgram->SetUniformVec4(pProgram->Location("gGrid"), 1, aGrid);
		Bind(0, aShapes[CurrentShape], ESampler::NEAREST);
		CurrentShape = 1 - CurrentShape;
		TargetGrid(aShapes[CurrentShape], Width, Height);
		DrawFull();
	};
	DrawShape(m_pInflateDistanceProgram.get(), "gSeedSampler", false);
	const int NumRimSteps = std::min(round_to_int(Rim * Width) + 1, 16);
	// the colors of two pixels of the picture next to the outline are mixed with it
	const int NumLastSteps = std::clamp(2 * Width / PictureWidth, 2, 8);
	for(int i = 0; i < NumRimSteps + NumLastSteps; ++i)
		DrawShape(m_pInflateRimProgram.get(), "gRimSampler", i >= NumRimSteps);
	DrawShape(m_pInflateWayProgram.get(), "gRimSampler", false);

	const TWGLuint SharpPaint = CreateGrid(PictureWidth, PictureHeight, GL_RGBA8);
	UsePictures(m_pInflatePaintProgram.get(), ESampler::LINEAR);
	m_pInflatePaintProgram->SetSampler("gWaySampler", 2);
	Bind(2, aShapes[CurrentShape], ESampler::NEAREST);
	const auto &&DrawPaint = [&](TWGLuint Target) {
		TargetGrid(Target, PictureWidth, PictureHeight);
		DrawFull();
		glActiveTexture(GL_TEXTURE0);
		glBindTexture(GL_TEXTURE_2D, Target);
		glGenerateMipmap(GL_TEXTURE_2D);
	};
	DrawPaint(SharpPaint);
	const TWGLuint Paint = CreateGrid(PictureWidth, PictureHeight, GL_RGBA8);
	m_pInflateSmoothProgram->UseProgram();
	m_pInflateSmoothProgram->SetSampler("gPaintSampler", 1);
	m_pInflateSmoothProgram->SetSampler("gWaySampler", 2);
	Bind(1, SharpPaint, ESampler::MIPMAP);
	DrawPaint(Paint);
	glDeleteTextures(1, &SharpPaint);

	Bind(1, aShapes[CurrentShape], ESampler::LINEAR);

	// The first guess has creases, which vanish after a few steps. Most of them are done on a smaller
	// grid, because they reach further there.
	TWGLuint Solution = 0;
	for(const int Divisor : {2, 1})
	{
		const int LevelWidth = Width / Divisor;
		const int LevelHeight = GridHeight(LevelWidth);
		std::array<TWGLuint, 2> aGrids = {CreateGrid(LevelWidth, LevelHeight, GL_RG32F), CreateGrid(LevelWidth, LevelHeight, GL_RG32F)};
		int Current = 0;
		const auto &&DrawGrid = [&](CProgram *pProgram, TWGLuint Source, ESampler Sampler, bool Enlarge) {
			const float Spacing = 1.0f / LevelWidth;
			const float aGrid[] = {(float)LevelWidth, (float)LevelHeight, Spacing * Spacing, Enlarge ? 1.0f : 0.0f};
			pProgram->SetUniformVec4(pProgram->Location("gGrid"), 1, aGrid);
			if(Source != 0)
				Bind(0, Source, Sampler);
			TargetGrid(aGrids[Current], LevelWidth, LevelHeight);
			DrawFull();
		};

		if(Solution == 0)
		{
			m_pInflateStartProgram->UseProgram();
			m_pInflateStartProgram->SetSampler("gDistanceSampler", 1);
			DrawGrid(m_pInflateStartProgram.get(), 0, ESampler::LINEAR, false);
		}
		m_pInflateProgram->UseProgram();
		m_pInflateProgram->SetSampler("gInflateSampler", 0);
		m_pInflateProgram->SetSampler("gDistanceSampler", 1);
		if(Solution != 0)
		{
			DrawGrid(m_pInflateProgram.get(), Solution, ESampler::LINEAR, true);
			glDeleteTextures(1, &Solution);
		}
		const int NumSteps = Divisor * 8;
		for(int i = 0; i < NumSteps; ++i)
		{
			Current = 1 - Current;
			DrawGrid(m_pInflateProgram.get(), aGrids[1 - Current], ESampler::NEAREST, false);
		}
		Solution = aGrids[Current];
		glDeleteTextures(1, &aGrids[1 - Current]);
	}
	glDeleteTextures(aShapes.size(), aShapes.data());

	CInflation Inflation;
	Inflation.m_Shape = Solution;
	Inflation.m_Paint = Paint;
	return Inflation;
}

void COpenGLWorld3D::PrepareSprite(const C3DSprite &Sprite, const CSpriteTextures &Textures)
{
	const CInflationKey Key = InflationKey(Sprite);
	if(m_InflationsLeft == 0 || Textures.m_Picture.m_Texture == 0 || m_Inflations.contains(Key))
		return;
	--m_InflationsLeft;
	glBindVertexArray(m_VertexArray);
	glDisable(GL_SCISSOR_TEST);
	glDisable(GL_DEPTH_TEST);
	glDisable(GL_BLEND);
	m_Inflations[Key] = Inflate(Sprite, Textures);
	Target(m_Pass == E3DPass::FRONT_LAYERS ? m_Lit.m_Framebuffer : m_LitDepthFramebuffer, m_Width, m_Height);
}

void COpenGLWorld3D::BeginSprites()
{
	glBindVertexArray(m_VertexArray);
	glDisable(GL_SCISSOR_TEST);
	glEnable(GL_DEPTH_TEST);
	glDepthFunc(GL_LEQUAL);
	glDepthMask(GL_TRUE);
	glDepthRange(0.0, 1.0);
	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	m_pSpriteProgram->UseProgram();
	m_pSpriteProgram->SetSampler("gTextureSampler", UNIT_PICTURE);
	m_pSpriteProgram->SetSampler("gOutlineSampler", UNIT_OUTLINE);
	m_pSpriteProgram->SetSampler("gPaintSampler", UNIT_PAINT);
	m_pSpriteProgram->SetSampler("gInflateSampler", UNIT_INFLATION);
	m_pSpriteProgram->SetSampler("gEyeSampler", UNIT_EYES);
	m_pSpriteProgram->SetSampler("gMarkingSampler", UNIT_MARKING);
	// there has to be a valid texture everywhere, also where a sprite has none of its own and does not read it
	for(const int Unit : {UNIT_OUTLINE, UNIT_PAINT, UNIT_INFLATION, UNIT_EYES, UNIT_MARKING})
		Bind(Unit, m_MapTexture, ESampler::NEAREST);
}

void COpenGLWorld3D::DrawSprite(const C3DSprite &Sprite, const CSpriteTextures &Textures)
{
	if(Textures.m_Picture.m_Texture == 0)
		return;
	const auto It = m_Inflations.find(InflationKey(Sprite));
	const bool Flat = It == m_Inflations.end(); // its shape is not known yet

	const float S = 1.0f / TILE_SIZE;
	const vec2 Half = Sprite.m_Size * 0.5f * S;
	const float Thickness = Flat ? 0.0f : Sprite.m_Thickness;
	const float HalfDepth = 0.72f * 2.0f * std::min(Half.x, Half.y) * Thickness;
	const vec3 AxisZ = cross(Sprite.m_AxisX, Sprite.m_AxisY);
	const bool HasShape = Textures.m_Shape.m_Texture != 0;
	const bool HasMarking = Textures.m_Marking.m_Texture != 0;
	const bool HasEyes = Textures.m_Eyes.m_Texture != 0;
	const std::array<TVector, 15> aUniforms = {{
		{Sprite.m_Pos.x * S, Sprite.m_Pos.y * S, Sprite.m_Pos.z * S, Thickness},
		{Sprite.m_AxisX.x, Sprite.m_AxisX.y, Sprite.m_AxisX.z, Half.x},
		{Sprite.m_AxisY.x, Sprite.m_AxisY.y, Sprite.m_AxisY.z, Half.y},
		{AxisZ.x, AxisZ.y, AxisZ.z, HalfDepth},
		{Sprite.m_FlipX ? -1.0f : 1.0f, Sprite.m_FlipY ? -1.0f : 1.0f, HasShape ? 1.0f : 0.0f, HasMarking ? 1.0f : 0.0f},
		ToVector(Sprite.m_Color),
		{Sprite.m_Gloss, Sprite.m_Outline * S, (float)std::clamp(Sprite.m_Order, 0, 4094), 0.0f},
		{Sprite.m_aEyePos[0].x * S, Sprite.m_aEyePos[0].y * S, Sprite.m_aEyePos[1].x * S, Sprite.m_aEyePos[1].y * S},
		{std::max(Sprite.m_EyeSize.x * S, 0.001f), std::max(Sprite.m_EyeSize.y * S, 0.001f), HasEyes ? (float)Sprite.m_NumEyes : 0.0f, 0.0f},
		Sprite.m_Picture.m_aPart,
		Sprite.m_Shape.m_aPart,
		Sprite.m_Marking.m_aPart,
		Sprite.m_Eyes.m_aPart,
		ToVector(Sprite.m_MarkingColor),
		ToVector(Sprite.m_EyeColor),
	}};
	m_pSpriteProgram->SetUniformVec4(m_pSpriteProgram->Location("gSprite"), aUniforms.size(), aUniforms[0].data());
	Bind(UNIT_PICTURE, Textures.m_Picture.m_Texture, ESampler::MIPMAP);
	if(!Flat)
	{
		Bind(UNIT_PAINT, It->second.m_Paint, ESampler::MIPMAP);
		Bind(UNIT_INFLATION, It->second.m_Shape, ESampler::LINEAR);
	}
	if(HasShape)
		Bind(UNIT_OUTLINE, Textures.m_Shape.m_Texture, ESampler::MIPMAP);
	if(HasMarking)
		Bind(UNIT_MARKING, Textures.m_Marking.m_Texture, ESampler::MIPMAP);
	if(HasEyes)
		Bind(UNIT_EYES, Textures.m_Eyes.m_Texture, ESampler::MIPMAP);
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

void COpenGLWorld3D::EndSprites()
{
	glDisable(GL_DEPTH_TEST);
}

#endif
