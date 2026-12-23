#ifndef GAME_CLIENT_COMPONENTS_WORLD3D_SHAPE_H
#define GAME_CLIENT_COMPONENTS_WORLD3D_SHAPE_H

#include <engine/graphics3d.h>

#include <array>
#include <cstddef>
#include <cstdint>

enum class ESide
{
	LEFT,
	RIGHT,
	TOP,
	BOTTOM,
	NUM,
};

constexpr ESide OppositeSide(ESide Side)
{
	return (ESide)((int)Side ^ 1);
}

/**
 * A small picture of the opacity of a tile that tells which part of it is filled.
 */
class CTileShape
{
public:
	static constexpr int SIZE = Freeze3DShape::SIZE;
	static constexpr int NUM_PIXELS = SIZE * SIZE;
	/**
	 * Rows of pixels from the top left corner.
	 */
	std::array<uint8_t, NUM_PIXELS> m_aPixels = {};

	/**
	 * Sets the opacity to the one of a part of a picture.
	 *
	 * @param pPixels First pixel of the part in RGBA format.
	 * @param Width Width of the part in pixels.
	 * @param Height Height of the part in pixels.
	 * @param PictureWidth Width of the whole picture in pixels.
	 */
	void Measure(const uint8_t *pPixels, int Width, int Height, int PictureWidth);
	/**
	 * Cleans up the shape, so its pixels are filled or empty except for the ones at the outline. Does nothing
	 * when it is called again.
	 *
	 * @return `false` if the tile does not look like a part of something solid with a clear outline. This is
	 *         the case for patterns, symbols, frames and soft edges.
	 */
	bool FindOutline();
	/**
	 * @return The shape when the tile is drawn with these flags.
	 */
	CTileShape Turned(int TileFlags) const;
	/**
	 * Fills everything that is filled in another shape.
	 */
	void Add(const CTileShape &Other);
	/**
	 * Removes everything that is filled in another shape.
	 */
	void Remove(const CTileShape &Other);

	/**
	 * @return Part of the tile that is filled.
	 */
	float Filled() const;
	/**
	 * @return `true` if nothing that can be seen is missing.
	 */
	bool IsFilled() const { return Filled() >= 0.98f; }
	/**
	 * @return `true` if only the space next to one of the corners is filled, outside of a circle around the
	 *         opposite corner.
	 */
	bool IsCornerPiece() const;
	/**
	 * @return `true` if this and another shape next to it are connected.
	 */
	bool IsConnected(ESide Side, const CTileShape &Other) const;

private:
	bool RemoveSoftEdges();
	bool SimplifyParts();
	/**
	 * @return A bit for each pixel next to a side that tells if it is filled.
	 */
	uint32_t FilledAtSide(ESide Side) const;

	bool m_IsSimplified = false;
	bool m_HasOutline = false;
};

#endif
