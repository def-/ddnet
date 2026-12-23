// Cleans up the shape of the terrain: fills the joints between tiles and removes slivers at their
// edges. Both are recognized by looking at two opposite sides of a pixel.
uniform sampler2D gFilledSampler; // see field_fill.frag
uniform sampler2D gCellSampler;
uniform float gTranslucent; // 1 for the shape of the translucent terrain, 0 for everything else
uniform vec4 gFieldPx; // like gShapePx for the size of the field

noperspective in vec2 Uv;
out vec4 Result;

const vec2 DIRECTIONS[4] = vec2[4](vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(0.7071, 0.7071), vec2(0.7071, -0.7071));

float Shape(vec2 Pos, float Lod)
{
	float Filled = textureLod(gFilledSampler, Pos, Lod).r;
	if(gEffect.y < 0.5)
		return Filled;
	bool Translucent = (FlagsAt(gCellSampler, ShapeUvToPos(Pos)) & TRANSLUCENT) != 0;
	if(Translucent != (gTranslucent > 0.5))
		return 0.0;
	// everything that can be seen belongs to translucent terrain
	return Translucent ? min(Filled * 8.0, 1.0) : Filled;
}

void main()
{
	float C = Shape(Uv, 1.25);
	if(C < 0.5)
	{
		float Dist = 0.16 / gFieldPx.z;
		float Lod = clamp(log2(0.16 / gShapePx.z) - 0.5, 1.25, 4.0);
		for(int i = 0; i < 4; ++i)
		{
			vec2 Offset = DIRECTIONS[i] * Dist / gFieldPx.xy;
			C = max(C, min(Shape(Uv + Offset, Lod), Shape(Uv - Offset, Lod)));
		}
	}
	else
	{
		float Dist = max(0.07 / gFieldPx.z, 3.0);
		for(int i = 0; i < 4; ++i)
		{
			vec2 Offset = DIRECTIONS[i] * Dist / gFieldPx.xy;
			C = min(C, max(Shape(Uv + Offset, 1.25), Shape(Uv - Offset, 1.25)));
		}
	}
	Result = vec4(C);
}
