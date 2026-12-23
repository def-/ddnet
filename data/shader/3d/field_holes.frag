// Measures how large the transparent places inside of solid tiles are, see HOLE_SCALE.
uniform sampler2D gOpacitySampler;
uniform sampler2D gCellSampler;
uniform vec4 gChannel; // the one that holds the opacity

noperspective in vec2 Uv;
out vec4 Result; // x: width, y: height

const float MAX_LENGTH = 1.5; // in tiles, larger holes are treated as if they had no end
const float STEP = 0.125;
const float NO_END = 100.0;

float OpacityAt(vec2 Pos, float Lod)
{
	return dot(textureLod(gOpacitySampler, ShapeUv(Pos), Lod), gChannel);
}

// length of the way to the art, or NO_END if it leads to a tile that is not solid
float WayToArt(vec2 Pos, vec2 Way)
{
	const int NUM_FINE = 4;
	float Lod = max(log2(STEP / gShapePx.z), 0.0);
	for(float Dist = STEP; Dist <= MAX_LENGTH; Dist += STEP)
	{
		vec2 Next = Pos + Way * Dist;
		// this finds even thin parts of the art, but not exactly
		if(OpacityAt(Next, Lod) > 0.3)
		{
			float Last = 0.0;
			for(int i = -NUM_FINE; i <= NUM_FINE; ++i)
			{
				float Exact = Dist + STEP * float(i) / float(NUM_FINE);
				float Opacity = OpacityAt(Pos + Way * Exact, 0.0);
				if(Opacity >= 0.5)
					return max(Exact - STEP / float(NUM_FINE) * (Opacity - 0.5) / max(Opacity - Last, 0.01), 0.0);
				Last = Opacity;
			}
		}
		if((FlagsAt(gCellSampler, Next) & SOLID) == 0)
			return NO_END;
	}
	return MAX_LENGTH;
}

void main()
{
	Result = vec4(0.0);
	vec2 Pos = ShapeUvToPos(Uv);
	if(OpacityAt(Pos, 0.0) >= 0.5)
		return;
	Result = vec4(1.0);
	if((FlagsAt(gCellSampler, Pos) & SOLID) == 0)
		return;
	Result.x = min((WayToArt(Pos, vec2(1.0, 0.0)) + WayToArt(Pos, vec2(-1.0, 0.0))) * HOLE_SCALE, 1.0);
	Result.y = min((WayToArt(Pos, vec2(0.0, 1.0)) + WayToArt(Pos, vec2(0.0, -1.0))) * HOLE_SCALE, 1.0);
}
