// Fills small holes in the art of the terrain. Only their sides could be seen, but nothing behind them. The
// front side stays transparent there, so it looks like in 2D.
uniform sampler2D gOpacitySampler;
uniform sampler2D gHoleSampler; // see field_holes.frag
uniform vec4 gChannel; // the one that holds the opacity

noperspective in vec2 Uv;
out vec4 Result;

const float MAX_WIDTH = 0.89 * HOLE_SCALE;
const float MAX_LENGTH = 1.5; // in tiles
const float STEP = 0.125;
const int MAX_WIDE_STEPS = 4;

// Follows a narrow hole in both directions. It is not small if it leads outside or to a larger hole.
bool IsSmall(vec2 Pos, vec2 Way)
{
	vec2 Across = abs(Way.yx);
	int NumWide = 0;
	for(float Dist = STEP; Dist <= MAX_LENGTH; Dist += STEP)
	{
		vec2 Size = textureLod(gHoleSampler, ShapeUv(Pos + Way * Dist), 0.0).xy;
		if(Size.x + Size.y == 0.0)
			return true;
		float Width = dot(Size, Across);
		NumWide = Width > MAX_WIDTH ? NumWide + 1 : 0;
		if(Width > 0.99 || NumWide > MAX_WIDE_STEPS)
			return false;
	}
	return true;
}

void main()
{
	Result = vec4(dot(textureLod(gOpacitySampler, Uv, 0.0), gChannel));
	vec2 Size = textureLod(gHoleSampler, Uv, 0.0).xy;
	if(Size.x + Size.y == 0.0 || max(Size.x, Size.y) > 0.99)
		return;
	vec2 Pos = ShapeUvToPos(Uv);
	if((Size.x < MAX_WIDTH && IsSmall(Pos, vec2(0.0, 1.0)) && IsSmall(Pos, vec2(0.0, -1.0))) ||
		(Size.y < MAX_WIDTH && IsSmall(Pos, vec2(1.0, 0.0)) && IsSmall(Pos, vec2(-1.0, 0.0))))
		Result = vec4(1.0);
}
