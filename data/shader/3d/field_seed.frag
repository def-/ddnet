// Finds the outline of the terrain and of freeze. The result is the way from each pixel at the outline
// to the closest point of the outline in pixels of the terrain shape, xy for the terrain and zw for freeze.
uniform sampler2D gMaskSampler;
uniform sampler2D gCellSampler;
uniform sampler2D gFreezeShapeSampler;
uniform vec4 gFieldPx; // like gShapePx for the size of the field

noperspective in vec2 Uv;
out vec4 Result;

float Shape(ivec2 Pixel)
{
	return texelFetch(gMaskSampler, clamp(Pixel, ivec2(0), ivec2(gFieldPx.xy) - 1), 0).r;
}

float Freeze(vec2 Pos)
{
	float E = gFieldPx.z * 0.25;
	float Sum = 0.0;
	for(int i = 0; i < 4; ++i)
		Sum += FreezeAt(gCellSampler, gFreezeShapeSampler, Pos + vec2(i % 2 == 0 ? -E : E, i < 2 ? -E : E));
	return Sum * 0.25;
}

vec2 Seed(float C, float L, float R, float B, float T)
{
	bool In = C > 0.5;
	if((L > 0.5) == In && (R > 0.5) == In && (B > 0.5) == In && (T > 0.5) == In)
		return vec2(NO_OUTLINE);
	vec2 G = vec2(R - L, T - B) * 0.5;
	float Len = length(G);
	if(Len < 0.01)
		return vec2(0.0);
	return G / Len * clamp((0.5 - C) / Len, -1.0, 1.0) * gFieldPx.z / gShapePx.z;
}

void main()
{
	ivec2 P = ivec2(gl_FragCoord.xy);
	Result.xy = Seed(Shape(P), Shape(P + ivec2(-1, 0)), Shape(P + ivec2(1, 0)), Shape(P + ivec2(0, -1)), Shape(P + ivec2(0, 1)));
	vec2 Pos = ShapeUvToPos(gl_FragCoord.xy / gFieldPx.xy);
	float E = gFieldPx.z;
	Result.zw = Seed(Freeze(Pos), Freeze(Pos + vec2(-E, 0.0)), Freeze(Pos + vec2(E, 0.0)), Freeze(Pos + vec2(0.0, E)), Freeze(Pos + vec2(0.0, -E)));
}
