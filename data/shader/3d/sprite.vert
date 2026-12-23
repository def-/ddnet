// A quad that covers one inflated picture. gSprite holds:
// 0: position, thickness (0 if its shape is not known yet)
// 1: axis x, half width     2: axis y, half height    3: axis z, half depth
// 4: directions of the picture (-1 if it is flipped), use the outline texture, use the marking
// 5: color                  6: gloss, outline, order
// 7: positions of the eyes  8: size of the eyes, number of eyes
// Parts of the textures (position and size) with the 9: picture, 10: outline, 11: marking, 12: eyes
// 13: color of the marking  14: color of the eyes
uniform vec4 gSprite[15];
uniform sampler2D gPaintSampler;
uniform sampler2D gInflateSampler;

noperspective out vec2 Game;
flat out vec3 Low; // the part of the object that is not empty
flat out vec3 High;
flat out float Visible; // part of the sun that is seen by the object
flat out float Free; // 0 if the object is at a place that looks like terrain, which covers no light then

void FindBounds()
{
	const int NUM = 12;
	vec2 Half = vec2(gSprite[1].w, gSprite[2].w);
	High = vec3(Half, gSprite[3].w);
	Low = -High;
	if(gSprite[0].w <= 0.0)
		return;

	vec2 Texels = vec2(textureSize(gPaintSampler, 0)) / float(NUM);
	float Lod = ceil(log2(max(max(Texels.x, Texels.y), 1.0)));
	vec2 First = vec2(1.0), Last = vec2(0.0);
	float Inflation = 0.0;
	for(int i = 0; i < NUM * NUM; ++i)
	{
		vec2 Cell = vec2(i % NUM, i / NUM);
		vec2 Uv = ((Cell + 0.5) / float(NUM) - 0.5) * gSprite[4].xy + 0.5;
		Inflation = max(Inflation, textureLod(gInflateSampler, Uv, 0.0).x);
		if(textureLod(gPaintSampler, Uv, Lod).a > 0.002)
		{
			First = min(First, Cell / float(NUM));
			Last = max(Last, (Cell + 1.0) / float(NUM));
		}
	}
	if(Last.x <= First.x)
		return;
	Low.xy = (First * 2.0 - 1.0) * Half;
	High.xy = (Last * 2.0 - 1.0) * Half;
	// the largest inflation can be between the points
	float Width = 2.0 * Half.x;
	float Cell = 2.0 * max(Half.x, Half.y) / float(NUM);
	High.z = min(High.z, 2.0 * gSprite[0].w * sqrt(Inflation * Width * Width + Cell * Cell / 8.0));
	Low.z = -High.z;
}

void main()
{
	FindBounds();
	Free = smoothstep(-0.25, 0.0, Terrain(gSprite[0].xy));
	Visible = mix(1.0, SunVisibility(gSprite[0].xy, 0.0), Free);
	vec2 TopLeft = vec2(1e9), BottomRight = vec2(-1e9);
	for(int i = 0; i < 8; ++i)
	{
		vec3 Corner = vec3((i & 1) != 0 ? High.x : Low.x, (i & 2) != 0 ? High.y : Low.y, (i & 4) != 0 ? High.z : Low.z);
		vec3 P = gSprite[0].xyz + gSprite[1].xyz * Corner.x + gSprite[2].xyz * Corner.y + gSprite[3].xyz * Corner.z;
		vec2 Q = gEye.xy + (P.xy - gEye.xy) / (1.0 - P.z / gEye.z);
		TopLeft = min(TopLeft, Q);
		BottomRight = max(BottomRight, Q);
	}
	vec2 Margin = 2.0 * gView.zw * gScreen.zw;
	TopLeft -= Margin;
	BottomRight += Margin;
	Game = vec2((gl_VertexID & 1) != 0 ? BottomRight.x : TopLeft.x, (gl_VertexID & 2) != 0 ? BottomRight.y : TopLeft.y);
	vec2 Uv = (Game - gView.xy) / gView.zw;
	gl_Position = vec4(Uv.x * 2.0 - 1.0, 1.0 - Uv.y * 2.0, 0.0, 1.0);
}
