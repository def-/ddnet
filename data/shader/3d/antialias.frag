// smooths edges: a compact version of FXAA, the brightness is expected in the alpha channel
uniform sampler2D gPictureSampler;
uniform vec2 gPixel;

noperspective in vec2 Uv;
out vec4 Color;

void main()
{
	vec4 M = texture(gPictureSampler, Uv);
	float N = textureOffset(gPictureSampler, Uv, ivec2(0, 1)).a, S = textureOffset(gPictureSampler, Uv, ivec2(0, -1)).a;
	float E = textureOffset(gPictureSampler, Uv, ivec2(1, 0)).a, W = textureOffset(gPictureSampler, Uv, ivec2(-1, 0)).a;
	float Low = min(M.a, min(min(N, S), min(E, W))), High = max(M.a, max(max(N, S), max(E, W)));
	float Range = High - Low;
	if(Range < max(0.05, High * 0.14))
	{
		Color = vec4(M.rgb, 1.0);
		return;
	}
	float NE = textureOffset(gPictureSampler, Uv, ivec2(1, 1)).a, NW = textureOffset(gPictureSampler, Uv, ivec2(-1, 1)).a;
	float SE = textureOffset(gPictureSampler, Uv, ivec2(1, -1)).a, SW = textureOffset(gPictureSampler, Uv, ivec2(-1, -1)).a;
	float Horizontal = abs(N + S - 2.0 * M.a) * 2.0 + abs(NE + SE - 2.0 * E) + abs(NW + SW - 2.0 * W);
	float Vertical = abs(E + W - 2.0 * M.a) * 2.0 + abs(NE + NW - 2.0 * N) + abs(SE + SW - 2.0 * S);
	bool IsHorizontal = Horizontal >= Vertical;
	float A = IsHorizontal ? S : W, B = IsHorizontal ? N : E;
	float GradA = abs(A - M.a), GradB = abs(B - M.a);
	vec2 Across = IsHorizontal ? vec2(0.0, gPixel.y) : vec2(gPixel.x, 0.0);
	float Average, Grad = max(GradA, GradB) * 0.25;
	if(GradA >= GradB)
	{
		Across = -Across;
		Average = (A + M.a) * 0.5;
	}
	else
		Average = (B + M.a) * 0.5;
	vec2 Along = IsHorizontal ? vec2(gPixel.x, 0.0) : vec2(0.0, gPixel.y);
	vec2 Start = Uv + Across * 0.5;
	vec2 P = Start + Along, Q = Start - Along;
	float EndP = 0.0, EndQ = 0.0;
	bool DoneP = false, DoneQ = false;
	float Step = 1.0;
	for(int i = 0; i < 8; ++i)
	{
		if(!DoneP)
			EndP = textureLod(gPictureSampler, P, 0.0).a - Average;
		if(!DoneQ)
			EndQ = textureLod(gPictureSampler, Q, 0.0).a - Average;
		DoneP = DoneP || abs(EndP) >= Grad;
		DoneQ = DoneQ || abs(EndQ) >= Grad;
		if(DoneP && DoneQ)
			break;
		Step = i < 3 ? 1.0 : 2.0;
		if(!DoneP)
			P += Along * Step;
		if(!DoneQ)
			Q -= Along * Step;
	}
	float DistP = IsHorizontal ? P.x - Uv.x : P.y - Uv.y, DistQ = IsHorizontal ? Uv.x - Q.x : Uv.y - Q.y;
	bool Closer = DistP < DistQ;
	float Dist = min(DistP, DistQ), Length = DistP + DistQ;
	bool Right = ((Closer ? EndP : EndQ) < 0.0) != (M.a - Average < 0.0);
	float Offset = Right ? 0.5 - Dist / max(Length, 1e-6) : 0.0;
	float Sub = clamp(abs(((N + S + E + W) * 2.0 + NE + NW + SE + SW) / 12.0 - M.a) / Range, 0.0, 1.0);
	Sub = Sub * Sub * (3.0 - 2.0 * Sub);
	Offset = max(Offset, Sub * Sub * 0.45);
	Color = vec4(texture(gPictureSampler, Uv + Across * Offset).rgb, 1.0);
}
