// Draws an inflated picture. Its body consists of all points with z * z < 4 * u(x, y), where u is
// the inflation: the solution of laplace(u) = -1 inside of the picture. A disc becomes a ball.
uniform vec4 gSprite[15]; // see sprite.vert
uniform sampler2D gTextureSampler;
uniform sampler2D gOutlineSampler;
uniform sampler2D gPaintSampler; // the picture without its painted outline
uniform sampler2D gInflateSampler; // x: inflation, y: distance to the outline, positive inside
uniform sampler2D gEyeSampler;
uniform sampler2D gMarkingSampler;

noperspective in vec2 Game;
flat in vec3 Low; // the part of the object that is not empty
flat in vec3 High;
flat in float Visible; // part of the sun that is seen by the object
flat in float Free;
out vec4 Color;

float gPixel = 1.0; // width of a pixel of the screen
float gWidth = 1.0; // width of the picture

vec2 ToUv(vec2 P)
{
	return P / vec2(gSprite[1].w, gSprite[2].w) * gSprite[4].xy * 0.5 + 0.5;
}

vec2 Shape(vec2 P)
{
	vec2 Uv = ToUv(P), Inside = clamp(Uv, 0.0, 1.0);
	vec2 S = textureLod(gInflateSampler, Inside, 0.0).xy * vec2(gWidth * gWidth, gWidth);
	S.y -= length((Uv - Inside) * vec2(gSprite[1].w, gSprite[2].w)) * 2.0;
	return S;
}

// negative inside of the body, square of the distance to it next to the picture
float Solid(vec3 P)
{
	vec2 S = Shape(P.xy);
	if(S.y <= 0.0)
		return P.z * P.z + S.y * S.y;
	float Texel = gWidth / float(textureSize(gInflateSampler, 0).x);
	return P.z * P.z - 4.0 * gSprite[0].w * gSprite[0].w * S.x * min(S.y / Texel, 1.0);
}

// direction away from the outline of the picture
vec2 Inward(vec2 P)
{
	float R = gWidth / float(textureSize(gInflateSampler, 0).x) * 1.5;
	vec2 G = vec2(Shape(P + vec2(R, 0.0)).y - Shape(P - vec2(R, 0.0)).y, Shape(P + vec2(0.0, R)).y - Shape(P - vec2(0.0, R)).y);
	return G / max(length(G), 1e-5);
}

// Color of a picture that has the given width and is a part of a texture. The detail cannot be determined
// automatically, because neighboring pixels may show different parts.
vec4 Sample(sampler2D Sampler, vec4 Part, vec2 Uv, float Width, float Blur)
{
	float Texels = float(textureSize(Sampler, 0).x) * Part.z;
	return textureLod(Sampler, Part.xy + Part.zw * Uv, max(log2(max(Texels / Width * gPixel, 1e-3)), 0.0) + Blur);
}

vec3 AddMarking(vec3 Base, vec2 Uv, float Blur)
{
	if(gSprite[4].w < 0.5)
		return Base;
	vec4 C = Sample(gMarkingSampler, gSprite[11], Uv, gWidth, Blur) * gSprite[13];
	return mix(Base, C.rgb, C.a);
}

// color of the picture like in 2D, multiplied with its opacity
vec4 Picture(vec2 P)
{
	vec2 Uv = ToUv(P);
	if(any(lessThan(Uv, vec2(0.0))) || any(greaterThan(Uv, vec2(1.0))))
		return vec4(0.0);
	vec4 C = Sample(gTextureSampler, gSprite[9], Uv, gWidth, 0.0);
	C.rgb = AddMarking(C.rgb * gSprite[5].rgb, Uv, 0.0) * C.a;
	if(gSprite[4].z > 0.5)
	{
		vec4 Outline = Sample(gOutlineSampler, gSprite[10], Uv, gWidth, 0.0);
		C += vec4(Outline.rgb * gSprite[5].rgb * Outline.a, Outline.a) * (1.0 - C.a);
	}
	return C;
}

vec4 Eye(vec2 P, vec2 Center, float Mirror)
{
	vec2 Uv = (P - Center) / gSprite[8].xy * vec2(Mirror, 1.0) + 0.5;
	if(Uv.x < 0.0 || Uv.y < 0.0 || Uv.x > 1.0 || Uv.y > 1.0)
		return vec4(0.0);
	return Sample(gEyeSampler, gSprite[12], Uv, gSprite[8].x, 0.0) * vec4(gSprite[14].rgb, 1.0);
}

vec4 Eyes(vec2 P)
{
	if(gSprite[8].z < 0.5)
		return vec4(0.0);
	vec4 Left = Eye(P, gSprite[7].xy, 1.0);
	if(gSprite[8].z < 1.5)
		return Left;
	vec4 Right = Eye(P, gSprite[7].zw, -1.0);
	return Left.a > Right.a ? Left : Right;
}

// objects with a higher order cover the others, only those with the same order intersect
float OrderDepth(float Depth)
{
	return 1.0 - (gSprite[6].z + clamp(Depth * 0.25 + 0.5, 0.0, 1.0) * 0.98) / 4096.0;
}

void main()
{
	vec3 Center = gSprite[0].xyz;
	mat3 Axes = mat3(gSprite[1].xyz, gSprite[2].xyz, gSprite[3].xyz);
	float Reach = length(max(abs(Low), abs(High)));
	gPixel = max(abs(dFdx(Game.x)), 1e-5);
	gWidth = 2.0 * gSprite[1].w;

	// the view as a line in the space of the object
	vec3 From = vec3(AtDepth(Game, Center.z + Reach), Center.z + Reach);
	vec3 To = vec3(AtDepth(Game, Center.z - Reach), Center.z - Reach);
	vec3 A = (From - Center) * Axes;
	vec3 D = (To - From) * Axes;
	float Middle = abs(D.z) > 1e-4 ? -A.z / D.z : 0.5;

	if(gSprite[0].w <= 0.0)
	{
		vec4 Flat = Picture((A + D * Middle).xy);
		vec4 Front = Eyes((A + D * Middle).xy);
		Flat = Flat * (1.0 - Front.a) + vec4(Front.rgb * Front.a, Front.a);
		if(Flat.a < 0.01)
			discard;
		Color = vec4(Flat.rgb / Flat.a, Flat.a * gSprite[5].a);
		gl_FragDepth = OrderDepth(Center.z);
		return;
	}

	vec3 Inv = 1.0 / mix(D, vec3(1e-5), lessThan(abs(D), vec3(1e-5)));
	vec3 T0 = (Low - gPixel - A) * Inv, T1 = (High + gPixel - A) * Inv;
	vec3 Near = min(T0, T1), Far = max(T0, T1);
	float Enter = max(max(Near.x, Near.y), max(Near.z, 0.0)), Leave = min(min(Far.x, Far.y), min(Far.z, 1.0));
	if(Leave <= Enter)
		discard;

	// find the first point inside of the object and the one that is deepest inside of it
	bool Hit = false;
	float T = Enter, Value = Solid(A + D * Enter), Last = Enter, LastValue = Value;
	float Best = clamp(Middle, Enter, Leave), BestValue = Solid(A + D * Best);
	// the way through the picture is short if the object is seen from the front
	int Steps = int(clamp(length(D.xy) * (Leave - Enter) / gWidth * 24.0, 4.0, 16.0));
	float Way = (Leave - Enter) / float(Steps);
	for(int i = 0; i <= Steps; ++i)
	{
		float S = Enter + Way * float(i);
		float Next = i == 0 ? Value : Solid(A + D * S);
		if(Next < BestValue)
		{
			Best = S;
			BestValue = Next;
		}
		if(!Hit)
		{
			T = S;
			Value = Next;
			Hit = Next < 0.0;
			if(!Hit)
			{
				Last = S;
				LastValue = Next;
			}
		}
	}

	// how far the view is away from the outline of the object, positive if it hits the object
	vec2 E = vec2(gSprite[1].w, gSprite[2].w) * 0.03;
	float Thick2 = 4.0 * gSprite[0].w * gSprite[0].w;
	vec3 Deepest;
	float Depth;
	float Range = max(gSprite[6].y * 1.5, gPixel * 2.0);
	for(int i = 0; i < 3; ++i)
	{
		Deepest = A + D * Best;
		vec2 S = Shape(Deepest.xy);
		if(S.y <= 0.0)
			Depth = -sqrt(max(BestValue, 0.0));
		else
		{
			vec2 Slope = vec2(Shape(Deepest.xy + vec2(E.x, 0.0)).x - Shape(Deepest.xy - vec2(E.x, 0.0)).x, Shape(Deepest.xy + vec2(0.0, E.y)).x - Shape(Deepest.xy - vec2(0.0, E.y)).x) / (2.0 * E);
			Depth = -BestValue / max(length(vec3(Thick2 * Slope, 2.0 * Deepest.z)), 1e-5);
			// this is not exact next to the outline of the picture
			if(Depth > 0.0)
				Depth = min(Depth, S.y);
		}
		// only the surroundings of the outline have to be exact
		if(i == 2 || Depth > Range)
			break;
		// the lowest point of the parabola through three points
		float Before = Solid(A + D * (Best - Way)), After = Solid(A + D * (Best + Way));
		float Curve = Before + After - 2.0 * BestValue;
		float Better = Best + (Curve > 1e-9 ? clamp(0.5 * (Before - After) / Curve, -1.0, 1.0) : (Before < After ? -1.0 : 1.0)) * Way;
		float BetterValue = Solid(A + D * Better);
		if(BetterValue < BestValue)
		{
			Best = Better;
			BestValue = BetterValue;
		}
		Way *= 0.25;
	}
	if(!Hit && BestValue < 0.0)
	{
		Hit = true;
		T = Best;
		Value = BestValue;
		if(Last > Best)
		{
			Last = Enter;
			LastValue = max(Solid(A + D * Enter), 1e-6);
		}
	}
	if(Hit && LastValue > 0.0)
	{
		// the place where the view enters the object lies between both points
		bool WasInside = false, WasOutside = false;
		for(int i = 0; i < 4; ++i)
		{
			float Mid = mix(T, Last, clamp(Value / min(Value - LastValue, -1e-9), 0.02, 0.98));
			float MidValue = Solid(A + D * Mid);
			bool Inside = MidValue < 0.0;
			if(Inside)
			{
				T = Mid;
				Value = MidValue;
				LastValue *= WasInside ? 0.5 : 1.0;
			}
			else
			{
				Last = Mid;
				LastValue = MidValue;
				Value *= WasOutside ? 0.5 : 1.0;
			}
			WasInside = Inside;
			WasOutside = !Inside;
		}
	}

	float Cover = clamp(0.5 + Depth / gPixel, 0.0, 1.0);
	// the flat picture inside of the body shows the parts that are too thin for it
	vec4 Flat = vec4(0.0);
	if(Cover < 1.0)
		Flat = Picture((A + D * Middle).xy);
	if(max(Cover, Flat.a) < 0.01)
		discard;

	vec3 P = Hit ? A + D * T : vec3(Deepest.xy, 0.0);
	vec2 G = vec2(Shape(P.xy + vec2(E.x, 0.0)).x - Shape(P.xy - vec2(E.x, 0.0)).x, Shape(P.xy + vec2(0.0, E.y)).x - Shape(P.xy - vec2(0.0, E.y)).x) / (2.0 * E);
	vec3 LocalNormal = Hit ? vec3(-Thick2 * G, 2.0 * P.z + 1e-4) : vec3(0.0, 0.0, 0.05);
	if(!Hit)
		LocalNormal.xy = -Inward(P.xy);
	LocalNormal = normalize(LocalNormal);
	vec3 Normal = normalize(Axes * LocalNormal);
	vec3 Pos = Center + Axes * P;
	vec3 View = normalize(vec3(gEye.xy, gEye.z) - Pos);

	// single pixels of the picture would become stripes at the sides of the object, so it is blurred there
	float Blur = 2.0 - 2.0 * smoothstep(0.15, 0.75, abs(LocalNormal.z));
	vec2 Uv = clamp(ToUv(P.xy), 0.0, 1.0);
	vec4 C = Sample(gPaintSampler, vec4(0.0, 0.0, 1.0, 1.0), Uv, gWidth, Blur);
	vec3 Albedo = AddMarking(C.rgb / max(C.a, 1e-3) * gSprite[5].rgb, Uv, Blur);
	float Opacity = C.a;
	float Gloss = gSprite[6].x;

	if(P.z > 0.0)
	{
		vec4 Front = Eyes(P.xy);
		Opacity = Front.a + C.a * (1.0 - Front.a);
		Albedo = mix(Albedo * C.a, Front.rgb, Front.a) / max(Opacity, 1e-3);
		Gloss = mix(Gloss, 1.0, Front.a);
	}

	vec3 LightPos = vec3(Pos.xy, min(Pos.z, gSlab.x - 0.05));
	float Open = mix(1.0, Openness(LightPos.xy, LightPos.z, Normal), 0.7 * Free);
	float Wrap = max(dot(Normal, gSun.xyz) * 0.85 + 0.15, 0.0);
	vec3 Light = gSunColor.rgb * Wrap * Visible + Ambient(Normal) * Open + PointLights(Pos, Normal);
	vec3 Result = Albedo * LightToColor(Light);

	float Ink = 0.0;
	if(gSprite[6].y > 0.0)
	{
		// it keeps the color of the painted one
		float Width = max(gSprite[6].y, gPixel * 0.8);
		Ink = 1.0 - smoothstep(Width * 0.7, Width * 1.3, Depth);
		if(Ink > 0.0)
		{
			// the way to the painted one can be long if the object is seen from the side
			vec2 Outward = LocalNormal.xy / max(length(LocalNormal.xy), 1e-5);
			vec2 Rim = P.xy;
			for(int i = 0; i < 5; ++i)
				Rim += Outward * (Shape(Rim).y - gSprite[6].y * 0.5);
			vec4 Painted = Picture(Rim);
			Result = mix(Result, mix(Result * 0.12, Painted.rgb / max(Painted.a, 1e-3), smoothstep(0.2, 0.6, Painted.a)), Ink);
			Opacity = mix(Opacity, max(Opacity, Painted.a), Ink);
		}
	}

	// shine of the sun, the sky at the rim
	float Facing = max(dot(Normal, View), 0.0);
	vec3 Half = normalize(View + gSun.xyz);
	float Shine = pow(max(dot(Normal, Half), 0.0), 60.0) * 0.55 + pow(max(dot(Normal, Half), 0.0), 9.0) * 0.10;
	float Rim = pow(1.0 - Facing, 3.0) * 0.35 * (0.4 + 0.6 * max(-Normal.y, 0.0));
	Result += (gSunColor.rgb * Shine * (0.25 + 0.75 * Visible) + gSkyColor.rgb * Rim) * (1.0 - Ink) * Gloss;

	float Alpha = mix(Flat.a, Opacity, Cover);
	Color = vec4(mix(Flat.rgb, Result * Opacity, Cover) / max(Alpha, 1e-3), Alpha * gSprite[5].a);
	gl_FragDepth = OrderDepth(Cover > 0.5 ? Pos.z : Center.z);
}
