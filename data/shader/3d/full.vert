// one triangle that covers the whole picture
noperspective out vec2 Uv;

void main()
{
	Uv = vec2((gl_VertexID & 1) * 2, (gl_VertexID >> 1) * 2);
	gl_Position = vec4(Uv * 2.0 - 1.0, 0.0, 1.0);
}
