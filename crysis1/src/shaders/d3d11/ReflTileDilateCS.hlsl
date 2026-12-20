// Bit-exact Pass 2 for ReflFilter 8x8 empty-tile culling: 3x3 dilation of the 8x8 tile mask.
// Max reach of ReflFilter's 80-tap spiral is 4.96875 px + 0.5 px bilinear = 5.47 px < 8 px,
// so any pixel inside a tile whose 3x3 tile neighborhood is all zero reads only zeros on all 80 taps.
Texture2D<uint> tRaw : register(t0);
RWTexture2D<uint> uDilated : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint tw, th;
    tRaw.GetDimensions(tw, th);
    if (tid.x >= tw || tid.y >= th)
        return;

    int x = (int)tid.x;
    int y = (int)tid.y;
    int maxX = (int)tw - 1;
    int maxY = (int)th - 1;

    uint anyHit = 0u;
    [unroll]
    for (int dy = -1; dy <= 1; dy++)
    {
        int sy = clamp(y + dy, 0, maxY);
        [unroll]
        for (int dx = -1; dx <= 1; dx++)
        {
            int sx = clamp(x + dx, 0, maxX);
            anyHit |= tRaw.Load(int3(sx, sy, 0));
        }
    }

    uDilated[tid.xy] = anyHit;
}
