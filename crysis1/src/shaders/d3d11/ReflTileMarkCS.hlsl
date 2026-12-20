// Bit-exact Pass 1 for ReflFilter 8x8 empty-tile culling.
// Scans each 8x8 pixel tile of t0 (sceneAld) and t1 (sceneRgb) and writes 0 only when every pixel
// has exact +0.0 in t0, exact +0.0 in t1.xyz, and a finite t1.w (guaranteeing exact 0-diff culling).
Texture2D<float4> t0 : register(t0);
Texture2D<float4> t1 : register(t1);
RWTexture2D<uint> uRaw : register(u0);

groupshared uint gAny;

[numthreads(8, 8, 1)]
void main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex)
{
    if (gidx == 0u)
        gAny = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint w, h;
    t0.GetDimensions(w, h);
    uint2 pix = gid.xy * 8u + gtid.xy;
    if (pix.x < w && pix.y < h)
    {
        float4 v0 = t0.Load(int3(pix, 0));
        bool hit = (asuint(v0.x) | asuint(v0.y) | asuint(v0.z) | asuint(v0.w)) != 0u;
        [branch]
        if (!hit)
        {
            float4 v1 = t1.Load(int3(pix, 0));
            hit = ((asuint(v1.x) | asuint(v1.y) | asuint(v1.z)) != 0u) ||
                  ((asuint(v1.w) & 0x7f800000u) == 0x7f800000u);
        }
        if (hit)
            gAny = 1u;
    }

    GroupMemoryBarrierWithGroupSync();
    if (gidx == 0u)
        uRaw[gid.xy] = gAny;
}
