// The grid that ground fog flows on, see mist.hlsl. It is a square around the player; cells keep their place in the
// world, and the image wraps around as the player moves.

static const int kCells = 512;
static const float kCell = 10;
static const float kNoGround = -1e5;

uint2 texelOf(int2 cell) { return uint2(cell & (kCells - 1)); }

bool inWindow(int2 cell, int2 middle) {
    const int2 d = cell - middle;
    return all(d >= -kCells / 2) && all(d < kCells / 2);
}

// How much fog there is where nothing disturbs it: tongues and gaps that drift and change slowly. 0 to 1.
float mistPattern(float2 p) {
    const float t = Time * 0.12;
    p += MistWind * Time;
    p += 60 * sin(p.yx / 190 + t);
    const float a = sin(p.x / 170 + 1.3 * sin(p.y / 230 + t)) * sin(p.y / 140 - t);
    p += 25 * sin(p.yx / 53 - 1.7 * t);
    const float b = sin(p.x / 47 + t) * sin(p.y / 61 + 1.1 * sin(p.x / 83));
    return saturate(0.62 + 0.38 * a + 0.22 * b);
}
