// The decode attention with plain dot products, four chains a head: only to measure what the engine's compensated dot costs.
// On peaked scores its emulated worst head is 4.5e-6, close to the bar of 5e-6 (compensated: 2.7e-6).
#define TS_ATTN_FOUR_CHAINS 1
#include "blocks/attn_decode.hip"
