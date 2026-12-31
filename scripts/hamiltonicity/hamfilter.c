/* plantri plugin: output only non-Hamiltonian graphs */
#define FILTER hamfilter
#define SUMMARY hamsummary
static unsigned long long hf_nonham = 0, hf_seen = 0;
static unsigned int hf_adj[64];
static int hf_n, hf_s;
static unsigned int hf_full;

static int hf_ok(unsigned int unv, int cur)
{
    /* every unvisited vertex needs >=2 neighbours in unv|{cur,s} */
    unsigned int avail = unv | (1u<<cur) | (1u<<hf_s);
    unsigned int u = unv;
    while (u) {
        int v = __builtin_ctz(u); u &= u-1;
        if (__builtin_popcount(hf_adj[v] & avail) < 2) return 0;
    }
    return 1;
}

static int hf_dfs(unsigned int unv, int cur)
{
    if (unv == 0) return (hf_adj[cur] >> hf_s) & 1u;
    unsigned int cand = hf_adj[cur] & unv;
    while (cand) {
        int w = __builtin_ctz(cand); cand &= cand-1;
        unsigned int nu = unv & ~(1u<<w);
        if (!hf_ok(nu, w)) continue;
        if (hf_dfs(nu, w)) return 1;
    }
    return 0;
}

static int hamfilter(int nbtot, int nbop, int doflip)
{
    int v, i, best;
    EDGE *e;
    hf_n = nv;
    for (v = 0; v < nv; ++v) {
        hf_adj[v] = 0;
        for (i = degree[v], e = firstedge[v]; --i >= 0; e = e->next)
            hf_adj[v] |= 1u << e->end;
    }
    best = 0;
    for (v = 1; v < nv; ++v) if (degree[v] < degree[best]) best = v;
    hf_s = best;
    hf_full = (nv == 32) ? 0xffffffffu : ((1u<<nv)-1);
    ++hf_seen;
    if (hf_dfs(hf_full & ~(1u<<hf_s), hf_s)) return 0;
    ++hf_nonham;
    return 1;
}

static void hamsummary(void)
{
    fprintf(msgfile, "HAMFILTER: n=%d graphs_checked=%llu non_hamiltonian=%llu\n",
            nv, hf_seen, hf_nonham);
}
