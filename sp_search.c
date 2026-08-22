// Simple-phase net search: DFS over layer footprints of the Nx1x1 cuboid
// while folding onto a target cuboid.
//
// Model: a simple-phase net = top cap (1 neighbour) + N rows, where row r
// holds the 4 cells of ring r at columns with distinct residues mod 4,
// + bottom cap. Pieces of a row may connect only via adjacent rows, so we
// track connectivity components; every component of the current row must be
// touched by the next row. Fold states are resolved lazily ("deferred"):
// a piece not touching the row above stays unresolved until a later row
// glues to it from below, then resolution floods through it.
//
// Usage: ./sp_search tables.txt N [W] [D] [lo] [hi]
//   W = max footprint span (default 7), D = frontier depth (0 = plain DFS)
//   lo,hi = slice of start states.
// Solutions printed one per line as "r c r c ..." cell pairs.
//
// Compile: gcc -O3 -fopenmp -o sp_search sp_search.c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define RIGHT 0
#define LEFT  1
#define DOWN  2
#define UP    3
#define MAXR   40
#define MAXFP  128
#define UNRES  -1

typedef unsigned __int128 u128;

static int *STEP, *CELL, nstates, ncells, nstarts, *starts;
static int N, W = 7, D = 0;
static u128 FULL;

static int FPn;
static int8_t FPc[MAXFP][4];
static int8_t FPspan[MAXFP];

typedef struct {
    int nc[MAXR];
    int cols[MAXR][4];
    int st[MAXR][4];          // fold state id or UNRES
    int8_t comp[MAXR][4];     // component labels of row r cells
    int8_t ncomp[MAXR];
    int8_t fs_f[MAXR], fs_s[MAXR];  // chosen (footprint,shift) per row
    u128 mask;
    uint16_t tr[1024];        // resolution trail: (r<<2)|i
    int trn;
    long long nodes, sols;
    FILE *out;
} CTX;

static void gen_footprints(void){
    FPn = 0;
    for(int c1=1;c1<=W;c1++)for(int c2=c1+1;c2<=W;c2++)for(int c3=c2+1;c3<=W;c3++){
        int m = (1<<0)|(1<<(c1&3))|(1<<(c2&3))|(1<<(c3&3));
        if(m != 0xF) continue;
        FPc[FPn][0]=0; FPc[FPn][1]=c1; FPc[FPn][2]=c2; FPc[FPn][3]=c3;
        FPspan[FPn]=c3;
        FPn++;
    }
}

static inline int idxof(CTX*c, int r, int col){
    if(r<0 || r>N+1) return -1;
    for(int i=0;i<c->nc[r];i++) if(c->cols[r][i]==col) return i;
    return -1;
}

// Flood-resolve fold states starting from newly placed row r0.
// Returns 0 on conflict (collision or inconsistent gluing), 1 otherwise.
static int flood(CTX*c, int r0){
    uint16_t q[512]; int qn=0;
    for(int i=0;i<c->nc[r0];i++) q[qn++] = (uint16_t)((r0<<2)|i);
    while(qn){
        uint16_t v=q[--qn]; int r=v>>2, i=v&3;
        if(c->st[r][i]!=UNRES) continue;
        int col=c->cols[r][i], s=-1, j;
        if((j=idxof(c,r-1,col))>=0 && c->st[r-1][j]>=0)      s=STEP[4*c->st[r-1][j]+DOWN];
        else if((j=idxof(c,r+1,col))>=0 && c->st[r+1][j]>=0) s=STEP[4*c->st[r+1][j]+UP];
        else if((j=idxof(c,r,col-1))>=0 && c->st[r][j]>=0)   s=STEP[4*c->st[r][j]+RIGHT];
        else if((j=idxof(c,r,col+1))>=0 && c->st[r][j]>=0)   s=STEP[4*c->st[r][j]+LEFT];
        if(s<0) continue;      // not yet reachable; will be re-pushed on neighbour resolve
        // consistency with every resolved neighbour
        if((j=idxof(c,r-1,col))>=0 && c->st[r-1][j]>=0 && STEP[4*s+UP]   !=c->st[r-1][j]) return 0;
        if((j=idxof(c,r+1,col))>=0 && c->st[r+1][j]>=0 && STEP[4*s+DOWN] !=c->st[r+1][j]) return 0;
        if((j=idxof(c,r,col-1))>=0 && c->st[r][j]>=0   && STEP[4*s+LEFT] !=c->st[r][j])   return 0;
        if((j=idxof(c,r,col+1))>=0 && c->st[r][j]>=0   && STEP[4*s+RIGHT]!=c->st[r][j])   return 0;
        u128 bit = (u128)1 << CELL[s];
        if(c->mask & bit) return 0;
        c->st[r][i]=s; c->mask|=bit; c->tr[c->trn++] = v;
        // wake unresolved placed neighbours
        if((j=idxof(c,r-1,col))>=0 && c->st[r-1][j]==UNRES) q[qn++]=(uint16_t)(((r-1)<<2)|j);
        if((j=idxof(c,r+1,col))>=0 && c->st[r+1][j]==UNRES) q[qn++]=(uint16_t)(((r+1)<<2)|j);
        if((j=idxof(c,r,col-1))>=0 && c->st[r][j]==UNRES)   q[qn++]=(uint16_t)((r<<2)|j);
        if((j=idxof(c,r,col+1))>=0 && c->st[r][j]==UNRES)   q[qn++]=(uint16_t)((r<<2)|j);
    }
    return 1;
}

static void unwind(CTX*c, int mark){
    while(c->trn > mark){
        uint16_t v = c->tr[--c->trn];
        int r=v>>2, i=v&3;
        c->mask &= ~((u128)1 << CELL[c->st[r][i]]);
        c->st[r][i] = UNRES;
    }
}

// tiny union-find
static inline int uf_find(int*p,int x){ while(p[x]!=x){p[x]=p[p[x]];x=p[x];} return x; }
static inline void uf_union(int*p,int a,int b){ a=uf_find(p,a);b=uf_find(p,b); if(a!=b)p[a]=b; }

static void emit(CTX*c, int bcol){
    c->sols++;
    if(!c->out) return;
    #pragma omp critical
    {
        fprintf(c->out, "0 %d", c->cols[0][0]);
        for(int r=1;r<=N;r++) for(int i=0;i<4;i++) fprintf(c->out," %d %d", r, c->cols[r][i]);
        fprintf(c->out, " %d %d\n", N+1, bcol);
    }
}

// try to place row r with footprint f at shift s; returns 1 if placed (caller must undo)
static int place_row(CTX*c, int r, int f, int s){
    int pr = r-1;
    int ncand[4];
    for(int j=0;j<4;j++) ncand[j] = s + FPc[f][j];
    // component-touch: every component of row pr must share a column with new row
    int touched = 0;
    int par[8]; for(int k=0;k<8;k++) par[k]=k;
    for(int j=0;j<3;j++) if(ncand[j+1]==ncand[j]+1) uf_union(par,4+j,4+j+1);
    for(int i=0;i<c->nc[pr];i++){
        for(int j=0;j<4;j++) if(c->cols[pr][i]==ncand[j]){
            uf_union(par, c->comp[pr][i], 4+j);
            touched |= 1 << c->comp[pr][i];
        }
    }
    for(int k=0;k<c->ncomp[pr];k++) if(!(touched>>k & 1)) return 0;
    // place
    c->nc[r]=4;
    for(int j=0;j<4;j++){ c->cols[r][j]=ncand[j]; c->st[r][j]=UNRES; }
    // new component labels
    int lab[8], nl=0;
    for(int k=0;k<8;k++) lab[k]=-1;
    for(int j=0;j<4;j++){
        int root = uf_find(par,4+j);
        if(lab[root]<0) lab[root]=nl++;
        c->comp[r][j] = (int8_t)lab[root];
    }
    c->ncomp[r] = (int8_t)nl;
    return 1;
}

typedef struct { int si; int8_t f[16], s[16]; } Prefix;

static void dfs(CTX*c, int r);
static void init_ctx(CTX*c, int si, FILE*out);
static int replay(CTX*c, Prefix*p);

static void finish(CTX*c){
    // bottom cap: below any of the 4 columns of row N
    for(int j=0;j<4;j++){
        int s = STEP[4*c->st[N][j]+DOWN];
        u128 bit = (u128)1 << CELL[s];
        if(c->mask & bit) continue;
        if((c->mask|bit) != FULL) continue;   // paranoia; should always be FULL
        emit(c, c->cols[N][j]);
    }
}

// prefix recording for two-phase mode
static Prefix *prefixes = NULL;
static long long npfx = 0, cappfx = 0;
static int phase1 = 0, cur_si = 0;
static int g_cutoff = 0;
#ifdef _OPENMP
static volatile long long g_p2done, g_p2nodes, g_p2sols;
#endif

static void dfs(CTX*c, int r){
    if(phase1 && r == D+1){
        if(npfx==cappfx){ cappfx = cappfx? cappfx*2 : 1<<20;
                          prefixes = realloc(prefixes, cappfx*sizeof(Prefix)); }
        Prefix *p = &prefixes[npfx++];
        p->si = cur_si;
        for(int k=1;k<=D;k++){ p->f[k]=c->fs_f[k]; p->s[k]=c->fs_s[k]; }
        return;
    }
    if(r > N){ if(c->ncomp[N]==1) finish(c); return; }
    int pmin = c->cols[r-1][0], pmax = c->cols[r-1][c->nc[r-1]-1];
    for(int f=0; f<FPn; f++){
        for(int s = pmin - FPspan[f]; s <= pmax; s++){
            if(!place_row(c, r, f, s)) continue;
            c->nodes++;
            int mark = c->trn;
            if(flood(c, r)){
                c->fs_f[r]=(int8_t)f; c->fs_s[r]=(int8_t)(s - pmin);
                dfs(c, r+1);
            }
            unwind(c, mark);
            c->nc[r]=0;
        }
    }
}

#ifdef _OPENMP
static void add_p2(long long nodes, long long sols){
    #pragma omp atomic
    g_p2nodes += nodes;
    #pragma omp atomic
    g_p2sols += sols;
}

// Split fat trees: spawn a task per child until g_cutoff, then serial DFS.
// Sibling tasks can be stolen so 16 cores are not stuck in one 19-row search.
static void dfs_split(CTX *c, int r){
    if(r > N){
        if(c->ncomp[N]==1) finish(c);
        add_p2(c->nodes, c->sols);
        return;
    }
    if(r >= g_cutoff){
        dfs(c, r);
        add_p2(c->nodes, c->sols);
        return;
    }
    int pmin = c->cols[r-1][0], pmax = c->cols[r-1][c->nc[r-1]-1];
    for(int f=0; f<FPn; f++){
        for(int s = pmin - FPspan[f]; s <= pmax; s++){
            if(!place_row(c, r, f, s)) continue;
            int mark = c->trn;
            if(flood(c, r)){
                c->fs_f[r]=(int8_t)f; c->fs_s[r]=(int8_t)(s - pmin);
                CTX snap = *c;
                snap.nodes = 0;
                snap.sols = 0;
                int nr = r+1;
                unwind(c, mark);
                c->nc[r]=0;
                add_p2(1, 0);
                #pragma omp task firstprivate(snap, nr) untied
                dfs_split(&snap, nr);
                continue;
            }
            unwind(c, mark);
            c->nc[r]=0;
        }
    }
}

static void process_prefix(long long k){
    CTX c;
    init_ctx(&c, prefixes[k].si, stdout);
    if(replay(&c, &prefixes[k])) dfs_split(&c, D+1);
    #pragma omp taskwait
    #pragma omp atomic
    g_p2done++;
}
#endif

static void init_ctx(CTX*c, int si, FILE*out){
    memset(c->nc, 0, sizeof(c->nc));
    c->mask = 0; c->trn = 0; c->nodes=0; c->sols=0; c->out=out;
    c->nc[0]=1; c->cols[0][0]=0; c->st[0][0]=starts[si];
    c->comp[0][0]=0; c->ncomp[0]=1;
    c->mask = (u128)1 << CELL[starts[si]];
}

static int replay(CTX*c, Prefix*p){
    for(int r=1;r<=D;r++){
        int pmin = c->cols[r-1][0];
        if(!place_row(c, r, p->f[r], pmin + p->s[r] - 0 + 0)) return 0; // s stored rel pmin
        if(!flood(c, r)) return 0;
        c->fs_f[r]=p->f[r]; c->fs_s[r]=p->s[r];
    }
    return 1;
}

#ifdef _OPENMP
typedef struct {
    volatile int run;
    volatile long long *done, *nodes, *sols;
    long long npfx;
    double t0;
} CpuWatch;

static void *cpu_watch(void *arg){
    CpuWatch *w = (CpuWatch*)arg;
    long long prev_d = 0, prev_n = 0;
    double prev_t = w->t0;
    while(w->run){
        sleep(1);
        if(!w->run) break;
        double now = omp_get_wtime();
        if(now - prev_t < 60.0) continue;
        long long d = *w->done, n = *w->nodes, s = *w->sols;
        double dt = now - prev_t;
        double pfx_s = dt>0 ? (double)(d-prev_d)/dt : 0.0;
        double node_s = dt>0 ? (double)(n-prev_n)/dt : 0.0;
        double eta = pfx_s>0.0 ? (double)(w->npfx-d)/pfx_s : -1.0;
        fprintf(stderr,
            "cpu %.0fs  pfx %lld/%lld (%.2f%%)  rawsols=%lld  nodes=%lld  %.1f pfx/s  %.2f Mnodes/s  ETA %.0fs\n",
            now-w->t0, d, w->npfx, 100.0*(double)d/(double)w->npfx, s, n,
            pfx_s, node_s/1e6, eta);
        fflush(stderr);
        prev_d = d; prev_n = n; prev_t = now;
    }
    return NULL;
}
#endif

int main(int argc, char**argv){
    FILE *f = fopen(argv[1],"r");
    N = atoi(argv[2]);
    if(argc>3) W = atoi(argv[3]);
    if(argc>4) D = atoi(argv[4]);
    if(fscanf(f,"%d %d %d",&nstates,&ncells,&nstarts)!=3) return 1;
    STEP = malloc(sizeof(int)*4*nstates);
    CELL = malloc(sizeof(int)*nstates);
    starts = malloc(sizeof(int)*nstarts);
    for(int i=0;i<4*nstates;i++) if(fscanf(f,"%d",&STEP[i])!=1) return 1;
    for(int i=0;i<nstates;i++)   if(fscanf(f,"%d",&CELL[i])!=1) return 1;
    for(int i=0;i<nstarts;i++)   if(fscanf(f,"%d",&starts[i])!=1) return 1;
    fclose(f);
    if(4*N+2 != ncells){ fprintf(stderr,"area mismatch\n"); return 1; }
    FULL = (((u128)1)<<ncells)-1;
    gen_footprints();
    fprintf(stderr,"footprints(W=%d)=%d, states=%d, starts=%d, D=%d\n",W,FPn,nstates,nstarts,D);
    int lo = (argc>5)? atoi(argv[5]) : 0;
    int hi = (argc>6)? atoi(argv[6]) : nstarts;
    long long tnodes=0, tsols=0;

    if(D == 0){
        for(int si=lo; si<hi && si<nstarts; si++){
            CTX *c = malloc(sizeof(CTX));
            init_ctx(c, si, stdout);
            // row 1: cap at col 0 must sit above a row-1 cell -> generic dfs covers it
            dfs(c, 1);
            tnodes += c->nodes; tsols += c->sols;
            free(c);
        }
    } else {
        // phase 1: enumerate prefixes (rows 1..D)
        phase1 = 1;
        for(int si=lo; si<hi && si<nstarts; si++){
            CTX *c = malloc(sizeof(CTX));
            init_ctx(c, si, NULL);
            cur_si = si;
            dfs(c, 1);
            tnodes += c->nodes;
            free(c);
        }
        phase1 = 0;
        fprintf(stderr,"phase1: %lld prefixes\n", npfx);
#ifdef _OPENMP
        g_cutoff = N - 5;
        if(g_cutoff < D+1) g_cutoff = D+1;
        fprintf(stderr,"phase2: OpenMP threads=%d  task-split until row %d\n",
                omp_get_max_threads(), g_cutoff);
        g_p2done = 0; g_p2nodes = 0; g_p2sols = 0;
        CpuWatch watch = {1, &g_p2done, &g_p2nodes, &g_p2sols, npfx, omp_get_wtime()};
        pthread_t wtid;
        pthread_create(&wtid, NULL, cpu_watch, &watch);
        if(g_cutoff <= D+1){
            #pragma omp parallel for schedule(dynamic,1) reduction(+:tnodes,tsols)
            for(long long k=0; k<npfx; k++){
                CTX c;
                init_ctx(&c, prefixes[k].si, stdout);
                if(replay(&c, &prefixes[k])) dfs(&c, D+1);
                tnodes += c.nodes; tsols += c.sols;
                #pragma omp atomic
                g_p2done++;
                add_p2(c.nodes, c.sols);
            }
        } else {
            #pragma omp parallel
            {
                #pragma omp single
                #pragma omp taskloop grainsize(32)
                for(long long k=0; k<npfx; k++)
                    process_prefix(k);
            }
            tnodes += g_p2nodes;
            tsols += g_p2sols;
        }
        watch.run = 0;
        pthread_join(wtid, NULL);
#else
        for(long long k=0; k<npfx; k++){
            CTX *c = malloc(sizeof(CTX));
            init_ctx(c, prefixes[k].si, stdout);
            if(replay(c, &prefixes[k])) dfs(c, D+1);
            tnodes += c->nodes; tsols += c->sols;
            free(c);
        }
#endif
    }
    fprintf(stderr,"nodes=%lld rawsols=%lld\n", tnodes, tsols);
    return 0;
}
