// Simple-phase net search: DFS over layer footprints of the Nx1x1 cuboid
// while folding onto one or two target cuboids.
//
// Usage: ./sp_search tablesA.txt N [W] [D] [lo] [hi] [tablesB.txt] [--holes]
//   W = max footprint span (default 7), D = frontier depth (0 = plain DFS)
//   lo,hi = slice of box-A start states.
//   tablesB: dual-target mode (fold onto A and B together). D is ignored (run as 0).
//            One A-tree per A-start; all B states ride along and drop out when they fail.
//   --holes: dead-region pruning (default off).
// Solutions printed one per line as "r c r c ..." cell pairs.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>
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
#define MAXCELLS 128
#define UNRES  -1
#define NBMAX  2

typedef unsigned __int128 u128;

static int NB = 1, g_holes = 0;
static int *STEP[NBMAX], *CELL[NBMAX], *starts[NBMAX];
static int nstates[NBMAX], ncells[NBMAX], nstarts[NBMAX];
static int N, W = 7, D = 0;
static u128 FULL[NBMAX];
static int8_t g_nbr[NBMAX][MAXCELLS][4];

static int FPn;
static int8_t FPc[MAXFP][4];
static int8_t FPspan[MAXFP];

typedef struct {
    int nc[MAXR];
    int cols[MAXR][4];
    int st[NBMAX][MAXR][4];
    int8_t comp[MAXR][4];
    int8_t ncomp[MAXR];
    int8_t fs_f[MAXR], fs_s[MAXR];
    u128 mask[NBMAX];
    uint16_t tr[1024];
    int trn;
    long long nodes, sols;
    FILE *out;
    int8_t covcnt[NBMAX][MAXCELLS];
    int16_t pre[NBMAX][MAXCELLS];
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

static int load_tables(const char *path, int b){
    FILE *f = fopen(path, "r");
    if(!f){ fprintf(stderr,"cannot open %s\n", path); return 0; }
    if(fscanf(f,"%d %d %d",&nstates[b],&ncells[b],&nstarts[b])!=3) return 0;
    STEP[b] = malloc(sizeof(int)*4*nstates[b]);
    CELL[b] = malloc(sizeof(int)*nstates[b]);
    starts[b] = malloc(sizeof(int)*nstarts[b]);
    for(int i=0;i<4*nstates[b];i++) if(fscanf(f,"%d",&STEP[b][i])!=1) return 0;
    for(int i=0;i<nstates[b];i++)   if(fscanf(f,"%d",&CELL[b][i])!=1) return 0;
    for(int i=0;i<nstarts[b];i++)   if(fscanf(f,"%d",&starts[b][i])!=1) return 0;
    fclose(f);
    if(ncells[b] > MAXCELLS){ fprintf(stderr,"ncells too large\n"); return 0; }
    FULL[b] = (((u128)1)<<ncells[b])-1;
    int seen[MAXCELLS];
    for(int i=0;i<ncells[b];i++) seen[i]=0;
    for(int s=0;s<nstates[b];s++){
        int cell = CELL[b][s];
        if(seen[cell]) continue;
        seen[cell]=1;
        for(int d=0;d<4;d++) g_nbr[b][cell][d] = (int8_t)CELL[b][STEP[b][4*s+d]];
    }
    return 1;
}

static inline int idxof(CTX*c, int r, int col){
    if(r<0 || r>N+1) return -1;
    for(int i=0;i<c->nc[r];i++) if(c->cols[r][i]==col) return i;
    return -1;
}

static int hole_has_escape(CTX*c, int b, int h, int crow){
    for(int d=0;d<4;d++){
        int ycell = g_nbr[b][h][d];
        int pr = c->pre[b][ycell];
        if(pr < 0) continue;
        int rr = pr>>2, ii = pr&3;
        int cc = c->cols[rr][ii];
        int s = c->st[b][rr][ii];
        int pd = -1;
        for(int k=0;k<4;k++){
            if(CELL[b][STEP[b][4*s+k]] == h){ pd = k; break; }
        }
        if(pd < 0) continue;
        int xr = rr, xc = cc;
        if(pd==RIGHT) xc++;
        else if(pd==LEFT) xc--;
        else if(pd==DOWN) xr++;
        else xr--;
        if(xr < 0) continue;
        int j = idxof(c, xr, xc);
        if(j >= 0){
            if(c->st[b][xr][j] == UNRES) return 1;
        } else {
            if(xr > crow) return 1;
            if(xr == N+1) return 1;
        }
    }
    return 0;
}

static int after_cover(CTX*c, int b, int cell, int crow){
    if(!g_holes) return 1;
    for(int d=0;d<4;d++) c->covcnt[b][g_nbr[b][cell][d]]++;
    for(int d=0;d<4;d++){
        int h = g_nbr[b][cell][d];
        if(c->covcnt[b][h]==4 && !(c->mask[b] & ((u128)1<<h))){
            if(!hole_has_escape(c, b, h, crow)) return 0;
        }
    }
    return 1;
}

static void uncover(CTX*c, int b, int cell){
    for(int d=0;d<4;d++) c->covcnt[b][g_nbr[b][cell][d]]--;
    c->pre[b][cell] = -1;
}

static int flood(CTX*c, int r0){
    uint16_t q[512]; int qn=0;
    for(int i=0;i<c->nc[r0];i++) q[qn++] = (uint16_t)((r0<<2)|i);
    while(qn){
        uint16_t v=q[--qn]; int r=v>>2, i=v&3;
        if(c->st[0][r][i]!=UNRES) continue;
        int col=c->cols[r][i], j, have=0, nr=0, ni=0, dir=0;
        if((j=idxof(c,r-1,col))>=0 && c->st[0][r-1][j]>=0){ have=1; nr=r-1; ni=j; dir=DOWN; }
        else if((j=idxof(c,r+1,col))>=0 && c->st[0][r+1][j]>=0){ have=1; nr=r+1; ni=j; dir=UP; }
        else if((j=idxof(c,r,col-1))>=0 && c->st[0][r][j]>=0){ have=1; nr=r; ni=j; dir=RIGHT; }
        else if((j=idxof(c,r,col+1))>=0 && c->st[0][r][j]>=0){ have=1; nr=r; ni=j; dir=LEFT; }
        if(!have) continue;
        int s[NBMAX];
        for(int b=0;b<NB;b++) s[b]=STEP[b][4*c->st[b][nr][ni]+dir];
        int fail=0;
        for(int b=0;b<NB && !fail;b++){
            if((j=idxof(c,r-1,col))>=0 && c->st[0][r-1][j]>=0 && STEP[b][4*s[b]+UP]   !=c->st[b][r-1][j]) fail=1;
            if((j=idxof(c,r+1,col))>=0 && c->st[0][r+1][j]>=0 && STEP[b][4*s[b]+DOWN] !=c->st[b][r+1][j]) fail=1;
            if((j=idxof(c,r,col-1))>=0 && c->st[0][r][j]>=0   && STEP[b][4*s[b]+LEFT] !=c->st[b][r][j])   fail=1;
            if((j=idxof(c,r,col+1))>=0 && c->st[0][r][j]>=0   && STEP[b][4*s[b]+RIGHT]!=c->st[b][r][j])   fail=1;
            if(c->mask[b] & ((u128)1 << CELL[b][s[b]])) fail=1;
        }
        if(fail) return 0;
        for(int b=0;b<NB;b++){
            c->st[b][r][i]=s[b];
            c->mask[b] |= (u128)1 << CELL[b][s[b]];
        }
        c->tr[c->trn++] = v;
        for(int b=0;b<NB;b++){
            int cell = CELL[b][s[b]];
            c->pre[b][cell] = (int16_t)v;
            if(!after_cover(c, b, cell, r0)) return 0;
        }
        if((j=idxof(c,r-1,col))>=0 && c->st[0][r-1][j]==UNRES) q[qn++]=(uint16_t)(((r-1)<<2)|j);
        if((j=idxof(c,r+1,col))>=0 && c->st[0][r+1][j]==UNRES) q[qn++]=(uint16_t)(((r+1)<<2)|j);
        if((j=idxof(c,r,col-1))>=0 && c->st[0][r][j]==UNRES)   q[qn++]=(uint16_t)((r<<2)|j);
        if((j=idxof(c,r,col+1))>=0 && c->st[0][r][j]==UNRES)   q[qn++]=(uint16_t)((r<<2)|j);
    }
    return 1;
}

static void unwind(CTX*c, int mark){
    while(c->trn > mark){
        uint16_t v = c->tr[--c->trn];
        int r=v>>2, i=v&3;
        for(int b=0;b<NB;b++){
            int cell = CELL[b][c->st[b][r][i]];
            if(g_holes) uncover(c, b, cell);
            else c->pre[b][cell] = -1;
            c->mask[b] &= ~((u128)1 << cell);
            c->st[b][r][i] = UNRES;
        }
    }
}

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

static int place_row(CTX*c, int r, int f, int s){
    int pr = r-1;
    int ncand[4];
    for(int j=0;j<4;j++) ncand[j] = s + FPc[f][j];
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
    c->nc[r]=4;
    for(int j=0;j<4;j++){
        c->cols[r][j]=ncand[j];
        for(int b=0;b<NB;b++) c->st[b][r][j]=UNRES;
    }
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

typedef struct {
    int st[MAXR][4];
    u128 mask;
    int8_t covcnt[MAXCELLS];
    int16_t pre[MAXCELLS];
} BCTX;

static void dfs(CTX*c, int r);
static void dfs_dual(CTX*c, int r, BCTX *bs, int nlive);
static void init_ctx(CTX*c, int s0, int s1, FILE*out);
static int replay(CTX*c, Prefix*p);

static void init_B(BCTX *b, int sB){
    memset(b, 0, sizeof(*b));
    memset(b->st, 0xFF, sizeof(b->st));
    memset(b->pre, 0xFF, sizeof(b->pre));
    b->st[0][0] = sB;
    int cell = CELL[1][sB];
    b->mask = (u128)1 << cell;
    b->pre[cell] = 0;
    if(g_holes){
        for(int d=0;d<4;d++) b->covcnt[g_nbr[1][cell][d]]++;
    }
}

static int b_hole_escape(CTX*c, BCTX*b, int h, int crow){
    for(int d=0;d<4;d++){
        int ycell = g_nbr[1][h][d];
        int pr = b->pre[ycell];
        if(pr < 0) continue;
        int rr = pr>>2, ii = pr&3;
        int cc = c->cols[rr][ii];
        int s = b->st[rr][ii];
        int pd = -1;
        for(int k=0;k<4;k++){
            if(CELL[1][STEP[1][4*s+k]] == h){ pd = k; break; }
        }
        if(pd < 0) continue;
        int xr = rr, xc = cc;
        if(pd==RIGHT) xc++;
        else if(pd==LEFT) xc--;
        else if(pd==DOWN) xr++;
        else xr--;
        if(xr < 0) continue;
        int j = idxof(c, xr, xc);
        if(j >= 0){
            if(b->st[xr][j] == UNRES) return 1;
        } else {
            if(xr > crow) return 1;
            if(xr == N+1) return 1;
        }
    }
    return 0;
}

static int b_after_cover(CTX*c, BCTX*b, int cell, int crow){
    if(!g_holes) return 1;
    for(int d=0;d<4;d++) b->covcnt[g_nbr[1][cell][d]]++;
    for(int d=0;d<4;d++){
        int h = g_nbr[1][cell][d];
        if(b->covcnt[h]==4 && !(b->mask & ((u128)1<<h))){
            if(!b_hole_escape(c, b, h, crow)) return 0;
        }
    }
    return 1;
}

static void b_unwind(BCTX*b, CTX*c, int mark){
    for(int t=c->trn; t>mark; ){
        uint16_t v = c->tr[--t];
        int r=v>>2, i=v&3;
        if(b->st[r][i] == UNRES) continue;
        int cell = CELL[1][b->st[r][i]];
        if(g_holes){
            for(int d=0;d<4;d++) b->covcnt[g_nbr[1][cell][d]]--;
            b->pre[cell] = -1;
        } else {
            b->pre[cell] = -1;
        }
        b->mask &= ~((u128)1 << cell);
        b->st[r][i] = UNRES;
    }
}

static int apply_B(BCTX*b, CTX*c, int mark, int crow){
    for(int t=mark; t<c->trn; t++){
        uint16_t v = c->tr[t];
        int r=v>>2, i=v&3, col=c->cols[r][i];
        int j, have=0, nr=0, ni=0, dir=0;
        /* Parent from B cells already applied (trail order), not A's final
           flood state — a later A-neighbor would be an unseen parent here. */
        if((j=idxof(c,r-1,col))>=0 && b->st[r-1][j]>=0){ have=1; nr=r-1; ni=j; dir=DOWN; }
        else if((j=idxof(c,r+1,col))>=0 && b->st[r+1][j]>=0){ have=1; nr=r+1; ni=j; dir=UP; }
        else if((j=idxof(c,r,col-1))>=0 && b->st[r][j]>=0){ have=1; nr=r; ni=j; dir=RIGHT; }
        else if((j=idxof(c,r,col+1))>=0 && b->st[r][j]>=0){ have=1; nr=r; ni=j; dir=LEFT; }
        if(!have){ b_unwind(b,c,mark); return 0; }
        int s = STEP[1][4*b->st[nr][ni]+dir];
        int fail=0;
        if((j=idxof(c,r-1,col))>=0 && b->st[r-1][j]>=0 && STEP[1][4*s+UP]   !=b->st[r-1][j]) fail=1;
        if((j=idxof(c,r+1,col))>=0 && b->st[r+1][j]>=0 && STEP[1][4*s+DOWN] !=b->st[r+1][j]) fail=1;
        if((j=idxof(c,r,col-1))>=0 && b->st[r][j]>=0   && STEP[1][4*s+LEFT] !=b->st[r][j])   fail=1;
        if((j=idxof(c,r,col+1))>=0 && b->st[r][j]>=0   && STEP[1][4*s+RIGHT]!=b->st[r][j])   fail=1;
        int cell = CELL[1][s];
        if(fail || (b->mask & ((u128)1<<cell))){ b_unwind(b,c,mark); return 0; }
        b->st[r][i]=s;
        b->mask |= (u128)1 << cell;
        b->pre[cell] = (int16_t)v;
        if(!b_after_cover(c, b, cell, crow)){ b_unwind(b,c,mark); return 0; }
    }
    return 1;
}

static int filter_B(CTX*c, BCTX*bs, int nlive, int mark, int crow){
    int nnew=0, nc=c->nc[crow];
    for(int i=0;i<nlive;i++){
        for(int j=0;j<nc;j++) bs[i].st[crow][j]=UNRES;
        if(apply_B(&bs[i], c, mark, crow)){
            if(nnew!=i){ BCTX tmp=bs[nnew]; bs[nnew]=bs[i]; bs[i]=tmp; }
            nnew++;
        }
    }
    return nnew;
}

static void finish_dual(CTX*c, BCTX*bs, int nlive){
    for(int j=0;j<4;j++){
        int sA = STEP[0][4*c->st[0][N][j]+DOWN];
        u128 bitA = (u128)1 << CELL[0][sA];
        if(c->mask[0] & bitA) continue;
        if((c->mask[0]|bitA) != FULL[0]) continue;
        for(int k=0;k<nlive;k++){
            int sB = STEP[1][4*bs[k].st[N][j]+DOWN];
            u128 bitB = (u128)1 << CELL[1][sB];
            if(bs[k].mask & bitB) continue;
            if((bs[k].mask|bitB) != FULL[1]) continue;
            emit(c, c->cols[N][j]);
        }
    }
}

static void finish(CTX*c){
    for(int j=0;j<4;j++){
        int ok=1;
        for(int b=0;b<NB;b++){
            int s = STEP[b][4*c->st[b][N][j]+DOWN];
            u128 bit = (u128)1 << CELL[b][s];
            if(c->mask[b] & bit){ ok=0; break; }
            if((c->mask[b]|bit) != FULL[b]){ ok=0; break; }
        }
        if(ok) emit(c, c->cols[N][j]);
    }
}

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

static void dfs_dual(CTX*c, int r, BCTX *bs, int nlive){
    if(r > N){ if(c->ncomp[N]==1) finish_dual(c, bs, nlive); return; }
    int pmin = c->cols[r-1][0], pmax = c->cols[r-1][c->nc[r-1]-1];
    for(int f=0; f<FPn; f++){
        for(int s = pmin - FPspan[f]; s <= pmax; s++){
            if(!place_row(c, r, f, s)) continue;
            c->nodes++;
            int mark = c->trn;
            if(flood(c, r)){
                int nnew = filter_B(c, bs, nlive, mark, r);
                if(nnew){
                    c->fs_f[r]=(int8_t)f; c->fs_s[r]=(int8_t)(s - pmin);
                    dfs_dual(c, r+1, bs, nnew);
                    for(int i=0;i<nnew;i++) b_unwind(&bs[i], c, mark);
                }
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

static void dfs_dual_split(CTX *c, int r, BCTX *bs, int nlive){
    if(r > N){
        if(c->ncomp[N]==1) finish_dual(c, bs, nlive);
        add_p2(c->nodes, c->sols);
        return;
    }
    if(r >= g_cutoff){
        dfs_dual(c, r, bs, nlive);
        add_p2(c->nodes, c->sols);
        return;
    }
    int pmin = c->cols[r-1][0], pmax = c->cols[r-1][c->nc[r-1]-1];
    for(int f=0; f<FPn; f++){
        for(int s = pmin - FPspan[f]; s <= pmax; s++){
            if(!place_row(c, r, f, s)) continue;
            int mark = c->trn;
            if(flood(c, r)){
                int nnew = filter_B(c, bs, nlive, mark, r);
                if(nnew){
                    c->fs_f[r]=(int8_t)f; c->fs_s[r]=(int8_t)(s - pmin);
                    CTX snap = *c;
                    snap.nodes = 0;
                    snap.sols = 0;
                    int nr = r+1;
                    BCTX *bsnap = malloc(sizeof(BCTX)*(size_t)nnew);
                    if(!bsnap){
                        dfs_dual(c, nr, bs, nnew);
                        for(int i=0;i<nnew;i++) b_unwind(&bs[i], c, mark);
                        unwind(c, mark);
                        c->nc[r]=0;
                        add_p2(c->nodes, c->sols);
                        c->nodes = 0; c->sols = 0;
                        continue;
                    }
                    memcpy(bsnap, bs, sizeof(BCTX)*(size_t)nnew);
                    for(int i=0;i<nnew;i++) b_unwind(&bs[i], c, mark);
                    unwind(c, mark);
                    c->nc[r]=0;
                    add_p2(1, 0);
                    #pragma omp task firstprivate(snap, nr, bsnap, nnew) untied
                    {
                        dfs_dual_split(&snap, nr, bsnap, nnew);
                        free(bsnap);
                    }
                    continue;
                }
            }
            unwind(c, mark);
            c->nc[r]=0;
        }
    }
}

static void process_prefix(long long k){
    CTX c;
    init_ctx(&c, starts[0][prefixes[k].si], 0, stdout);
    if(replay(&c, &prefixes[k])) dfs_split(&c, D+1);
    #pragma omp taskwait
    #pragma omp atomic
    g_p2done++;
}
#endif

static void init_ctx(CTX*c, int s0, int s1, FILE*out){
    memset(c, 0, sizeof(*c));
    memset(c->pre, 0xFF, sizeof(c->pre));
    c->out=out;
    c->nc[0]=1; c->cols[0][0]=0;
    c->comp[0][0]=0; c->ncomp[0]=1;
    int ss[2] = {s0, s1};
    for(int b=0;b<NB;b++){
        c->st[b][0][0]=ss[b];
        int cell = CELL[b][ss[b]];
        c->mask[b] = (u128)1 << cell;
        c->pre[b][cell] = 0;
        if(g_holes){
            for(int d=0;d<4;d++) c->covcnt[b][g_nbr[b][cell][d]]++;
        }
    }
}

static int replay(CTX*c, Prefix*p){
    for(int r=1;r<=D;r++){
        int pmin = c->cols[r-1][0];
        if(!place_row(c, r, p->f[r], pmin + p->s[r])) return 0;
        if(!flood(c, r)) return 0;
        c->fs_f[r]=p->f[r]; c->fs_s[r]=p->s[r];
    }
    return 1;
}

#ifdef _OPENMP
typedef struct {
    volatile int run;
    volatile long long *done, *nodes, *sols;
    long long ntotal;
    int dual;
    double t0;
} CpuWatch;

static void *cpu_watch(void *arg){
    CpuWatch *w = (CpuWatch*)arg;
    double last_print = w->t0;
    while(w->run){
        sleep(1);
        if(!w->run) break;
        double now = omp_get_wtime();
        if(now - last_print < 60.0) continue;
        last_print = now;
        long long d = *w->done, n = *w->nodes, s = *w->sols;
        double elapsed = now - w->t0;
        if(elapsed <= 0.0) elapsed = 1e-9;
        double unit_s = (double)d / elapsed;
        double node_s = (double)n / elapsed;
        double pct = w->ntotal ? 100.0*(double)d/(double)w->ntotal : 0.0;
        if(w->dual){
            if(d > 0){
                fprintf(stderr,
                    "cpu %.0fs  starts %lld/%lld (%.2f%%)  rawsols=%lld  nodes=%lld  %.2f Mnodes/s  ETA %.0fs\n",
                    elapsed, d, w->ntotal, pct, s, n, node_s/1e6,
                    (double)(w->ntotal-d)/unit_s);
            } else {
                fprintf(stderr,
                    "cpu %.0fs  starts %lld/%lld (%.2f%%)  rawsols=%lld  nodes=%lld  %.2f Mnodes/s\n",
                    elapsed, d, w->ntotal, pct, s, n, node_s/1e6);
            }
        } else if(d > 0){
            fprintf(stderr,
                "cpu %.0fs  pfx %lld/%lld (%.2f%%)  rawsols=%lld  nodes=%lld  %.1f pfx/s  %.2f Mnodes/s  ETA %.0fs\n",
                elapsed, d, w->ntotal, pct, s, n, unit_s, node_s/1e6,
                (double)(w->ntotal-d)/unit_s);
        } else {
            fprintf(stderr,
                "cpu %.0fs  pfx %lld/%lld (%.2f%%)  rawsols=%lld  nodes=%lld  %.1f pfx/s  %.2f Mnodes/s\n",
                elapsed, d, w->ntotal, pct, s, n, unit_s, node_s/1e6);
        }
        fflush(stderr);
    }
    return NULL;
}
#endif

static int is_int_token(const char *s){
    if(!s || !*s) return 0;
    if(*s=='-' || *s=='+') s++;
    if(!*s) return 0;
    for(; *s; s++) if(!isdigit((unsigned char)*s)) return 0;
    return 1;
}

int main(int argc, char**argv){
    char *pos[16]; int np=0;
    for(int i=1;i<argc;i++){
        if(strcmp(argv[i],"--holes")==0) g_holes=1;
        else if(np<16) pos[np++]=argv[i];
    }
    if(np<2){
        fprintf(stderr,"usage: %s tablesA.txt N [W] [D] [lo] [hi] [tablesB.txt] [--holes]\n", argv[0]);
        return 2;
    }
    const char *tablesB = NULL;
    if(np>=3 && !is_int_token(pos[np-1])){
        tablesB = pos[--np];
        NB = 2;
    }
    N = atoi(pos[1]);
    if(np>2) W = atoi(pos[2]);
    if(np>3) D = atoi(pos[3]);
    if(!load_tables(pos[0], 0)) return 1;
    if(tablesB){
        if(!load_tables(tablesB, 1)) return 1;
        if(ncells[0] != ncells[1] || 4*N+2 != ncells[0]){
            fprintf(stderr,"area mismatch\n"); return 1;
        }
        D = 0;
    } else if(4*N+2 != ncells[0]){
        fprintf(stderr,"area mismatch\n"); return 1;
    }
    gen_footprints();
    int lo = (np>4)? atoi(pos[4]) : 0;
    int hi = (np>5)? atoi(pos[5]) : nstarts[0];
    if(lo<0) lo=0;
    if(hi>nstarts[0]) hi=nstarts[0];
    fprintf(stderr,"footprints(W=%d)=%d, NB=%d holes=%d, A states=%d starts=%d",
            W,FPn,NB,g_holes,nstates[0],nstarts[0]);
    if(NB==2) fprintf(stderr,", B states=%d starts=%d (inner uses ALL B states)", nstates[1], nstarts[1]);
    fprintf(stderr,", D=%d lo=%d hi=%d\n", D, lo, hi);

    long long tnodes=0, tsols=0;

    if(NB==2){
        int nB = nstates[1];
        NB = 1;
#ifdef _OPENMP
        /* Split only the first two rows. Deeper split copies every live BCTX
           (~1KB each, up to all B states) and can blow RAM; 46 A-starts plus
           row-1/2 tasks are enough work for 8 cores. */
        g_cutoff = 3;
        if(g_cutoff > N) g_cutoff = N;
        if(g_cutoff < 2) g_cutoff = 2;
        long long ntotal = hi - lo;
        fprintf(stderr,"dual: shared-A over %d B states, OpenMP threads=%d  task-split until row %d  A-starts=%lld\n",
                nB, omp_get_max_threads(), g_cutoff, ntotal);
        g_p2done = 0; g_p2nodes = 0; g_p2sols = 0;
        CpuWatch watch = {1, &g_p2done, &g_p2nodes, &g_p2sols, ntotal, 1, omp_get_wtime()};
        pthread_t wtid;
        pthread_create(&wtid, NULL, cpu_watch, &watch);
        #pragma omp parallel
        {
            #pragma omp for schedule(dynamic,1)
            for(int siA=lo; siA<hi; siA++){
                CTX c;
                init_ctx(&c, starts[0][siA], 0, stdout);
                BCTX *bs = malloc(sizeof(BCTX)*(size_t)nB);
                if(!bs){ fprintf(stderr,"out of memory\n"); continue; }
                for(int sB=0; sB<nB; sB++) init_B(&bs[sB], sB);
                dfs_dual_split(&c, 1, bs, nB);
                #pragma omp taskwait
                free(bs);
                #pragma omp atomic
                g_p2done++;
            }
        }
        tnodes = g_p2nodes; tsols = g_p2sols;
        watch.run = 0;
        pthread_join(wtid, NULL);
#else
        for(int siA=lo; siA<hi; siA++){
            CTX c;
            init_ctx(&c, starts[0][siA], 0, stdout);
            BCTX *bs = malloc(sizeof(BCTX)*(size_t)nB);
            if(!bs){ fprintf(stderr,"out of memory\n"); return 1; }
            for(int sB=0; sB<nB; sB++) init_B(&bs[sB], sB);
            dfs_dual(&c, 1, bs, nB);
            tnodes += c.nodes; tsols += c.sols;
            free(bs);
        }
#endif
    } else if(D == 0){
#ifdef _OPENMP
        g_cutoff = N - 5;
        if(g_cutoff < 1) g_cutoff = 1;
        long long ntotal = hi - lo;
        fprintf(stderr,"single D=0: OpenMP threads=%d  task-split until row %d  starts=%lld\n",
                omp_get_max_threads(), g_cutoff, ntotal);
        g_p2done = 0; g_p2nodes = 0; g_p2sols = 0;
        CpuWatch watch = {1, &g_p2done, &g_p2nodes, &g_p2sols, ntotal, 0, omp_get_wtime()};
        pthread_t wtid;
        pthread_create(&wtid, NULL, cpu_watch, &watch);
        if(g_cutoff <= 1){
            #pragma omp parallel for schedule(dynamic,1)
            for(int si=lo; si<hi; si++){
                CTX c;
                init_ctx(&c, starts[0][si], 0, stdout);
                dfs(&c, 1);
                add_p2(c.nodes, c.sols);
                #pragma omp atomic
                g_p2done++;
            }
        } else {
            #pragma omp parallel
            {
                #pragma omp for schedule(dynamic,1)
                for(int si=lo; si<hi; si++){
                    CTX c;
                    init_ctx(&c, starts[0][si], 0, stdout);
                    dfs_split(&c, 1);
                    #pragma omp taskwait
                    #pragma omp atomic
                    g_p2done++;
                }
            }
        }
        tnodes = g_p2nodes; tsols = g_p2sols;
        watch.run = 0;
        pthread_join(wtid, NULL);
#else
        for(int si=lo; si<hi; si++){
            CTX *c = malloc(sizeof(CTX));
            init_ctx(c, starts[0][si], 0, stdout);
            dfs(c, 1);
            tnodes += c->nodes; tsols += c->sols;
            free(c);
        }
#endif
    } else {
        phase1 = 1;
        for(int si=lo; si<hi; si++){
            CTX *c = malloc(sizeof(CTX));
            init_ctx(c, starts[0][si], 0, NULL);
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
        CpuWatch watch = {1, &g_p2done, &g_p2nodes, &g_p2sols, npfx, 0, omp_get_wtime()};
        pthread_t wtid;
        pthread_create(&wtid, NULL, cpu_watch, &watch);
        if(g_cutoff <= D+1){
            #pragma omp parallel for schedule(dynamic,1) reduction(+:tnodes,tsols)
            for(long long k=0; k<npfx; k++){
                CTX c;
                init_ctx(&c, starts[0][prefixes[k].si], 0, stdout);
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
            init_ctx(c, starts[0][prefixes[k].si], 0, stdout);
            if(replay(c, &prefixes[k])) dfs(c, D+1);
            tnodes += c->nodes; tsols += c->sols;
            free(c);
        }
#endif
    }
    fprintf(stderr,"nodes=%lld rawsols=%lld\n", tnodes, tsols);
    return 0;
}
