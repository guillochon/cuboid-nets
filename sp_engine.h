// sp_engine.h - shared simple-phase search engine, compiled both as plain C
// (host testing) and CUDA device code. Logic mirrors the validated sp_search.c.
//
// NB in {1,2}: fold onto one or two target boxes at once. NB=1 is the
// original single-box engine. Hole pruning is host-only (--holes), default off.
#ifndef SP_ENGINE_H
#define SP_ENGINE_H
#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

#ifdef __CUDA_ARCH__
#define REC_IDX(ctr) atomicAdd(ctr, 1ULL)
#else
#define REC_IDX(ctr) ((*(ctr))++)
#endif

#define RIGHT 0
#define LEFT  1
#define DOWN  2
#define UP    3
#define MAXR   32
#define TRCAP  256
#define MAXCELLS 128
#define ENG_UNRES -1
#define ENG_NBMAX 2

#ifdef __CUDA_ARCH__
#define TBL(p,i) __ldg(&(p)[i])
#else
#define TBL(p,i) ((p)[i])
#endif

typedef struct { uint64_t lo, hi; } Mask;
static HD int  mtest(Mask m, int b){ return b<64 ? (int)((m.lo>>b)&1) : (int)((m.hi>>(b-64))&1); }
static HD void mset (Mask*m, int b){ if(b<64) m->lo|=1ULL<<b; else m->hi|=1ULL<<(b-64); }
static HD void mclr (Mask*m, int b){ if(b<64) m->lo&=~(1ULL<<b); else m->hi&=~(1ULL<<(b-64)); }
static HD int  meqfull(Mask m, int b, Mask full){
    Mask t=m; mset(&t,b); return t.lo==full.lo && t.hi==full.hi; }

typedef struct { int16_t si; int8_t bj; int8_t f[MAXR]; int8_t s[MAXR]; } Rec;

typedef struct {
    int NB;                 // 1 or 2
    int holes;              // 0/1; ignored on device
    const int *STEP[ENG_NBMAX], *CELL[ENG_NBMAX];
    const int8_t *FPc;
    const int8_t *FPspan;
    int FPn, W, N;
    int ncells[ENG_NBMAX];
    Mask FULLM[ENG_NBMAX];
    int nc[MAXR];
    int16_t cols[MAXR][4];
    int16_t st[ENG_NBMAX][MAXR][4];
    int8_t comp[MAXR][4];
    int8_t ncmp[MAXR];
    int8_t fs_f[MAXR], fs_s[MAXR];
    Mask mask[ENG_NBMAX];
    uint16_t tr[TRCAP];
    int trn;
    long long nodes;
#ifndef __CUDA_ARCH__
    int8_t covcnt[ENG_NBMAX][MAXCELLS];
    int16_t pre[ENG_NBMAX][MAXCELLS];   // -1, else (r<<2)|i
    const int8_t *nbr[ENG_NBMAX];       // [cell*4 + dir]
#endif
} ECtx;

static HD int e_idxof(ECtx*c, int r, int col){
    if((unsigned)r > (unsigned)(c->N+1)) return -1;
    int n=c->nc[r];
    if(n==4){
        if(c->cols[r][0]==col) return 0;
        if(c->cols[r][1]==col) return 1;
        if(c->cols[r][2]==col) return 2;
        if(c->cols[r][3]==col) return 3;
        return -1;
    }
    for(int i=0;i<n;i++) if(c->cols[r][i]==col) return i;
    return -1;
}

#ifndef __CUDA_ARCH__
static HD int e_hole_escape(ECtx*c, int b, int h, int crow){
    const int8_t *nbr = c->nbr[b];
    if(!nbr) return 1;
    for(int d=0;d<4;d++){
        int ycell = nbr[h*4+d];
        int pr = c->pre[b][ycell];
        if(pr < 0) continue;
        int rr = pr>>2, ii = pr&3;
        int cc = c->cols[rr][ii];
        int s = c->st[b][rr][ii];
        int pd = -1;
        for(int k=0;k<4;k++){
            int ns = TBL(c->STEP[b], 4*s+k);
            if(TBL(c->CELL[b], ns) == h){ pd = k; break; }
        }
        if(pd < 0) continue;
        int xr = rr, xc = cc;
        if(pd==RIGHT) xc++;
        else if(pd==LEFT) xc--;
        else if(pd==DOWN) xr++;
        else xr--;
        if(xr < 0) continue;
        int j = e_idxof(c, xr, xc);
        if(j >= 0){
            if(c->st[b][xr][j] == ENG_UNRES) return 1;
        } else {
            if(xr > crow) return 1;
            if(xr == c->N+1) return 1;
        }
    }
    return 0;
}

static HD int e_after_cover(ECtx*c, int b, int cell, int crow){
    if(!c->holes || !c->nbr[b]) return 1;
    const int8_t *nbr = c->nbr[b];
    for(int d=0;d<4;d++) c->covcnt[b][nbr[cell*4+d]]++;
    for(int d=0;d<4;d++){
        int h = nbr[cell*4+d];
        if(c->covcnt[b][h]==4 && !mtest(c->mask[b], h)){
            if(!e_hole_escape(c, b, h, crow)) return 0;
        }
    }
    return 1;
}

static HD void e_uncover(ECtx*c, int b, int cell){
    if(!c->nbr[b]) { c->pre[b][cell]=-1; return; }
    const int8_t *nbr = c->nbr[b];
    for(int d=0;d<4;d++) c->covcnt[b][nbr[cell*4+d]]--;
    c->pre[b][cell] = -1;
}
#endif

static HD int e_flood(ECtx*c, int r0){
    uint16_t q[TRCAP]; int qn=0;
    for(int i=0;i<c->nc[r0];i++) q[qn++] = (uint16_t)((r0<<2)|i);
    while(qn){
        uint16_t v=q[--qn]; int r=v>>2, i=v&3;
        if(c->st[0][r][i]!=ENG_UNRES) continue;
        int col=c->cols[r][i], j, have=0, nr=0, ni=0, dir=0;
        if((j=e_idxof(c,r-1,col))>=0 && c->st[0][r-1][j]>=0){ have=1; nr=r-1; ni=j; dir=DOWN; }
        else if((j=e_idxof(c,r+1,col))>=0 && c->st[0][r+1][j]>=0){ have=1; nr=r+1; ni=j; dir=UP; }
        else if((j=e_idxof(c,r,col-1))>=0 && c->st[0][r][j]>=0){ have=1; nr=r; ni=j; dir=RIGHT; }
        else if((j=e_idxof(c,r,col+1))>=0 && c->st[0][r][j]>=0){ have=1; nr=r; ni=j; dir=LEFT; }
        if(!have) continue;
        int s[ENG_NBMAX];
        for(int b=0;b<c->NB;b++) s[b]=TBL(c->STEP[b], 4*c->st[b][nr][ni]+dir);
        for(int b=0;b<c->NB;b++){
            if((j=e_idxof(c,r-1,col))>=0 && c->st[0][r-1][j]>=0 && TBL(c->STEP[b],4*s[b]+UP)   !=c->st[b][r-1][j]) return 0;
            if((j=e_idxof(c,r+1,col))>=0 && c->st[0][r+1][j]>=0 && TBL(c->STEP[b],4*s[b]+DOWN) !=c->st[b][r+1][j]) return 0;
            if((j=e_idxof(c,r,col-1))>=0 && c->st[0][r][j]>=0   && TBL(c->STEP[b],4*s[b]+LEFT) !=c->st[b][r][j])   return 0;
            if((j=e_idxof(c,r,col+1))>=0 && c->st[0][r][j]>=0   && TBL(c->STEP[b],4*s[b]+RIGHT)!=c->st[b][r][j])   return 0;
            int cell = TBL(c->CELL[b], s[b]);
            if(mtest(c->mask[b], cell)) return 0;
        }
        if(c->trn>=TRCAP) return 0;
        for(int b=0;b<c->NB;b++){
            c->st[b][r][i]=(int16_t)s[b];
            mset(&c->mask[b], TBL(c->CELL[b], s[b]));
        }
        c->tr[c->trn++]=v;
#ifndef __CUDA_ARCH__
        for(int b=0;b<c->NB;b++){
            int cell = TBL(c->CELL[b], s[b]);
            c->pre[b][cell] = (int16_t)v;
            if(!e_after_cover(c, b, cell, r0)) return 0;
        }
#endif
        if(qn>=TRCAP-4) return 0;
        if((j=e_idxof(c,r-1,col))>=0 && c->st[0][r-1][j]==ENG_UNRES) q[qn++]=(uint16_t)(((r-1)<<2)|j);
        if((j=e_idxof(c,r+1,col))>=0 && c->st[0][r+1][j]==ENG_UNRES) q[qn++]=(uint16_t)(((r+1)<<2)|j);
        if((j=e_idxof(c,r,col-1))>=0 && c->st[0][r][j]==ENG_UNRES)   q[qn++]=(uint16_t)((r<<2)|j);
        if((j=e_idxof(c,r,col+1))>=0 && c->st[0][r][j]==ENG_UNRES)   q[qn++]=(uint16_t)((r<<2)|j);
    }
    return 1;
}

static HD void e_unwind(ECtx*c, int mark){
    while(c->trn > mark){
        uint16_t v=c->tr[--c->trn];
        int r=v>>2, i=v&3;
        for(int b=0;b<c->NB;b++){
#ifndef __CUDA_ARCH__
            int cell = TBL(c->CELL[b], c->st[b][r][i]);
            if(c->holes) e_uncover(c, b, cell);
            else c->pre[b][cell] = -1;
            mclr(&c->mask[b], cell);
#else
            mclr(&c->mask[b], TBL(c->CELL[b], c->st[b][r][i]));
#endif
            c->st[b][r][i]=ENG_UNRES;
        }
    }
}

static HD int e_uffind(int*p,int x){ while(p[x]!=x){p[x]=p[p[x]];x=p[x];} return x; }
static HD void e_ufunion(int*p,int a,int b){ a=e_uffind(p,a);b=e_uffind(p,b); if(a!=b)p[a]=b; }

static HD int e_place_row(ECtx*c, int r, int f, int s){
    int pr=r-1, ncand[4];
    for(int j=0;j<4;j++) ncand[j]=s+c->FPc[4*f+j];
    int touched=0, par[8];
    for(int k=0;k<8;k++) par[k]=k;
    for(int j=0;j<3;j++) if(ncand[j+1]==ncand[j]+1) e_ufunion(par,4+j,4+j+1);
    for(int i=0;i<c->nc[pr];i++){
        for(int j=0;j<4;j++) if(c->cols[pr][i]==ncand[j]){
            e_ufunion(par, c->comp[pr][i], 4+j);
            touched |= 1 << c->comp[pr][i];
        }
    }
    for(int k=0;k<c->ncmp[pr];k++) if(!((touched>>k)&1)) return 0;
    c->nc[r]=4;
    for(int j=0;j<4;j++){
        c->cols[r][j]=(int16_t)ncand[j];
        for(int b=0;b<c->NB;b++) c->st[b][r][j]=ENG_UNRES;
    }
    int lab[8], nl=0;
    for(int k=0;k<8;k++) lab[k]=-1;
    for(int j=0;j<4;j++){
        int root=e_uffind(par,4+j);
        if(lab[root]<0) lab[root]=nl++;
        c->comp[r][j]=(int8_t)lab[root];
    }
    c->ncmp[r]=(int8_t)nl;
    return 1;
}

// ss[0..NB) start states, one per box.
static HD void e_init(ECtx*c, const int *ss){
    for(int r=0;r<MAXR;r++) c->nc[r]=0;
    c->trn=0; c->nodes=0;
    for(int b=0;b<c->NB;b++){ c->mask[b].lo=0; c->mask[b].hi=0; }
#ifndef __CUDA_ARCH__
    memset(c->covcnt, 0, sizeof(c->covcnt));
    memset(c->pre, 0xFF, sizeof(c->pre));
#endif
    c->nc[0]=1; c->cols[0][0]=0;
    c->comp[0][0]=0; c->ncmp[0]=1;
    for(int b=0;b<c->NB;b++){
        c->st[b][0][0]=(int16_t)ss[b];
        mset(&c->mask[b], TBL(c->CELL[b], ss[b]));
#ifndef __CUDA_ARCH__
        int cell = TBL(c->CELL[b], ss[b]);
        c->pre[b][cell] = 0;
        if(c->holes && c->nbr[b]){
            const int8_t *nbr = c->nbr[b];
            for(int d=0;d<4;d++) c->covcnt[b][nbr[cell*4+d]]++;
        }
#endif
    }
}

static HD int e_replay(ECtx*c, const Rec*p, int Dp){
    for(int r=1;r<=Dp;r++){
        int pmin=c->cols[r-1][0];
        if(!e_place_row(c, r, p->f[r], pmin+p->s[r])) return 0;
        if(!e_flood(c, r)) return 0;
        c->fs_f[r]=p->f[r]; c->fs_s[r]=p->s[r];
    }
    return 1;
}

static HD int e_bottom_ok(ECtx*c, int j){
    for(int b=0;b<c->NB;b++){
        int s2=TBL(c->STEP[b],4*c->st[b][c->N][j]+DOWN);
        int cell=TBL(c->CELL[b],s2);
        if(mtest(c->mask[b],cell)) return 0;
        if(!meqfull(c->mask[b],cell,c->FULLM[b])) return 0;
    }
    return 1;
}

// Iterative DFS from row rstart. At r==rstop, records a Rec:
//   rstop == N+1 : solutions (rows complete; one Rec per valid bottom cap)
//   rstop <= N   : prefixes (rows 1..rstop-1 chosen; bj = -1)
static HD void e_search(ECtx*c, int rstart, int rstop, int si,
                        Rec*out, unsigned long long *outn, unsigned long long outcap){
    int cand[MAXR], mark[MAXR];
    int SR = 2*c->W+2;
    int r = rstart;
    cand[r]=0;
    for(;;){
        if(r == rstop){
            if(rstop == c->N+1){
                if(c->ncmp[c->N]==1){
                    for(int j=0;j<4;j++){
                        if(!e_bottom_ok(c,j)) continue;
                        unsigned long long idx = REC_IDX(outn);
                        if(idx < outcap){
                            Rec *o=&out[idx];
                            o->si=(int16_t)si; o->bj=(int8_t)j;
                            for(int k=1;k<=c->N;k++){ o->f[k]=c->fs_f[k]; o->s[k]=c->fs_s[k]; }
                        }
                    }
                }
            } else {
                unsigned long long idx = REC_IDX(outn);
                if(idx < outcap){
                    Rec *o=&out[idx];
                    o->si=(int16_t)si; o->bj=-1;
                    for(int k=1;k<rstop;k++){ o->f[k]=c->fs_f[k]; o->s[k]=c->fs_s[k]; }
                }
            }
            r--;
            if(r < rstart) break;
            e_unwind(c, mark[r]); c->nc[r]=0;
            continue;
        }
        int pmin=c->cols[r-1][0], pmax=c->cols[r-1][c->nc[r-1]-1];
        int descended=0;
        while(cand[r] < c->FPn*SR){
            int cd = cand[r]++;
            int f = cd/SR, t = cd%SR;
            int s = pmin - c->FPspan[f] + t;
            if(s > pmax){ cand[r] += SR-1-t; continue; }
            if(!e_place_row(c,r,f,s)) continue;
            c->nodes++;
            mark[r]=c->trn;
            if(e_flood(c,r)){
                c->fs_f[r]=(int8_t)f; c->fs_s[r]=(int8_t)(s-pmin);
                r++; cand[r]=0; descended=1; break;
            }
            e_unwind(c,mark[r]); c->nc[r]=0;
        }
        if(descended) continue;
        r--;
        if(r < rstart) break;
        e_unwind(c, mark[r]); c->nc[r]=0;
    }
}

static HD int eng_gen_footprints(int W, int8_t*FPc, int8_t*FPspan, int maxfp){
    int n=0;
    for(int c1=1;c1<=W;c1++)for(int c2=c1+1;c2<=W;c2++)for(int c3=c2+1;c3<=W;c3++){
        int m=(1<<0)|(1<<(c1&3))|(1<<(c2&3))|(1<<(c3&3));
        if(m!=0xF) continue;
        if(n>=maxfp) return -1;
        FPc[4*n+0]=0; FPc[4*n+1]=(int8_t)c1; FPc[4*n+2]=(int8_t)c2; FPc[4*n+3]=(int8_t)c3;
        FPspan[n]=(int8_t)c3;
        n++;
    }
    return n;
}

static HD void e_bind_single(ECtx*c, const int *STEP, const int *CELL, Mask FULLM, int ncells){
    c->NB = 1;
    c->holes = 0;
    c->STEP[0]=STEP; c->CELL[0]=CELL;
    c->STEP[1]=0; c->CELL[1]=0;
    c->FULLM[0]=FULLM;
    c->ncells[0]=ncells;
    c->ncells[1]=0;
#ifndef __CUDA_ARCH__
    c->nbr[0]=0; c->nbr[1]=0;
#endif
}
#endif // SP_ENGINE_H
