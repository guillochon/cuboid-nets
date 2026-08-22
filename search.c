// Stacked-net search: DFS over strip offsets while folding onto target cuboid.
// Usage: ./search tables.txt N
// Prints one line per raw solution: o1 d2 ... dN j   (top cap col = 0)
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#define RIGHT 0
#define LEFT  1
#define DOWN  2

static int *STEP;      // 4*nstates
static int *CELL;
static int nstates, ncells, nstarts, N;
static unsigned __int128 FULL;
static long long nodes = 0, rawsols = 0;
static int offs[64];

static void emit(int j){
    rawsols++;
    for(int i=0;i<N;i++) printf("%d ", offs[i]);
    printf("%d\n", j);
}

static void dfs(int r, int lo, int row[4], unsigned __int128 mask){
    if(r==N){
        for(int j=0;j<4;j++){
            int cs = STEP[4*row[j]+DOWN];
            unsigned __int128 bit = ((unsigned __int128)1)<<CELL[cs];
            if(mask & bit) continue;
            emit(j);
        }
        return;
    }
    for(int d=-3; d<=3; d++){
        int nlo = lo+d;
        int anch = lo>nlo? lo : nlo;
        int s = STEP[4*row[anch-lo]+DOWN];
        unsigned __int128 bit = ((unsigned __int128)1)<<CELL[s];
        if(mask & bit) continue;
        nodes++;
        int nrow[4];
        nrow[anch-nlo] = s;
        unsigned __int128 m2 = mask | bit;
        int ok = 1, cur = s;
        for(int cc=anch-1; cc>=nlo; cc--){
            cur = STEP[4*cur+LEFT];
            unsigned __int128 b2 = ((unsigned __int128)1)<<CELL[cur];
            if(m2 & b2){ ok=0; break; }
            m2 |= b2; nrow[cc-nlo] = cur;
        }
        if(!ok) continue;
        cur = s;
        for(int cc=anch+1; cc<nlo+4; cc++){
            cur = STEP[4*cur+RIGHT];
            unsigned __int128 b2 = ((unsigned __int128)1)<<CELL[cur];
            if(m2 & b2){ ok=0; break; }
            m2 |= b2; nrow[cc-nlo] = cur;
        }
        if(!ok) continue;
        int hiov = (lo<nlo? lo:nlo)+3;
        for(int cc=anch; cc<=hiov; cc++){
            if(cc==anch) continue;
            if(STEP[4*row[cc-lo]+DOWN] != nrow[cc-nlo]){ ok=0; break; }
        }
        if(!ok) continue;
        offs[r] = d;
        dfs(r+1, nlo, nrow, m2);
    }
}

int main(int argc, char**argv){
    FILE *f = fopen(argv[1],"r");
    N = atoi(argv[2]);
    if(fscanf(f,"%d %d %d",&nstates,&ncells,&nstarts)!=3) return 1;
    STEP = malloc(sizeof(int)*4*nstates);
    CELL = malloc(sizeof(int)*nstates);
    int *starts = malloc(sizeof(int)*nstarts);
    for(int i=0;i<4*nstates;i++) fscanf(f,"%d",&STEP[i]);
    for(int i=0;i<nstates;i++) fscanf(f,"%d",&CELL[i]);
    for(int i=0;i<nstarts;i++) fscanf(f,"%d",&starts[i]);
    fclose(f);
    FULL = (((unsigned __int128)1)<<ncells)-1;

    int lo_s = (argc>3)? atoi(argv[3]) : 0;
    int hi_s = (argc>4)? atoi(argv[4]) : nstarts;
    for(int si=lo_s; si<hi_s && si<nstarts; si++){
        int s = starts[si];
        unsigned __int128 capbit = ((unsigned __int128)1)<<CELL[s];
        for(int o1=-3; o1<=0; o1++){
            int s0 = STEP[4*s+DOWN];
            unsigned __int128 b0 = ((unsigned __int128)1)<<CELL[s0];
            if(capbit & b0) continue;
            unsigned __int128 mask = capbit | b0;
            int row[4]; row[0-o1] = s0;
            int ok=1, cur=s0;
            for(int cc=-1; cc>=o1; cc--){
                cur = STEP[4*cur+LEFT];
                unsigned __int128 bb=((unsigned __int128)1)<<CELL[cur];
                if(mask&bb){ ok=0; break; }
                mask|=bb; row[cc-o1]=cur;
            }
            if(ok){
                cur=s0;
                for(int cc=1; cc<o1+4; cc++){
                    cur = STEP[4*cur+RIGHT];
                    unsigned __int128 bb=((unsigned __int128)1)<<CELL[cur];
                    if(mask&bb){ ok=0; break; }
                    mask|=bb; row[cc-o1]=cur;
                }
            }
            if(!ok) continue;
            offs[0]=o1;
            dfs(1, o1, row, mask);
        }
    }
    fprintf(stderr,"nodes=%lld rawsols=%lld\n", nodes, rawsols);
    return 0;
}
