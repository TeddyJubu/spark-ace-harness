// Frozen 1.7B head: no ONNX, Python, BLAS, or model-engine dependency.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using V = std::vector<float>;
static thread_local std::string error;
static const char* labels[] = {"person","organization","contact","address","identifier","account","secret","amount","ratio","date"};
static void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
struct Span { int start, end, label; float score; };

static V norm(const V& x, int n, int d) {
    V y(x.size());
    for (int i=0;i<n;++i) {
        double mean=0, var=0;
        for (int j=0;j<d;++j) mean+=x[i*d+j];
        mean/=d;
        for (int j=0;j<d;++j) { double v=x[i*d+j]-mean; var+=v*v; }
        double scale=1/std::sqrt(var/d+1e-5);
        for (int j=0;j<d;++j) y[i*d+j]=float((x[i*d+j]-mean)*scale);
    }
    return y;
}

static V linear(const V& x,int n,int in,int out,const float* w,const float* b) {
    V y(size_t(n)*out);
    for (int i=0;i<n;++i) for (int j=0;j<out;++j) {
        double sum=0;
        for (int k=0;k<in;++k) sum+=double(x[i*in+k])*w[j*in+k];
        y[i*out+j]=float(sum)+b[j];
    }
    return y;
}

static float sigmoid(float x) { return 1.0f/(1.0f+std::exp(-x)); }
static void gru_direction(const V& x,int n,const float* wi,const float* wh,const float* bi,const float* bh,bool reverse,V& out) {
    V input=linear(x,n,256,384,wi,bi), previous(128,0);
    for (int step=0;step<n;++step) {
        int t=reverse?n-1-step:step;
        V recurrent=linear(previous,1,128,384,wh,bh), next(128);
        for (int j=0;j<128;++j) {
            float r=sigmoid(input[t*384+j]+recurrent[j]);
            float z=sigmoid(input[t*384+128+j]+recurrent[128+j]);
            float candidate=std::tanh(input[t*384+256+j]+r*recurrent[256+j]);
            next[j]=(1.0f-z)*candidate+z*previous[j];
            out[t*256+(reverse?128:0)+j]=next[j];
        }
        previous=std::move(next);
    }
}

static V rope(const V& shared,int n,int parity) {
    V out(size_t(n)*64);
    for (int t=0;t<n;++t) for (int k=0;k<32;++k) {
        float exponent=float(float(-std::log(10000.0))*float(2*k))/64.0f;
        float angle=float(t)*std::exp(exponent), c=std::cos(angle), s=std::sin(angle);
        float a=shared[t*128+4*k+parity], b=shared[t*128+4*k+2+parity];
        out[t*64+2*k]=a*c-b*s; out[t*64+2*k+1]=a*s+b*c;
    }
    return out;
}

struct Head {
    V weights;
    std::array<V,8> stages;
    std::array<const float*,14> p;
    int n=0;
    explicit Head(const float* data,int count):weights(data,data+count) {
        require(count==857492,"Wrong head parameter count");
        const int sizes[]={384,384,384,384,384*128,384*128,384*256,384*256,256,256*2052,128,128*256,20,20*128};
        int offset=0;for (int k=0;k<14;++k) {p[k]=weights.data()+offset;offset+=sizes[k];}
    }
    void forward(const float* data,int length) {
        require(length>=0 && length<=4000,"Character count outside 0..4000");n=length;
        V x(data,data+size_t(n)*2052);
        for(float f:x) require(std::isfinite(f),"Nonfinite features");
        stages[0]=norm(x,n,2052);
        stages[1]=linear(stages[0],n,2052,256,p[9],p[8]);
        for(float& f:stages[1]) f=float(.5*double(f)*(1.0+std::erf(double(f)/std::sqrt(2.0))));
        stages[2]=V(size_t(n)*256);
        gru_direction(stages[1],n,p[6],p[4],p[2],p[0],false,stages[2]);
        gru_direction(stages[1],n,p[7],p[5],p[3],p[1],true,stages[2]);
        stages[3]=norm(stages[2],n,256);
        stages[4]=linear(stages[3],n,256,128,p[11],p[10]);
        stages[5]=rope(stages[4],n,0);stages[6]=rope(stages[4],n,1);
        V bias=linear(stages[4],n,128,20,p[13],p[12]);stages[7]=V(size_t(n)*20);
        for(int t=0;t<n;++t) for(int k=0;k<20;++k) stages[7][k*n+t]=bias[t*20+k]/2.0f;
    }
    float common(int i,int j) const {
        double sum=0;for(int k=0;k<64;++k) sum+=double(stages[5][i*64+k])*stages[6][j*64+k];
        return float(sum)/8.0f;
    }
    float score(float shared,int k,int i,int j) const {return (shared+stages[7][(2*k)*n+i])+stages[7][(2*k+1)*n+j];}
};

static std::vector<Span> greedy(std::vector<Span>& items,int n) {
    std::sort(items.begin(),items.end(),[](const Span& a,const Span& b) {
        if(a.score!=b.score)return a.score>b.score;
        if(a.start!=b.start)return a.start<b.start;
        if(a.end!=b.end)return a.end<b.end;
        return std::strcmp(labels[a.label],labels[b.label])<0;
    });
    std::vector<uint8_t> used(n,0);std::vector<Span> output;
    for(const auto& s:items) {
        bool overlap=false;for(int i=s.start;i<s.end;++i) if(used[i]) {overlap=true;break;}
        if(overlap)continue;
        output.push_back(s);for(int i=s.start;i<s.end;++i)used[i]=1;
    }
    std::sort(output.begin(),output.end(),[](const Span& a,const Span& b) {
        if(a.start!=b.start)return a.start<b.start;
        if(a.end!=b.end)return a.end<b.end;
        return std::strcmp(labels[a.label],labels[b.label])<0;
    });
    return output;
}

static float bf16(float value) {
    uint32_t bits;std::memcpy(&bits,&value,4);
    bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000;
    std::memcpy(&value,&bits,4);return value;
}

API const char* sh_error() {return error.c_str();}
API void* sh_create(const float* weights,int count) {
    try {require(weights && count==857492,"Invalid frozen weights");return new Head(weights,count);}
    catch(const std::exception& e) {error=e.what();return nullptr;}
}
API void sh_free(void* h) {delete static_cast<Head*>(h);}
API int sh_forward(void* h,const float* features,int n) {
    try {require(h && features,"Null input");static_cast<Head*>(h)->forward(features,n);return 0;}
    catch(const std::exception& e) {error=e.what();return -1;}
}
API int sh_stage(void* h,int stage,float* output,int capacity) {
    try {
        require(h && output && stage>=0 && stage<=8,"Invalid stage");auto& v=*static_cast<Head*>(h);
        if(stage<8) {require(capacity==int(v.stages[stage].size()),"Wrong stage capacity");std::copy(v.stages[stage].begin(),v.stages[stage].end(),output);}
        else {
            require(v.n<=512 && capacity==10*v.n*v.n,"Dense debug logits limited to 512 characters");
            for(int i=0;i<v.n;++i)for(int j=0;j<v.n;++j) {
                float s=v.common(i,j);for(int k=0;k<10;++k)output[(k*v.n+i)*v.n+j]=v.score(s,k,i,j);
            }
        }
        return capacity;
    } catch(const std::exception& e) {error=e.what();return -1;}
}
API int sh_predict(void* h,float threshold,Span* output,int capacity) {
    try {
        require(h && output && std::isfinite(threshold),"Invalid prediction arguments");auto& v=*static_cast<Head*>(h);
        require(capacity>=v.n,"Span output capacity too small");std::vector<Span> candidates;
        for(int i=0;i<v.n;++i)for(int j=i;j<std::min(v.n,i+315);++j) {
            float shared=v.common(i,j);
            for(int k=0;k<10;++k) {float s=v.score(shared,k,i,j);require(std::isfinite(s),"Nonfinite score");if(s>threshold)candidates.push_back({i,j+1,k,s});}
        }
        auto spans=greedy(candidates,v.n);std::copy(spans.begin(),spans.end(),output);return int(spans.size());
    } catch(const std::exception& e) {error=e.what();return -1;}
}
API int sh_decode(const float* logits,int n,float threshold,Span* output,int capacity) {
    try {
        require(logits && output && n>=0 && n<=512 && capacity>=n && std::isfinite(threshold),"Invalid dense decoder arguments");
        std::vector<Span> candidates;
        for(int k=0;k<10;++k)for(int i=0;i<n;++i)for(int j=i;j<std::min(n,i+315);++j) {
            float s=logits[(k*n+i)*n+j];require(std::isfinite(s),"Nonfinite logits");if(s>threshold)candidates.push_back({i,j+1,k,s});
        }
        auto spans=greedy(candidates,n);std::copy(spans.begin(),spans.end(),output);return int(spans.size());
    } catch(const std::exception& e) {error=e.what();return -1;}
}
API int sh_pool(const float* hidden,int tokens,const int* ti,const int* ci,const float* relative,int pairs,int n,float* output) {
    try {
        require(hidden && ti && ci && relative && output && n>0 && n<=4000 && tokens>0 && pairs>=n,"Invalid pooling arguments");
        std::fill(output,output+size_t(n)*2052,0.0f);std::vector<int> hits(n,0);
        for(int p=0;p<pairs;++p) {
            int t=ti[p],c=ci[p];require(t>=0 && t<tokens && c>=0 && c<n,"Invalid pooling index");++hits[c];
            for(int j=0;j<2048;++j)output[c*2052+j]+=hidden[t*2048+j];
            for(int j=0;j<4;++j)output[c*2052+2048+j]+=relative[p*4+j];
        }
        for(int c=0;c<n;++c) {
            require(hits[c]>0,"Uncovered character");
            for(int j=0;j<2052;++j)output[c*2052+j]=bf16(output[c*2052+j]/float(hits[c]));
        }
        return 0;
    } catch(const std::exception& e) {error=e.what();return -1;}
}
