#include <cstdint>
#include <cmath>
extern "C" int assemble(const float* src,const int64_t* start,const int32_t *idx,int n,const int64_t *bands,
  int nb,int top,int width,float *out) {
  float sum=0;
  int bad=0;
  for(int i=0;i<n;i++){
    int row=idx[i]/width-top, col=idx[i]%width;
    const float *here=src+start[row]+201*col;
    float value=0;
    for(int j=0;j<nb;j++){
      float v=here[bands[j]];
      *out++=v;
      value+=std::abs(v);
    }
    sum+=value;bad+=(value==0);
  }
  return std::isfinite(sum)?bad:-1;
}
