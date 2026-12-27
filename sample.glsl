
// sampleViewPosition() needs a projection matrix: skip it unless CAMERA_PROJECTION_MATRIX is defined
#ifndef CAMERA_PROJECTION_MATRIX
#define SCREEN2VIEWPOSITION_SKIP
#endif

#include "sample/2DCube.glsl"
#include "sample/derivative.glsl"
#include "sample/heatmap.glsl"
#include "sample/quilt.glsl" 
#include "sample/sprite.glsl"
#include "sample/3DSdf.glsl" 
#include "sample/dither.glsl"
#include "sample/hue.glsl"    
#include "sample/repeat.glsl"
#include "sample/triplanar.glsl"
#include "sample/bicubic.glsl"   
#include "sample/dof.glsl"   
#include "sample/mirror.glsl" 
#include "sample/shadow.glsl"
#include "sample/untile.glsl"
#include "sample/bracketing.glsl"
#include "sample/equirect.glsl"  
#include "sample/nearest.glsl"
#include "sample/shadowLerp.glsl"
#include "sample/viewPosition.glsl"
#include "sample/bumpMap.glsl"   
#include "sample/flow.glsl"
#include "sample/normalMap.glsl"  
#include "sample/shadowPCF.glsl" 
#include "sample/yuv.glsl"
#include "sample/clamp2edge.glsl"
#include "sample/fxaa.glsl"  
#include "sample/opticalFlow.glsl"
#include "sample/smooth.glsl"
#include "sample/zero.glsl"
#include "sample/normalFromHeightMap.glsl"

#undef SCREEN2VIEWPOSITION_SKIP
