#include <d3d12.h>
#include <dxgi1_4.h>
#include <dxcapi.h>
#include <wrl/client.h>
#include <webgpu/webgpu_cpp.h>
#include <dawn/native/D3D12Backend.h>
#include <array>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
using Microsoft::WRL::ComPtr;
#define CK(x) do { HRESULT h_ = (x); if (FAILED(h_)) { printf("FAIL %s hr=%08lx line %d\n", #x, (unsigned long)h_, __LINE__); exit(1); } } while (0)

static ComPtr<ID3D12Device5> D;
static ComPtr<ID3D12CommandQueue> Q;
static ComPtr<ID3D12Fence> F;
static UINT64 fv = 0;

ComPtr<ID3D12Resource> buf(UINT64 n, D3D12_HEAP_TYPE t, D3D12_RESOURCE_STATES s, bool uav) {
  D3D12_HEAP_PROPERTIES h{t};
  D3D12_RESOURCE_DESC d{};
  d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER; d.Width = n; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1;
  d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  if (uav) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  ComPtr<ID3D12Resource> r;
  CK(D->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &d, s, nullptr, IID_PPV_ARGS(&r)));
  return r;
}
void idle() {
  CK(Q->Signal(F.Get(), ++fv));
  HANDLE e = CreateEventA(nullptr, 0, 0, nullptr);
  CK(F->SetEventOnCompletion(fv, e)); WaitForSingleObject(e, INFINITE); CloseHandle(e);
}

int main(int, char** v) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const UINT W = 1920, H = 1080;
  wgpu::InstanceFeatureName inf = wgpu::InstanceFeatureName::TimedWaitAny;
  wgpu::InstanceDescriptor idesc{}; idesc.requiredFeatureCount = 1; idesc.requiredFeatures = &inf;
  const char* tg[] = {"allow_unsafe_apis"}; wgpu::DawnTogglesDescriptor tgd{}; tgd.enabledToggleCount = 1; tgd.enabledToggles = tg; idesc.nextInChain = &tgd;
  auto I = wgpu::CreateInstance(&idesc);
  wgpu::RequestAdapterOptions ao{}; ao.powerPreference = wgpu::PowerPreference::HighPerformance; ao.backendType = wgpu::BackendType::D3D12;
  wgpu::Adapter ad;
  I.WaitAny(I.RequestAdapter(&ao, wgpu::CallbackMode::WaitAnyOnly, [&](wgpu::RequestAdapterStatus, wgpu::Adapter a, wgpu::StringView) { ad = a; }), UINT64_MAX);
  if (!ad) { puts("no adapter"); return 1; }
  wgpu::AdapterInfo ai; ad.GetInfo(&ai); printf("adapter: %.*s\n", (int)ai.device.length, ai.device.data);
  std::array<wgpu::FeatureName, 3> fe{wgpu::FeatureName::SharedTextureMemoryD3D12Resource, wgpu::FeatureName::SharedFenceDXGISharedHandle, wgpu::FeatureName::SharedBufferMemoryD3D12Resource};
  for (auto f : fe) printf("dawn feature 0x%x supported: %d\n", (unsigned)f, (int)(bool)ad.HasFeature(f));
  wgpu::DeviceDescriptor dd{}; dd.requiredFeatureCount = fe.size(); dd.requiredFeatures = fe.data();
  dd.SetUncapturedErrorCallback([](const wgpu::Device&, wgpu::ErrorType t, wgpu::StringView m) { printf("WGPU ERROR %d: %.*s\n", (int)t, (int)m.length, m.data); });
  wgpu::Device dev = ad.CreateDevice(&dd);
  if (!dev) { puts("no device"); return 1; }
  ComPtr<ID3D12Device> d0 = dawn::native::d3d12::GetD3D12Device(dev.Get()); CK(d0.As(&D));
  Q = dawn::native::d3d12::GetD3D12CommandQueue(dev.Get());
  D3D12_FEATURE_DATA_D3D12_OPTIONS5 o5{}; D->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &o5, sizeof o5);
  D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_6}; D->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm);
  printf("raytracing tier: %d (11 = tier 1.1, inline ray queries)  shader model: 0x%x\n", (int)o5.RaytracingTier, (int)sm.HighestShaderModel);
  CK(D->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&F)));

  // Scene from the old tooling's dump
  std::vector<std::array<float, 3>> pos;
  { std::ifstream f(v[1]); std::string l;
    while (std::getline(f, l)) if (l.size() > 2 && l[0] == 'v' && l[1] == ' ') { std::array<float, 3> p; sscanf_s(l.c_str() + 2, "%f %f %f", &p[0], &p[1], &p[2]); pos.push_back(p); } }
  float eye[3]{}, R[3][3]{};
  { std::ifstream f(v[2]); std::string l; int r = 0;
    while (std::getline(f, l)) {
      if (l.rfind("camera_world", 0) == 0) sscanf_s(l.c_str() + 12, "%f %f %f", eye, eye + 1, eye + 2);
      if (l.rfind("view", 0) == 0 && r < 3) { sscanf_s(l.c_str() + 4, "%f %f %f", &R[r][0], &R[r][1], &R[r][2]); r++; }
    } }
  printf("triangles: %zu\n", pos.size() / 3);
  void* m;
  const UINT64 vbytes = pos.size() * 12;
  auto vb = buf(vbytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
  CK(vb->Map(0, nullptr, &m)); memcpy(m, pos.data(), vbytes); vb->Unmap(0, nullptr);
  auto vbg = buf(vbytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, false);
  ComPtr<ID3D12CommandAllocator> al; CK(D->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&al)));
  ComPtr<ID3D12GraphicsCommandList4> cl; CK(D->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, al.Get(), nullptr, IID_PPV_ARGS(&cl)));
  D3D12_QUERY_HEAP_DESC qh{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 8}; ComPtr<ID3D12QueryHeap> qhp; CK(D->CreateQueryHeap(&qh, IID_PPV_ARGS(&qhp)));
  auto qrb = buf(64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, false);
  UINT64 tf; Q->GetTimestampFrequency(&tf);
  UINT64* ts; CK(qrb->Map(0, nullptr, (void**)&ts));
  auto tb = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{}; x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b}; cl->ResourceBarrier(1, &x); };
  auto ub = [&] { D3D12_RESOURCE_BARRIER x{}; x.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV; cl->ResourceBarrier(1, &x); };
  cl->CopyResource(vbg.Get(), vb.Get()); tb(vbg.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_GENERIC_READ);

  std::vector<ComPtr<ID3D12Resource>> keep;
  auto build = [&](D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in, int q) {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pi; D->GetRaytracingAccelerationStructurePrebuildInfo(&in, &pi);
    auto as = buf(pi.ResultDataMaxSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, true);
    auto sc = buf(pi.ScratchDataSizeInBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, true);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC b{}; b.Inputs = in;
    b.DestAccelerationStructureData = as->GetGPUVirtualAddress(); b.ScratchAccelerationStructureData = sc->GetGPUVirtualAddress();
    cl->EndQuery(qhp.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q); cl->BuildRaytracingAccelerationStructure(&b, 0, nullptr); ub();
    cl->EndQuery(qhp.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q + 1); keep.push_back(sc); return as; };
  D3D12_RAYTRACING_GEOMETRY_DESC g{}; g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES; g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
  g.Triangles.VertexBuffer = {vbg->GetGPUVirtualAddress(), 12}; g.Triangles.VertexCount = (UINT)pos.size(); g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS bi{}; bi.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL; bi.NumDescs = 1; bi.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; bi.pGeometryDescs = &g;
  bi.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE; auto blas = build(bi, 0);
  bi.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD; auto blas2 = build(bi, 2);
  auto ib = buf(sizeof(D3D12_RAYTRACING_INSTANCE_DESC), D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, false);
  D3D12_RAYTRACING_INSTANCE_DESC in{}; in.Transform[0][0] = in.Transform[1][1] = in.Transform[2][2] = 1; in.InstanceMask = 255; in.AccelerationStructure = blas->GetGPUVirtualAddress();
  CK(ib->Map(0, nullptr, &m)); memcpy(m, &in, sizeof in); ib->Unmap(0, nullptr);
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS ti{}; ti.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL; ti.NumDescs = 1; ti.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; ti.InstanceDescs = ib->GetGPUVirtualAddress();
  auto tlas = build(ti, 4);
  cl->ResolveQueryData(qhp.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 6, qrb.Get(), 0); CK(cl->Close());
  ID3D12CommandList* ls[] = {cl.Get()}; Q->ExecuteCommandLists(1, ls); idle();
  auto ms = [&](int i) { return (ts[i + 1] - ts[i]) * 1000.0 / tf; };
  printf("BLAS build, whole scene: fast-trace %.2f ms, fast-build %.2f ms; TLAS %.3f ms\n", ms(0), ms(2), ms(4));

  // Texture shared between raw D3D12 and Dawn
  D3D12_RESOURCE_DESC td{}; td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; td.Width = W; td.Height = H; td.DepthOrArraySize = 1; td.MipLevels = 1; td.Format = DXGI_FORMAT_R8G8B8A8_UNORM; td.SampleDesc.Count = 1;
  td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
  D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT}; ComPtr<ID3D12Resource> sh, acc;
  CK(D->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&sh)));
  td.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  CK(D->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&acc)));
  dawn::native::d3d12::SharedTextureMemoryD3D12ResourceDescriptor rd; rd.resource = sh;
  wgpu::SharedTextureMemoryDescriptor smd{}; smd.nextInChain = &rd;
  auto stm = dev.ImportSharedTextureMemory(&smd); wgpu::Texture wt = stm.CreateTexture();
  if (!wt) { puts("CreateTexture failed"); return 1; }
  printf("shared texture %ux%u imported into Dawn\n", wt.GetWidth(), wt.GetHeight());

  // Inline ray tracing pipeline
  HMODULE dx = LoadLibraryA("dxcompiler.dll"); auto cr = (DxcCreateInstanceProc)GetProcAddress(dx, "DxcCreateInstance");
  ComPtr<IDxcUtils> ut; ComPtr<IDxcCompiler3> co; CK(cr(CLSID_DxcUtils, IID_PPV_ARGS(&ut))); CK(cr(CLSID_DxcCompiler, IID_PPV_ARGS(&co)));
  std::ifstream hf(v[3]); std::stringstream ss; ss << hf.rdbuf(); std::string src = ss.str(); DxcBuffer db{src.data(), src.size(), DXC_CP_UTF8};
  LPCWSTR args[] = {L"-T", L"cs_6_5", L"-E", L"main", L"-O3"}; ComPtr<IDxcResult> re; CK(co->Compile(&db, args, 5, nullptr, IID_PPV_ARGS(&re)));
  ComPtr<IDxcBlobUtf8> er; re->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&er), nullptr); if (er && er->GetStringLength()) puts(er->GetStringPointer());
  ComPtr<IDxcBlob> ob; CK(re->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&ob), nullptr));
  struct K { float r0[4], r1[4], r2[4], e[4]; UINT w, h, f, b; float s[4]; };
  D3D12_DESCRIPTOR_RANGE rg{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0, 0, 0}; D3D12_ROOT_PARAMETER rp[4]{};
  rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rp[0].Descriptor = {0, 0}; rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV; rp[1].Descriptor = {1, 0};
  rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[2].DescriptorTable = {1, &rg}; rp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[3].Constants = {0, 0, sizeof(K) / 4};
  D3D12_ROOT_SIGNATURE_DESC rsd{4, rp}; ComPtr<ID3DBlob> rb, eb; CK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rb, &eb));
  ComPtr<ID3D12RootSignature> rs; CK(D->CreateRootSignature(0, rb->GetBufferPointer(), rb->GetBufferSize(), IID_PPV_ARGS(&rs)));
  D3D12_COMPUTE_PIPELINE_STATE_DESC ps{}; ps.pRootSignature = rs.Get(); ps.CS = {ob->GetBufferPointer(), ob->GetBufferSize()};
  ComPtr<ID3D12PipelineState> pso; CK(D->CreateComputePipelineState(&ps, IID_PPV_ARGS(&pso)));
  D3D12_DESCRIPTOR_HEAP_DESC dh{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 2, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE}; ComPtr<ID3D12DescriptorHeap> hh; CK(D->CreateDescriptorHeap(&dh, IID_PPV_ARGS(&hh)));
  auto ch = hh->GetCPUDescriptorHandleForHeapStart(); D->CreateUnorderedAccessView(sh.Get(), nullptr, nullptr, ch);
  ch.ptr += D->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV); D->CreateUnorderedAccessView(acc.Get(), nullptr, nullptr, ch);

  wgpu::Queue wq = dev.GetQueue(); const UINT row = (W * 4 + 255) & ~255u;
  wgpu::BufferDescriptor rbd{}; rbd.size = (UINT64)row * H; rbd.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead; auto rbk = dev.CreateBuffer(&rbd);
  auto begin = [&](bool init) { wgpu::SharedTextureMemoryBeginAccessDescriptor b{}; b.initialized = init; b.concurrentRead = false; b.fenceCount = 0; if (!stm.BeginAccess(wt, &b)) puts("BeginAccess FAILED"); };
  auto end = [&] { wgpu::SharedTextureMemoryEndAccessState s{}; if (!stm.EndAccess(wt, &s)) puts("EndAccess FAILED"); };
  struct Cfg { UINT b, n; };
  for (Cfg cf : {Cfg{0, 30}, Cfg{1, 30}, Cfg{2, 30}, Cfg{3, 256}}) {
    double tot = 0;
    for (UINT f = 0; f < cf.n; f++) {
      begin(f > 0); // Dawn submit A: magenta clear stands in for the raster G-buffer
      { auto e = dev.CreateCommandEncoder(); wgpu::RenderPassColorAttachment ca{}; ca.view = wt.CreateView(); ca.loadOp = wgpu::LoadOp::Clear; ca.storeOp = wgpu::StoreOp::Store; ca.clearValue = {1, 0, 1, 1};
        wgpu::RenderPassDescriptor r{}; r.colorAttachmentCount = 1; r.colorAttachments = &ca; e.BeginRenderPass(&r).End(); auto cb = e.Finish(); wq.Submit(1, &cb); }
      end();
      // Raw DXR on the same queue with no CPU wait in between
      CK(al->Reset()); CK(cl->Reset(al.Get(), pso.Get())); tb(sh.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      ID3D12DescriptorHeap* hs[] = {hh.Get()}; cl->SetDescriptorHeaps(1, hs); cl->SetComputeRootSignature(rs.Get());
      cl->SetComputeRootShaderResourceView(0, tlas->GetGPUVirtualAddress()); cl->SetComputeRootShaderResourceView(1, vbg->GetGPUVirtualAddress()); cl->SetComputeRootDescriptorTable(2, hh->GetGPUDescriptorHandleForHeapStart());
      K k{}; for (int i = 0; i < 3; i++) { k.r0[i] = R[0][i]; k.r1[i] = R[1][i]; k.r2[i] = R[2][i]; k.e[i] = eye[i]; }
      k.w = W; k.h = H; k.f = f; k.b = cf.b; k.s[0] = .45f; k.s[1] = .62f; k.s[2] = .64f; cl->SetComputeRoot32BitConstants(3, sizeof(K) / 4, &k, 0);
      cl->EndQuery(qhp.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0); cl->Dispatch(W / 8, (H + 7) / 8, 1); ub(); cl->EndQuery(qhp.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
      tb(sh.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON); cl->ResolveQueryData(qhp.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, qrb.Get(), 0); CK(cl->Close()); Q->ExecuteCommandLists(1, ls);
      begin(true); // Dawn submit B: consume the traced result
      { auto e = dev.CreateCommandEncoder(); wgpu::TexelCopyTextureInfo s{}; s.texture = wt; wgpu::TexelCopyBufferInfo t{}; t.buffer = rbk; t.layout.bytesPerRow = row; t.layout.rowsPerImage = H; wgpu::Extent3D x{W, H, 1};
        e.CopyTextureToBuffer(&s, &t, &x); auto cb = e.Finish(); wq.Submit(1, &cb); }
      end(); idle(); if (f >= 5) tot += ms(0);
    }
    printf("1080p, 1 sample/pixel, primary + sun shadow, %u indirect bounce(s): %.2f ms\n", cf.b, tot / (cf.n - 5));
  }
  bool ok = false;
  I.WaitAny(rbk.MapAsync(wgpu::MapMode::Read, 0, rbd.size, wgpu::CallbackMode::WaitAnyOnly, [&](wgpu::MapAsyncStatus s, wgpu::StringView) { ok = s == wgpu::MapAsyncStatus::Success; }), UINT64_MAX);
  if (!ok) { puts("map failed"); return 1; }
  const uint8_t* px = (const uint8_t*)rbk.GetConstMappedRange(); size_t mag = 0, yel = 0;
  std::ofstream o(v[4], std::ios::binary); o << "P6\n" << W << " " << H << "\n255\n";
  for (UINT y = 0; y < H; y++) for (UINT x = 0; x < W; x++) { auto q = px + (size_t)y * row + x * 4; if (q[0] == 255 && q[1] == 0 && q[2] == 255) mag++; if (q[0] == 255 && q[1] == 255 && q[2] == 0) yel++; o.write((const char*)q, 3); }
  printf("ordering: pixels where DXR missed Dawn's clear = %zu, pixels where Dawn missed DXR's write = %zu\n", yel, mag);
  D3D12_FEATURE_DATA_D3D12_OPTIONS5 z{}; (void)z; printf("device removed reason: %08lx\n", (unsigned long)D->GetDeviceRemovedReason());
  return 0;
}
