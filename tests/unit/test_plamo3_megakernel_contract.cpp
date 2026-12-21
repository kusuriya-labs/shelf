#include <shelf/models/plamo3/kernels/megakernel.h>

#include <cstdio>
#include <type_traits>

int main() {
    using namespace shelf::kernel;
    static_assert(std::is_trivially_copyable_v<Plamo3Layer>);
    static_assert(std::is_trivially_copyable_v<Plamo3MegakernelArgs>);
    static_assert(sizeof(Plamo3Layer) <= 64);
    static_assert(plamo3_geometry_supported(kPlamo3Geometry08));
    static_assert(plamo3_geometry_supported(kPlamo3Geometry2b));
    static_assert(plamo3_geometry_supported(kPlamo3Geometry8b));
    static_assert(plamo3_geometry_index(kPlamo3Geometry08) == 0u);
    static_assert(plamo3_geometry_index(kPlamo3Geometry2b) == 1u);
    static_assert(plamo3_geometry_index(kPlamo3Geometry8b) == 2u);
    static_assert(plamo3_megakernel_accum_floats(kPlamo3Geometry08) == 32u * 6144u);
    static_assert(plamo3_megakernel_accum_floats(kPlamo3Geometry2b) == 65536u);
    static_assert(plamo3_megakernel_accum_floats(kPlamo3Geometry8b) == 32u * 16384u);
    static_assert(kPlamo3MaxLayers == 32u);
    static_assert(kPlamo3MaxVisible == 2048u);
    const Plamo3Geometry unsupported{1536u, 2048u, 256u, 6144u};
    if (plamo3_geometry_supported(unsupported) ||
        plamo3_geometry_index(unsupported) != UINT32_MAX ||
        plamo3_megakernel_workspace_bytes(unsupported) != 0u ||
        plamo3_megakernel_accum_floats(unsupported) != 0u)
        return 1;
    if (plamo3_megakernel_workspace_bytes(kPlamo3Geometry08) != kPlamo3MegakernelWorkspaceBytes08 ||
        plamo3_megakernel_workspace_bytes(kPlamo3Geometry2b) != kPlamo3MegakernelWorkspaceBytes2b ||
        plamo3_megakernel_workspace_bytes(kPlamo3Geometry8b) != kPlamo3MegakernelWorkspaceBytes8b)
        return 1;
    Plamo3MegakernelArgs args{};
    if (args.geometry != kPlamo3Geometry2b || args.flags != 0u ||
        args.workspace_bytes != 0u)
        return 1;
    Plamo3Layer layer{};
    if (layer.bf16 || layer.grouped_qkv || layer.grouped_mlp)
        return 1;
    std::puts("PLaMo-3 megakernel geometry and workspace contracts verified");
    return 0;
}
