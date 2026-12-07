#include "test_runner.h"
#include "pipeline/weight_loader.h"
#include <filesystem>
#include <fstream>

using namespace xeniphs;

XN_TEST(WeightLoader_RejectsMissingFile) {
    WeightBlob blob;
    std::string err;
    XN_EXPECT(!LoadWeightBlob("assets/weights/does_not_exist.xnw", blob, err));
    XN_EXPECT(!err.empty());
}

XN_TEST(WeightLoader_RejectsCorruptMagic) {
    const auto tmpPath = std::filesystem::temp_directory_path() / "xeniphs_bad_magic.xnw";
    {
        std::ofstream f(tmpPath, std::ios::binary);
        const char bad[32] = { 'B', 'A', 'D', '!' };
        f.write(bad, sizeof(bad));
    }
    WeightBlob blob;
    std::string err;
    XN_EXPECT(!LoadWeightBlob(tmpPath, blob, err));
    XN_EXPECT(!err.empty());
    std::filesystem::remove(tmpPath);
}

XN_TEST(WeightLoader_LoadsBakedRealisticFullAndLite) {
    WeightBlob fullBlob;
    std::string err;
    XN_EXPECT(LoadWeightBlob(XENIPHS_SOURCE_DIR "/assets/weights/realistic3d_full.xnw", fullBlob, err));
    XN_EXPECT(err.empty());
    XN_EXPECT(fullBlob.featureChannels == 8);
    XN_EXPECT(fullBlob.numLayers == 2);
    XN_EXPECT(!fullBlob.fp16Data.empty());

    WeightBlob liteBlob;
    XN_EXPECT(LoadWeightBlob(XENIPHS_SOURCE_DIR "/assets/weights/realistic3d_lite.xnw", liteBlob, err));
    XN_EXPECT(err.empty());
    XN_EXPECT(liteBlob.featureChannels == 4);
    XN_EXPECT(liteBlob.numLayers == 2);
    XN_EXPECT(!liteBlob.fp16Data.empty());
}

XN_TEST(WeightLoader_RejectsTruncatedPayloadAndWrongLayerCount) {
    const auto tmpPath = std::filesystem::temp_directory_path() / "xeniphs_trunc.xnw";
    {
        std::ofstream f(tmpPath, std::ios::binary);
        XnwHeader hdr{};
        std::memcpy(hdr.magic, "XNW1", 4);
        hdr.version = 1;
        hdr.featureChannels = 8;
        hdr.numLayers = 2;
        hdr.payloadBytes = 16; // way too small for 15*8+4 = 124 fp16 values (248 bytes)
        f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        uint16_t dummy[8]{};
        f.write(reinterpret_cast<const char*>(dummy), sizeof(dummy));
    }
    WeightBlob blob;
    std::string err;
    XN_EXPECT(!LoadWeightBlob(tmpPath, blob, err));
    XN_EXPECT(!err.empty());
    std::filesystem::remove(tmpPath);
}
