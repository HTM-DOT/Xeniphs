#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace xeniphs {

struct XnwHeader {
    char magic[4];            // "XNW1"
    uint32_t version;         // 1
    uint32_t featureChannels; // 8 (Full) or 4 (Lite)
    uint32_t numLayers;       // number of conv layers packed
    uint32_t payloadBytes;    // bytes of IEEE-754 float16 weights following header
    uint32_t reserved[3];
};
static_assert(sizeof(XnwHeader) == 32, "XnwHeader must be 32 bytes");

struct WeightBlob {
    uint32_t featureChannels = 0;
    uint32_t numLayers = 0;
    std::vector<uint16_t> fp16Data;
};

bool LoadWeightBlob(const std::filesystem::path& path, WeightBlob& outBlob, std::string& outError);

} // namespace xeniphs
