#include "pipeline/weight_loader.h"
#include <cstring>
#include <fstream>

namespace xeniphs {

bool LoadWeightBlob(const std::filesystem::path& path, WeightBlob& outBlob, std::string& outError) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        outError = "Failed to open weight file: " + path.string();
        return false;
    }

    const std::streamsize fileSize = file.tellg();
    if (fileSize < static_cast<std::streamsize>(sizeof(XnwHeader))) {
        outError = "Weight file too small to contain XNW1 header";
        return false;
    }

    file.seekg(0, std::ios::beg);
    XnwHeader hdr{};
    if (!file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        outError = "Failed to read XNW1 header";
        return false;
    }

    if (std::memcmp(hdr.magic, "XNW1", 4) != 0) {
        outError = "Invalid XNW magic header";
        return false;
    }
    if (hdr.version != 1) {
        outError = "Unsupported XNW version";
        return false;
    }
    if (hdr.featureChannels != 4 && hdr.featureChannels != 8) {
        outError = "Unsupported featureChannels (expected 4 or 8)";
        return false;
    }
    if (hdr.numLayers != 2) {
        outError = "Unsupported numLayers (expected 2)";
        return false;
    }
    const uint32_t minElements = 15u * hdr.featureChannels + 4u;
    if (hdr.payloadBytes == 0 || (hdr.payloadBytes % 2) != 0 || (hdr.payloadBytes / 2) < minElements) {
        outError = "Invalid or truncated FP16 payload byte count";
        return false;
    }

    const std::streamsize expectedSize = static_cast<std::streamsize>(sizeof(XnwHeader)) + hdr.payloadBytes;
    if (fileSize != expectedSize) {
        outError = "Weight file size does not match header payloadBytes";
        return false;
    }

    outBlob.featureChannels = hdr.featureChannels;
    outBlob.numLayers = hdr.numLayers;
    outBlob.fp16Data.resize(hdr.payloadBytes / 2);
    if (!file.read(reinterpret_cast<char*>(outBlob.fp16Data.data()), hdr.payloadBytes)) {
        outError = "Failed to read FP16 weight payload";
        return false;
    }

    return true;
}

} // namespace xeniphs
