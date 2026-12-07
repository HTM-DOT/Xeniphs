#pragma once
#include <cstdint>

namespace xeniphs {

// Decides, once per vblank, whether to run the upscale pipeline. Without a new captured frame the
// cached output is re-presented and nothing is dispatched (re-running the temporal EMA on an
// identical frame would skew its weights).
class FramePacer {
public:
    bool OnVblank(bool hasNewFrame) {
        if (hasNewFrame) {
            ++pipelineRuns_;
        } else {
            ++rePresents_;
        }
        return hasNewFrame;
    }
    uint64_t PipelineRuns() const { return pipelineRuns_; }
    uint64_t RePresents() const { return rePresents_; }

private:
    uint64_t pipelineRuns_ = 0;
    uint64_t rePresents_ = 0;
};

} // namespace xeniphs
