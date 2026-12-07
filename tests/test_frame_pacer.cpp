#include "test_runner.h"
#include "app/frame_pacer.h"

using namespace xeniphs;

XN_TEST(FramePacer_DuplicateVblanks_NeverRunPipeline) {
    FramePacer p;
    XN_EXPECT(p.OnVblank(true));
    for (int i = 0; i < 5; ++i) XN_EXPECT(!p.OnVblank(false));
    XN_EXPECT(p.PipelineRuns() == 1 && p.RePresents() == 5);
}
