#pragma once
// Cursor handling while the overlay covers the screen: the real cursor stays clipped to the game's client
// area (where the game reads it), the system cursor is hidden, and its sprite is drawn into the back buffer
// at the matching point of the upscaled image. Drawn after the pipeline, so it never enters temporal history
// and moves every vblank, even when the cached output is re-presented.
#include "core/config.h"
#include "gpu/d3d12_context.h"
#include <cstdint>
#include <d3d12.h>
#include <filesystem>
#include <string>
#include <vector>
#include <windows.h>
#include <wrl/client.h>

namespace xeniphs {

inline constexpr uint32_t kMaxCursorSize = 64;

struct CursorImage {
    std::vector<uint8_t> rgba; // straight alpha, width * height * 4
    uint32_t width = 0;
    uint32_t height = 0;
    POINT hotspot{0, 0};
};

// Real cursor position (screen) inside the game client -> overlay pixel inside the content rect.
POINT MapCursorToOverlay(POINT cursor, const RECT& clientScreen, const RectU32& contentRect);

// Renders any HCURSOR (color, alpha or monochrome) to RGBA by drawing it over black and over white.
bool RasterizeCursor(HCURSOR cursor, CursorImage& out);

// Hides the system cursor through the Magnification API for as long as this process asks for it.
class SystemCursorHider {
public:
    ~SystemCursorHider() { Show(); }
    void Hide();
    void Show();

private:
    bool magInit_ = false;
    bool hidden_ = false;
};

class CursorOverlay {
public:
    bool Initialize(D3D12Context& ctx, const std::filesystem::path& shaderDir, std::string& outError);
    void Shutdown();

    // Composites `img` with its hotspot at `pos` into backBuffer, reading the background from outputTex
    // (which must hold what was copied into the back buffer). Both resources are returned to their states.
    void Record(ID3D12GraphicsCommandList* cmd, ID3D12Resource* outputTex, D3D12_RESOURCE_STATES outputState,
                ID3D12Resource* backBuffer, D3D12_RESOURCE_STATES backBufferState, uint32_t outW, uint32_t outH,
                POINT pos, const CursorImage& img);

    // Per vblank while scaling: clips the real cursor to the target's client area, hides the system cursor
    // and returns the sprite and overlay position to draw. False when nothing should be drawn.
    bool Track(HWND target, uint32_t outW, uint32_t outH, POINT& outPos, const CursorImage*& outImg);
    // Unclips and shows the system cursor again.
    void Release();

private:
    D3D12Context* ctx_ = nullptr;
    Microsoft::WRL::ComPtr<ID3D12RootSignature> rootSig_;
    Microsoft::WRL::ComPtr<ID3D12PipelineState> pso_;
    Microsoft::WRL::ComPtr<ID3D12Resource> cursorTex_; // kMaxCursorSize^2 RGBA8, NON_PIXEL_SHADER_RESOURCE
    Microsoft::WRL::ComPtr<ID3D12Resource> patchSrc_;  // background patch, COPY_DEST between uses
    Microsoft::WRL::ComPtr<ID3D12Resource> patchDst_;  // composited patch, UNORDERED_ACCESS between uses
    Microsoft::WRL::ComPtr<ID3D12Resource> upload_;
    uint8_t* uploadPtr_ = nullptr;
    std::vector<uint8_t> uploaded_; // last uploaded sprite
    uint32_t uploadedW_ = 0, uploadedH_ = 0;
    HCURSOR lastCursor_ = nullptr;
    CursorImage image_;
    SystemCursorHider hider_;
    bool clipped_ = false;
};

} // namespace xeniphs
