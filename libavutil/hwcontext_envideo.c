/*
 * Copyright (c) 2025 averne <averne381@gmail.com>
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

#include <envideo/envideo.h>
#include <envideo/classes/nvmisc.h>
#include <envideo/classes/clb0b6.h>
#include <envideo/classes/vic_drv.h>

#include "avstring.h"
#include "dict.h"
#include "imgutils.h"
#include "mem.h"
#include "pixdesc.h"
#include "thread.h"
#include "hwcontext.h"
#include "hwcontext_drm.h"
#include "hwcontext_internal.h"

#include "hwcontext_envideo.h"

#include "intmath.h"

#include <errno.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/stat.h>

#define ENVIDEO_MAX_IMPORTS 32

/* From drm_fourcc.h, so that mapping to DRM PRIME needs no libdrm */
#define ENVIDEO_FOURCC(a, b, c, d) ((uint32_t)(a) | ((uint32_t)(b) << 8) | \
                                    ((uint32_t)(c) << 16) | ((uint32_t)(d) << 24))
#define ENVIDEO_DRM_MOD_LINEAR 0ULL
#define ENVIDEO_DRM_MOD_INVALID 0x00ffffffffffffffULL
/*
 * DRM_FORMAT_MOD_NVIDIA_BLOCK_LINEAR_2D(0, 0, 0, 0xfe, v): blocks of 2^v GOBs, Tegra
 * sector layout, generic 16Bx2 page kind (0xfe), no compression. The same layout as the
 * legacy DRM_FORMAT_MOD_NVIDIA_16BX2_BLOCK(v), but spelled the way GPU drivers (Mesa's
 * nouveau) import dma-bufs. Tegra's display driver needs to accept this spelling as an
 * alias of the legacy one (tegra_fb_get_tiling(); a kernel patch where it doesn't yet).
 */
#define ENVIDEO_DRM_MOD_NVIDIA_16BX2_BLOCK(v) ((0x03ULL << 56) | 0x10 | ((v) & 0xf) | (0xfeULL << 12))

/* How frames are transferred to and from system memory */
enum EnvideoTransfer {
    ENVIDEO_TRANSFER_AUTO = 0, /* copy engine, else VIC, else CPU */
    ENVIDEO_TRANSFER_COPY,     /* GPU copy engine (needs nvgpu) */
    ENVIDEO_TRANSFER_VIC,      /* VIC to a pitch-linear staging buffer, then the CPU */
    ENVIDEO_TRANSFER_CPU,      /* CPU only, block-linear conversion included */
};

typedef struct EnvideoDevicePriv {
    /* The public AVEnvideoDeviceContext */
    AVEnvideoDeviceContext p;

    enum EnvideoTransfer transfer;

    EnvideoChannel *copy_channel;

    AVEnvideoJobPool copy_pool;

    /* VIC transfers (no copy engine): jobs, and a pitch-linear staging buffer */
    EnvideoChannel *vic_channel;
    AVEnvideoJobPool vic_pool;
    AVMutex staging_lock;
    EnvideoMap *staging;
    size_t staging_size;

    /*
     * dma-bufs imported as VIC output surfaces (transfers to DRM PRIME frames), by the
     * dma-buf's inode: callers such as Codec2 cycle through a small set of buffers.
     * Guarded by staging_lock; the oldest entry goes when the cache is full.
     */
    struct {
        dev_t dev;
        ino_t ino;
        EnvideoMap *map;
    } imports[ENVIDEO_MAX_IMPORTS];
    int next_import;

    /* Pitch alignment VIC is given pitch-linear dma-buf sources with (uploads) */
    int vic_read_align;

    /* VIC's filter struct, all zero (no filtering): created with the first VIC job */
    EnvideoMap *vic_filter;
} EnvideoDevicePriv;

#define VIC_SETUP_OFF  0
#define VIC_FILTER_SIZE 0x4000 /* as libdrm's VIC 4.0 test */
#define VIC_CMDBUF_OFF FFALIGN(sizeof(VicConfigStruct), ENVIDEO_MAP_ALIGN)
#define VIC_CMDBUF_MAX 0x1000
#define VIC_MAP_SIZE   FFALIGN(VIC_CMDBUF_OFF + VIC_CMDBUF_MAX, 0x1000)

static const enum AVPixelFormat supported_sw_formats[] = {
    AV_PIX_FMT_GRAY8,
    AV_PIX_FMT_GRAY10LE,
    AV_PIX_FMT_GRAY12LE,
    AV_PIX_FMT_NV12,
    AV_PIX_FMT_P010,
    AV_PIX_FMT_P012,
    AV_PIX_FMT_NV16,
    AV_PIX_FMT_P210LE,
    AV_PIX_FMT_P212LE,
    AV_PIX_FMT_YUV440P,
    AV_PIX_FMT_YUV422P,
    AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV444P10LE,
    AV_PIX_FMT_YUV444P12LE,
    AV_PIX_FMT_YUV420P,
};

static void envideo_dev_uninit(AVHWDeviceContext *ctx) {
    EnvideoDevicePriv       *priv = ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;

    av_log(ctx, AV_LOG_DEBUG, "Deinitializing envideo device\n");

    /* Safe to call more than once (failed init, then the context being freed) */
    if (priv->copy_channel) {
        av_envideo_job_pool_uninit(&priv->copy_pool);
        envideo_channel_destroy(priv->copy_channel);
        priv->copy_channel = NULL;
    }

    if (priv->vic_channel) {
        int i;
        av_envideo_job_pool_uninit(&priv->vic_pool);
        for (i = 0; i < ENVIDEO_MAX_IMPORTS; ++i) {
            envideo_map_destroy(priv->imports[i].map);
            priv->imports[i].map = NULL;
        }
        envideo_map_destroy(priv->staging);
        envideo_map_destroy(priv->vic_filter);
        priv->vic_filter = NULL;
        envideo_channel_destroy(priv->vic_channel);
        ff_mutex_destroy(&priv->staging_lock);
        priv->staging      = NULL;
        priv->staging_size = 0;
        priv->vic_channel  = NULL;
    }

    envideo_device_destroy(hwctx->device);
    hwctx->device = NULL;
}

static int envideo_dev_init(AVHWDeviceContext *ctx) {
    EnvideoDevicePriv       *priv = ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;

    int err;

    av_log(ctx, AV_LOG_DEBUG, "Initializing envideo device\n");

    /*
     * Frame transfers use the GPU copy engine when there is one. Without it
     * (e.g. Tegra on mainline Linux, where the multimedia engines are driven
     * through tegra-drm and the GPU by nouveau), VIC converts frames to or from
     * a pitch-linear staging buffer that the CPU copies, or the CPU does
     * everything.
     */
    if (priv->transfer == ENVIDEO_TRANSFER_AUTO || priv->transfer == ENVIDEO_TRANSFER_COPY) {
        err = envideo_channel_create(hwctx->device, &priv->copy_channel, EnvideoEngine_Copy);
        if (err) {
            priv->copy_channel = NULL;
            if (priv->transfer == ENVIDEO_TRANSFER_COPY) {
                av_log(ctx, AV_LOG_ERROR, "No copy engine (%#x)\n", err);
                return AVERROR(ENOSYS);
            }
        }
    }

    if (priv->copy_channel) {
#define COPY_CMDBUF_SIZE 0x1000
        err = av_envideo_job_pool_init(&priv->copy_pool, hwctx->device, priv->copy_channel,
                                       COPY_CMDBUF_SIZE, ENVIDEO_MAP_ALIGN,
                                       EnvideoMap_CpuWriteCombine | EnvideoMap_GpuUncacheable |
                                       EnvideoMap_LocationHost    | EnvideoMap_UsageCmdbuf,
                                       0, COPY_CMDBUF_SIZE);
        if (err < 0)
            goto fail;

        av_log(ctx, AV_LOG_VERBOSE, "Transferring frames with the copy engine\n");
        return 0;
    }

    if (priv->transfer != ENVIDEO_TRANSFER_CPU) {
        err = envideo_channel_create(hwctx->device, &priv->vic_channel, EnvideoEngine_Vic);
        if (err) {
            priv->vic_channel = NULL;
            if (priv->transfer == ENVIDEO_TRANSFER_VIC) {
                av_log(ctx, AV_LOG_ERROR, "No VIC (%#x)\n", err);
                return AVERROR(ENOSYS);
            }
        }
    }

    if (priv->vic_channel) {
        ff_mutex_init(&priv->staging_lock, NULL);

        err = av_envideo_job_pool_init(&priv->vic_pool, hwctx->device, priv->vic_channel,
                                       VIC_MAP_SIZE, ENVIDEO_MAP_ALIGN,
                                       EnvideoMap_CpuWriteCombine | EnvideoMap_GpuUncacheable |
                                       EnvideoMap_LocationDevice  | EnvideoMap_UsageCmdbuf,
                                       VIC_CMDBUF_OFF, VIC_CMDBUF_MAX);
        if (err < 0)
            goto fail;

        av_log(ctx, AV_LOG_VERBOSE, "Transferring frames with VIC (NV12) and the CPU\n");
        return 0;
    }

    av_log(ctx, AV_LOG_VERBOSE, "Transferring frames with the CPU\n");
    return 0;

fail:
    envideo_dev_uninit(ctx);
    return err;
}

static int envideo_dev_create(AVHWDeviceContext *ctx, const char *device,
                                 AVDictionary *opts, int flags)
{
    EnvideoDevicePriv       *priv = ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;
    AVDictionaryEntry *e;

    av_log(ctx, AV_LOG_DEBUG, "Creating envideo device\n");

    /* transfer=auto|copy|vic|cpu, e.g. -init_hw_device envideo=ev:,transfer=cpu */
    e = av_dict_get(opts, "transfer", NULL, 0);
    if (e) {
        if      (!av_strcasecmp(e->value, "auto")) priv->transfer = ENVIDEO_TRANSFER_AUTO;
        else if (!av_strcasecmp(e->value, "copy")) priv->transfer = ENVIDEO_TRANSFER_COPY;
        else if (!av_strcasecmp(e->value, "vic"))  priv->transfer = ENVIDEO_TRANSFER_VIC;
        else if (!av_strcasecmp(e->value, "cpu"))  priv->transfer = ENVIDEO_TRANSFER_CPU;
        else {
            av_log(ctx, AV_LOG_ERROR, "Unknown transfer method '%s' (auto, copy, vic, cpu)\n", e->value);
            return AVERROR(EINVAL);
        }
    }

    /*
     * vic_read_align=N: the pitch alignment uploads from DRM PRIME frames ask of the
     * source dma-buf. 256 as for VIC writes; whether VIC reads take less is for the
     * hardware to show (plane addresses stay 256-byte aligned either way).
     */
    priv->vic_read_align = 256;
    e = av_dict_get(opts, "vic_read_align", NULL, 0);
    if (e) {
        int align = atoi(e->value);
        if (align < 16 || align > 4096 || (align & (align - 1))) {
            av_log(ctx, AV_LOG_ERROR, "Invalid vic_read_align '%s' (a power of two, 16 to 4096)\n", e->value);
            return AVERROR(EINVAL);
        }
        priv->vic_read_align = align;
    }

    return envideo_device_create(&hwctx->device);
}

static int envideo_frames_get_constraints(AVHWDeviceContext *ctx, const void *hwconfig,
                                          AVHWFramesConstraints *constraints)
{
    av_log(ctx, AV_LOG_DEBUG, "Getting frame constraints for envideo device\n");

    constraints->valid_sw_formats = av_malloc_array(FF_ARRAY_ELEMS(supported_sw_formats) + 1,
                                                    sizeof(*constraints->valid_sw_formats));
    if (!constraints->valid_sw_formats)
        return AVERROR(ENOMEM);

    for (int i = 0; i < FF_ARRAY_ELEMS(supported_sw_formats); ++i)
        constraints->valid_sw_formats[i] = supported_sw_formats[i];
    constraints->valid_sw_formats[FF_ARRAY_ELEMS(supported_sw_formats)] = AV_PIX_FMT_NONE;

    constraints->valid_hw_formats = av_malloc_array(2, sizeof(*constraints->valid_hw_formats));
    if (!constraints->valid_hw_formats)
        return AVERROR(ENOMEM);

    constraints->valid_hw_formats[0] = AV_PIX_FMT_ENVIDEO;
    constraints->valid_hw_formats[1] = AV_PIX_FMT_NONE;

    return 0;
}

static void envideo_frame_free(void *opaque, uint8_t *data) {
    AVHWFramesContext        *ctx = opaque;
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;
    AVEnvideoFrame         *frame = (AVEnvideoFrame *)data;

    if (!frame)
        return;

    envideo_fence_wait(hwctx->device, frame->fence, UINT64_MAX);

    envideo_map_destroy(frame->map);

    av_freep(&frame);
}

static AVBufferRef *envideo_pool_alloc(void *opaque, size_t size) {
    AVHWFramesContext        *ctx = opaque;
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;

    AVBufferRef   *buffer = NULL;
    AVEnvideoFrame *frame = NULL;
    int err;

    av_log(ctx, AV_LOG_DEBUG, "Creating surface from envideo device\n");

    frame = av_mallocz(sizeof(*frame));
    if (!frame)
        goto fail;

    /* Without a copy engine, frames are transferred by the CPU and need a CPU mapping */
    err = envideo_map_create(hwctx->device, &frame->map, size, ENVIDEO_MAP_ALIGN,
                             (priv->copy_channel ? EnvideoMap_CpuUnmapped : EnvideoMap_CpuWriteCombine) |
                             EnvideoMap_GpuCacheable   |
                             EnvideoMap_LocationDevice | EnvideoMap_UsageFramebuffer);
    if (err < 0)
        goto fail;

    buffer = av_buffer_create((uint8_t *)frame, sizeof(*frame), envideo_frame_free, ctx, 0);
    if (!buffer)
        goto fail;

    return buffer;

fail:
    av_log(ctx, AV_LOG_ERROR, "Failed to create buffer\n");
    envideo_frame_free(opaque, (uint8_t *)frame);
    return NULL;
}

static int envideo_frames_init(AVHWFramesContext *ctx) {
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(ctx->sw_format);

    uint32_t width_aligned, height_aligned, size;
    int bpp;

    av_log(ctx, AV_LOG_DEBUG, "Initializing frame pool for the envideo device\n");

    if (!ctx->pool) {
        bpp = desc->comp[0].step;
        width_aligned  = FFALIGN(ctx->width,  ENVIDEO_WIDTH_ALIGN (bpp));
        height_aligned = FFALIGN(ctx->height, ENVIDEO_HEIGHT_ALIGN(bpp));

        size = av_image_get_buffer_size(ctx->sw_format, width_aligned, height_aligned,
                                        ENVIDEO_WIDTH_ALIGN(bpp));

        ffhwframesctx(ctx)->pool_internal = av_buffer_pool_init2(size, ctx, envideo_pool_alloc, NULL);
        if (!ffhwframesctx(ctx)->pool_internal)
            return AVERROR(ENOMEM);
    }

    return 0;
}

static void envideo_frames_uninit(AVHWFramesContext *ctx) {
    av_log(ctx, AV_LOG_DEBUG, "Deinitializing frame pool for the envideo device\n");
}

static int envideo_get_buffer(AVHWFramesContext *ctx, AVFrame *frame) {
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(ctx->sw_format);

    AVEnvideoFrame *f;
    uint8_t *addr;
    uint32_t width_aligned, height_aligned;
    int bpp, err;

    av_log(ctx, AV_LOG_DEBUG, "Getting frame buffer for envideo device\n");

    frame->buf[0] = av_buffer_pool_get(ctx->pool);
    if (!frame->buf[0])
        return AVERROR(ENOMEM);

    f = (AVEnvideoFrame *)frame->buf[0]->data;
    f->fence      = 0;
    f->is_pitch   = false;
    f->gob_height = 2; /* We always use a gob height of 2, meaning the block height is 16 bytes (the height of a macroblock) */

    bpp = desc->comp[0].step;
    width_aligned  = FFALIGN(ctx->width,  ENVIDEO_WIDTH_ALIGN (bpp));
    height_aligned = FFALIGN(ctx->height, ENVIDEO_HEIGHT_ALIGN(bpp));

    /*
     * Only the plane offsets (data[i] - data[0]) are used. Without a GPU address
     * space (tegra-drm, where engines get their addresses when a map is pinned to
     * a channel), the map has no GPU address: use the CPU one as the base.
     */
    addr = (uint8_t *)(uintptr_t)envideo_map_get_gpu_addr(f->map);
    if (!addr)
        addr = envideo_map_get_cpu_addr(f->map);
    err = av_image_fill_arrays(frame->data, frame->linesize, addr,
                               ctx->sw_format, width_aligned, height_aligned,
                               ENVIDEO_WIDTH_ALIGN(bpp));
    if (err < 0)
        return err;

    frame->format = AV_PIX_FMT_ENVIDEO;
    frame->width  = ctx->width;
    frame->height = ctx->height;

    return 0;
}

static int envideo_transfer_get_formats(AVHWFramesContext *ctx,
                                        enum AVHWFrameTransferDirection dir,
                                        enum AVPixelFormat **formats)
{
    enum AVPixelFormat *fmts;

    av_log(ctx, AV_LOG_DEBUG, "Getting transfer formats for envideo device\n");

    fmts = av_malloc_array(2, sizeof(**formats));
    if (!fmts)
        return AVERROR(ENOMEM);

    fmts[0] = ctx->sw_format;
    fmts[1] = AV_PIX_FMT_NONE;

    *formats = fmts;
    return 0;
}

/*
 * Offset of the 16-byte segment s (0-3) of row r (0-7) inside a GOB: 64x8 bytes,
 * laid out as two 32-byte halves of 256 bytes each, themselves made of 2-row pairs
 * of 64 bytes with the two 16-byte columns of a half side by side.
 */
static inline unsigned envideo_gob_offset(unsigned s, unsigned r) {
    return (s >> 1) * 256 + (r >> 1) * 64 + (s & 1) * 32 + (r & 1) * 16;
}

/*
 * Copies a plane between a block-linear surface (blocks of gob_height GOBs stacked
 * vertically, laid out left to right then top to bottom) and a pitch-linear buffer.
 * width is in bytes. Each GOB is read or written whole, as frames are mapped
 * write-combined: sequential 512-byte accesses are much faster than scattered ones.
 */
static void envideo_copy_plane_tiled(uint8_t *tiled, int tiled_pitch,
                                     uint8_t *linear, ptrdiff_t linear_pitch,
                                     int width, int height, int gob_height, bool from)
{
    const int block_rows = 8   * gob_height;
    const int block_size = 512 * gob_height;
    const int gobs_x     = tiled_pitch / 64;
    uint8_t gob[512];
    int x0, y0, r, s, rows, cols, n;

    for (y0 = 0; y0 < height; y0 += 8) {
        uint8_t *gob_row = tiled + (size_t)(y0 / block_rows) * gobs_x * block_size +
                           (y0 % block_rows) / 8 * 512;
        rows = FFMIN(8, height - y0);

        for (x0 = 0; x0 < width; x0 += 64) {
            uint8_t *t = gob_row + (size_t)(x0 / 64) * block_size;
            cols = FFMIN(64, width - x0);

            if (from)
                memcpy(gob, t, sizeof(gob));
            else if (rows < 8 || cols < 64)
                memset(gob, 0, sizeof(gob));

            for (r = 0; r < rows; ++r) {
                uint8_t *l = linear + (y0 + r) * linear_pitch + x0;
                for (s = 0; s * 16 < cols; ++s) {
                    n = FFMIN(16, cols - s * 16);
                    if (from)
                        memcpy(l + s * 16, gob + envideo_gob_offset(s, r), n);
                    else
                        memcpy(gob + envideo_gob_offset(s, r), l + s * 16, n);
                }
            }

            if (!from)
                memcpy(t, gob, sizeof(gob));
        }
    }
}

/* Frame transfers on the CPU, for devices without a copy engine */
static int envideo_transfer_data_cpu(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src) {
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(ctx->sw_format);

    bool from = !dst->hw_frames_ctx;
    const AVFrame *swframe = from ? dst : src, *hwframe = from ? src : dst;
    AVEnvideoFrame *evframe = (AVEnvideoFrame *)hwframe->buf[0]->data;
    int width  = FFMIN(dst->width,  src->width);
    int height = FFMIN(dst->height, src->height);
    uint8_t *base;
    int i, w, h, err;

    if (swframe->hw_frames_ctx || swframe->format != ctx->sw_format)
        return AVERROR(ENOSYS);

    base = envideo_map_get_cpu_addr(evframe->map);
    if (!base)
        return AVERROR(ENOSYS);

    /* Wait until the engines are done with the frame */
    err = envideo_fence_wait(hwctx->device, evframe->fence, UINT64_MAX);
    if (err) {
        av_log(ctx, AV_LOG_ERROR, "Failed to wait for the frame (%#x)\n", err);
        return AVERROR_EXTERNAL;
    }

    for (i = 0; i < av_pix_fmt_count_planes(ctx->sw_format); ++i) {
        uint8_t *plane  = base + (hwframe->data[i] - hwframe->data[0]);
        uint8_t *linear = swframe->data[i];
        int      pitch  = hwframe->linesize[i];

        w = av_image_get_linesize(ctx->sw_format, width, i);
        h = (i == 1 || i == 2) ? AV_CEIL_RSHIFT(height, desc->log2_chroma_h) : height;
        if (w < 0)
            return w;

        if (evframe->is_pitch) {
            if (from)
                av_image_copy_plane(linear, swframe->linesize[i], plane, pitch, w, h);
            else
                av_image_copy_plane(plane, pitch, linear, swframe->linesize[i], w, h);
        } else {
            if (pitch % 64 || !evframe->gob_height)
                return AVERROR(EINVAL);
            envideo_copy_plane_tiled(plane, pitch, linear, swframe->linesize[i],
                                     w, h, evframe->gob_height, from);
        }
    }

    return 0;
}

/* VIC surface geometry of one side of a transfer */
typedef struct EnvideoVicSurface {
    bool tiled;
    int  pitch;        /* bytes per luma row */
    int  rows;         /* allocated luma rows */
    /*
     * 8-bit 4:2:0 layout, NVB0B6_T_*: 0 is NV12 (Y8___U8V8_N420). Three-plane
     * layouts (Y8___U8___V8_N420) have a U and a V plane with chroma_pitch each.
     */
    int  format;
    int  chroma_pitch; /* bytes per chroma row, 0: the luma pitch */
} EnvideoVicSurface;

static int envideo_vic_format(const EnvideoVicSurface *s) {
    return s->format ? s->format : NVB0B6_T_Y8___U8V8_N420;
}

static bool envideo_vic_is_planar(const EnvideoVicSurface *s) {
    return envideo_vic_format(s) == NVB0B6_T_Y8___U8___V8_N420;
}

/* Chroma width as VIC counts it: chroma samples (planar) or U/V pairs per row */
static int envideo_vic_chroma_width(const EnvideoVicSurface *s) {
    int pitch = s->chroma_pitch ? s->chroma_pitch : s->pitch;
    return envideo_vic_is_planar(s) ? pitch : pitch / 2;
}

static void envideo_vic_prepare_config(VicConfigStruct *config, int width, int height,
                                       const EnvideoVicSurface *in, const EnvideoVicSurface *out,
                                       enum AVChromaLocation chroma_loc)
{
    /* 8-bit 4:2:0 only, at the same size on both sides: no scaling, no colour conversion */
    *config = (VicConfigStruct){
        .pipeConfig = {
            .DownsampleHoriz            = 1 << 2, /* U9.2 */
            .DownsampleVert             = 1 << 2, /* U9.2 */
        },
        .outputConfig = {
            .AlphaFillMode              = NVB0B6_DXVAHD_ALPHA_FILL_MODE_OPAQUE,
            .TargetRectLeft             = 0,
            .TargetRectRight            = width  - 1,
            .TargetRectTop              = 0,
            .TargetRectBottom           = height - 1,
        },
        .outputSurfaceConfig = {
            .OutPixelFormat             = envideo_vic_format(out),
            .OutSurfaceWidth            = width  - 1,
            .OutSurfaceHeight           = height - 1,
            .OutBlkKind                 = out->tiled ? NVB0B6_BLK_KIND_GENERIC_16Bx2 : NVB0B6_BLK_KIND_PITCH,
            .OutBlkHeight               = out->tiled ? 1 : 0, /* GOB height 2 */
            .OutLumaWidth               = out->pitch - 1,
            .OutLumaHeight              = out->rows - 1,
            .OutChromaWidth             = envideo_vic_chroma_width(out) - 1,
            .OutChromaHeight            = out->rows  / 2 - 1,
        },
        .slotStruct = {
            {
                .slotConfig = {
                    .SlotEnable         = 1,
                    .CurrentFieldEnable = 1,
                    .SoftClampLow       = 0,
                    .SoftClampHigh      = 1023,
                    .PlanarAlpha        = 1023,
                    .ConstantAlpha      = 1,
                    .SourceRectLeft     = 0,
                    .SourceRectRight    = (width  - 1) << 16, /* U14.16 */
                    .SourceRectTop      = 0,
                    .SourceRectBottom   = (height - 1) << 16,
                    .DestRectLeft       = 0,
                    .DestRectRight      = width  - 1,
                    .DestRectTop        = 0,
                    .DestRectBottom     = height - 1,
                },
                .slotSurfaceConfig = {
                    .SlotPixelFormat    = envideo_vic_format(in),
                    .SlotChromaLocHoriz = (chroma_loc == AVCHROMA_LOC_TOPLEFT ||
                                           chroma_loc == AVCHROMA_LOC_LEFT    ||
                                           chroma_loc == AVCHROMA_LOC_BOTTOMLEFT) ? 0 : 1,
                    .SlotChromaLocVert  = (chroma_loc == AVCHROMA_LOC_TOPLEFT ||
                                           chroma_loc == AVCHROMA_LOC_TOP) ? 0 :
                                          (chroma_loc == AVCHROMA_LOC_LEFT    ||
                                           chroma_loc == AVCHROMA_LOC_CENTER) ? 1 : 2,
                    .SlotBlkKind        = in->tiled ? NVB0B6_BLK_KIND_GENERIC_16Bx2 : NVB0B6_BLK_KIND_PITCH,
                    .SlotBlkHeight      = in->tiled ? 1 : 0, /* GOB height 2 */
                    .SlotCacheWidth     = in->tiled ? 1 : 3, /* 32Bx8 for block, 128Bx2 for pitch */
                    .SlotSurfaceWidth   = width  - 1,
                    .SlotSurfaceHeight  = height - 1,
                    .SlotLumaWidth      = in->pitch - 1,
                    .SlotLumaHeight     = in->rows  - 1,
                    .SlotChromaWidth    = envideo_vic_chroma_width(in) - 1,
                    .SlotChromaHeight   = in->rows  / 2 - 1,
                },
            },
        },
    };
}

/* Called with staging_lock held */
static int envideo_get_staging(AVHWFramesContext *ctx, size_t size) {
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;
    int err;

    if (priv->staging && priv->staging_size >= size)
        return 0;

    envideo_map_destroy(priv->staging);
    priv->staging      = NULL;
    priv->staging_size = 0;

    size = FFALIGN(size, 0x1000);
    err = envideo_map_create(hwctx->device, &priv->staging, size, ENVIDEO_MAP_ALIGN,
                             EnvideoMap_CpuWriteCombine | EnvideoMap_GpuUncacheable |
                             EnvideoMap_LocationHost    | EnvideoMap_UsageFramebuffer);
    if (err < 0)
        goto fail;

    err = envideo_map_pin(priv->staging, priv->vic_channel);
    if (err < 0)
        goto fail;

    priv->staging_size = size;
    return 0;

fail:
    av_log(ctx, AV_LOG_ERROR, "Failed to create the VIC staging buffer (%#x)\n", err);
    envideo_map_destroy(priv->staging);
    priv->staging = NULL;
    return AVERROR(ENOMEM);
}

/*
 * One 8-bit 4:2:0 VIC job: converts the input surface (luma at in_off[0], chroma at
 * in_off[1], and V at in_off[2] for three-plane layouts, of in_map) into the output
 * surface, after the frame's former operations (wait_fence),
 * and waits for it. Both maps must be pinned to the VIC channel. Called with
 * staging_lock held (it serialises the VIC jobs). Used by the DRM PRIME downloads; the
 * staging transfers keep their own copy of the job until this path has been tested.
 */
/*
 * Point the job's filter struct at a zeroed buffer. Without it SET_FILTER_STRUCT_OFFSET stays
 * 0 and VIC reads address 0 in some jobs (SMMU faults, vicsrd @0x0), although nothing here
 * scales or filters. Called with staging_lock held.
 */
static int envideo_vic_push_filter(AVHWFramesContext *ctx, EnvideoCmdbuf *cmdbuf)
{
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;
    int err;

    if (!priv->vic_filter) {
        err = envideo_map_create(hwctx->device, &priv->vic_filter, VIC_FILTER_SIZE, 0x1000,
                                 EnvideoMap_CpuWriteCombine | EnvideoMap_GpuUncacheable |
                                 EnvideoMap_LocationHost    | EnvideoMap_UsageFramebuffer);
        if (err < 0)
            return err;
        memset(envideo_map_get_cpu_addr(priv->vic_filter), 0, VIC_FILTER_SIZE);
        err = envideo_map_pin(priv->vic_filter, priv->vic_channel);
        if (err < 0) {
            envideo_map_destroy(priv->vic_filter);
            priv->vic_filter = NULL;
            return err;
        }
    }
    return envideo_cmdbuf_push_reloc(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_FILTER_STRUCT_OFFSET,
                                     priv->vic_filter, 0, EnvideoRelocType_Default, 8);
}

static int envideo_vic_run(AVHWFramesContext *ctx, int width, int height,
                           enum AVChromaLocation chroma_loc, EnvideoFence wait_fence,
                           EnvideoMap *in_map, const uint32_t in_off[3],
                           const EnvideoVicSurface *in_surf,
                           EnvideoMap *out_map, const uint32_t out_off[3],
                           const EnvideoVicSurface *out_surf, EnvideoFence *fence)
{
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;
    AVBufferRef *job_ref;
    AVEnvideoJob *job;
    EnvideoCmdbuf *cmdbuf;
    int i, err;

    job_ref = av_envideo_job_pool_get(&priv->vic_pool, NULL);
    if (!job_ref)
        return AVERROR(ENOMEM);
    job    = (AVEnvideoJob *)job_ref->data;
    cmdbuf = job->cmdbuf;

    envideo_vic_prepare_config((VicConfigStruct *)((uint8_t *)envideo_map_get_cpu_addr(job->input_map) + VIC_SETUP_OFF),
                               width, height, in_surf, out_surf, chroma_loc);

    err = envideo_cmdbuf_clear(cmdbuf);
    if (err < 0)
        goto fail;

    /* Wait until former operations on the frame have completed */
    err = envideo_cmdbuf_begin(cmdbuf, EnvideoEngine_Host);
    if (err >= 0)
        err = envideo_cmdbuf_wait_fence(cmdbuf, wait_fence);
    if (err >= 0)
        err = envideo_cmdbuf_end(cmdbuf);
    if (err < 0)
        goto fail;

    err = envideo_cmdbuf_begin(cmdbuf, EnvideoEngine_Vic);
    if (err < 0)
        goto fail;

#define VIC_PUSH(e) do { err = (e); if (err < 0) goto fail; } while (0)
    /*
     * As the mainline VIC firmware (linux-firmware nvidia/tegra210/vic04_ucode.bin)
     * expects it, and as libdrm's VIC 4.0 test sends it: the application ID first and
     * only the config size in the control parameters. The L4T-style job (no application
     * ID, GPTIMER_ON and FALCON_CONTROL set) ran the first copy and hung on the second.
     */
    VIC_PUSH(envideo_cmdbuf_push_value(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_APPLICATION_ID, 1));
    VIC_PUSH(envideo_cmdbuf_push_value(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_CONTROL_PARAMS,
             DRF_NUM(B0B6_VIDEO_COMPOSITOR, _SET_CONTROL_PARAMS, _CONFIG_STRUCT_SIZE, sizeof(VicConfigStruct) >> 4)));
    VIC_PUSH(envideo_cmdbuf_push_reloc(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_CONFIG_STRUCT_OFFSET,
                                       job->input_map, VIC_SETUP_OFF, EnvideoRelocType_Default, 8));
    VIC_PUSH(envideo_vic_push_filter(ctx, cmdbuf));
    /*
     * Luma, chroma (U), and V for three-plane layouts. In Y8___U8___V8_N420 VIC takes
     * the plane at the CHROMA_U_OFFSET method as V and the one at CHROMA_V_OFFSET as U
     * (measured on T210: every U/V pair came back swapped), so three-plane surfaces get
     * the U and V offsets the other way round. Semi-planar layouts use CHROMA_U_OFFSET only.
     */
    for (i = 0; i < (envideo_vic_is_planar(in_surf) ? 3 : 2); ++i)
        VIC_PUSH(envideo_cmdbuf_push_reloc(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_SURFACE0_LUMA_OFFSET(0) + i * sizeof(uint32_t),
                                           in_map, in_off[envideo_vic_is_planar(in_surf) && i ? 3 - i : i],
                                           in_surf->tiled ? EnvideoRelocType_Tiled : EnvideoRelocType_Pitch, 8));
    for (i = 0; i < (envideo_vic_is_planar(out_surf) ? 3 : 2); ++i)
        VIC_PUSH(envideo_cmdbuf_push_reloc(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_OUTPUT_SURFACE_LUMA_OFFSET + i * sizeof(uint32_t),
                                           out_map, out_off[envideo_vic_is_planar(out_surf) && i ? 3 - i : i],
                                           out_surf->tiled ? EnvideoRelocType_Tiled : EnvideoRelocType_Pitch, 8));
    VIC_PUSH(envideo_cmdbuf_push_value(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_EXECUTE,
             DRF_DEF(B0B6_VIDEO_COMPOSITOR, _EXECUTE, _AWAKEN, _ENABLE)));
#undef VIC_PUSH

    err = envideo_cmdbuf_end(cmdbuf);
    if (err < 0)
        goto fail;

    err = envideo_channel_submit(priv->vic_channel, cmdbuf, fence);
    if (err)
        goto fail;

    err = envideo_fence_wait(hwctx->device, *fence, UINT64_MAX);
    if (err)
        goto fail;

    av_buffer_unref(&job_ref);
    return 0;

fail:
    av_log(ctx, AV_LOG_ERROR, "VIC transfer failed (%#x)\n", err);
    av_buffer_unref(&job_ref);
    return AVERROR_EXTERNAL;
}

/*
 * NV12 transfers with VIC, for devices without a copy engine: VIC converts between
 * the frame's block-linear layout and a pitch-linear staging buffer, which the CPU
 * then copies row by row (tegra-drm can't map user memory to the engines).
 */
static int envideo_transfer_data_vic(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src) {
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;

    bool from = !dst->hw_frames_ctx;
    const AVFrame *swframe = from ? dst : src, *hwframe = from ? src : dst;
    AVEnvideoFrame *evframe = (AVEnvideoFrame *)hwframe->buf[0]->data;
    EnvideoMap *fmap = evframe->map;
    int width  = FFMIN(dst->width,  src->width);
    /* Rows both frames have: during av_hwframe_transfer_data() the software frame
     * has the frames context size (coded, e.g. 1088), the hardware frame the
     * cropped one (e.g. 1080); the staging buffer holds only these rows. */
    int rows   = FFMIN(dst->height, src->height);
    int height = FFALIGN(rows, 2); /* VIC wants even heights */
    EnvideoVicSurface hw_surf, st_surf;
    EnvideoCmdbuf *cmdbuf;
    AVBufferRef *job_ref = NULL;
    AVEnvideoJob *job;
    EnvideoFence fence;
    uint8_t *staging;
    size_t chroma_off;
    int i, err;

    if (swframe->hw_frames_ctx || swframe->format != ctx->sw_format)
        return AVERROR(ENOSYS);

    hw_surf = (EnvideoVicSurface){
        .tiled = !evframe->is_pitch,
        .pitch = hwframe->linesize[0],
        .rows  = (hwframe->data[1] - hwframe->data[0]) / hwframe->linesize[0],
    };
    st_surf = (EnvideoVicSurface){
        .tiled = false,
        .pitch = FFALIGN(width, 256), /* VIC's pitch alignment */
        .rows  = height,
    };
    chroma_off = (size_t)st_surf.pitch * st_surf.rows;

    ff_mutex_lock(&priv->staging_lock);

    err = envideo_get_staging(ctx, chroma_off + chroma_off / 2);
    if (err < 0)
        goto end;
    staging = envideo_map_get_cpu_addr(priv->staging);

    if (!from) {
        av_image_copy_plane(staging, st_surf.pitch, src->data[0], src->linesize[0],
                            width, rows);
        av_image_copy_plane(staging + chroma_off, st_surf.pitch, src->data[1], src->linesize[1],
                            FFALIGN(width, 2), AV_CEIL_RSHIFT(rows, 1));
    }

    job_ref = av_envideo_job_pool_get(&priv->vic_pool, NULL);
    if (!job_ref) {
        err = AVERROR(ENOMEM);
        goto end;
    }
    job    = (AVEnvideoJob *)job_ref->data;
    cmdbuf = job->cmdbuf;

    err = envideo_map_pin(fmap, priv->vic_channel);
    if (err < 0)
        goto fail;

    envideo_vic_prepare_config((VicConfigStruct *)((uint8_t *)envideo_map_get_cpu_addr(job->input_map) + VIC_SETUP_OFF),
                               width, height, from ? &hw_surf : &st_surf, from ? &st_surf : &hw_surf,
                               src->chroma_location);

    err = envideo_cmdbuf_clear(cmdbuf);
    if (err < 0)
        goto fail;

    /* Wait until former operations on the frame have completed */
    err = envideo_cmdbuf_begin(cmdbuf, EnvideoEngine_Host);
    if (err >= 0)
        err = envideo_cmdbuf_wait_fence(cmdbuf, evframe->fence);
    if (err >= 0)
        err = envideo_cmdbuf_end(cmdbuf);
    if (err < 0)
        goto fail;

    err = envideo_cmdbuf_begin(cmdbuf, EnvideoEngine_Vic);
    if (err < 0)
        goto fail;

#define VIC_PUSH(e) do { err = (e); if (err < 0) goto fail; } while (0)
    /*
     * As the mainline VIC firmware (linux-firmware nvidia/tegra210/vic04_ucode.bin)
     * expects it, and as libdrm's VIC 4.0 test sends it: the application ID first and
     * only the config size in the control parameters. The L4T-style job (no application
     * ID, GPTIMER_ON and FALCON_CONTROL set) ran the first copy and hung on the second.
     */
    VIC_PUSH(envideo_cmdbuf_push_value(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_APPLICATION_ID, 1));
    VIC_PUSH(envideo_cmdbuf_push_value(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_CONTROL_PARAMS,
             DRF_NUM(B0B6_VIDEO_COMPOSITOR, _SET_CONTROL_PARAMS, _CONFIG_STRUCT_SIZE, sizeof(VicConfigStruct) >> 4)));
    VIC_PUSH(envideo_cmdbuf_push_reloc(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_CONFIG_STRUCT_OFFSET,
                                       job->input_map, VIC_SETUP_OFF, EnvideoRelocType_Default, 8));
    VIC_PUSH(envideo_vic_push_filter(ctx, cmdbuf));
    for (i = 0; i < 2; ++i) {
        uint32_t hw_off = hwframe->data[i] - hwframe->data[0], st_off = i ? chroma_off : 0;
        VIC_PUSH(envideo_cmdbuf_push_reloc(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_SURFACE0_LUMA_OFFSET(0) + i * sizeof(uint32_t),
                                           from ? fmap : priv->staging, from ? hw_off : st_off,
                                           from ? (hw_surf.tiled ? EnvideoRelocType_Tiled : EnvideoRelocType_Pitch) :
                                                  EnvideoRelocType_Pitch, 8));
        VIC_PUSH(envideo_cmdbuf_push_reloc(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_SET_OUTPUT_SURFACE_LUMA_OFFSET + i * sizeof(uint32_t),
                                           from ? priv->staging : fmap, from ? st_off : hw_off,
                                           !from ? (hw_surf.tiled ? EnvideoRelocType_Tiled : EnvideoRelocType_Pitch) :
                                                   EnvideoRelocType_Pitch, 8));
    }
    VIC_PUSH(envideo_cmdbuf_push_value(cmdbuf, NVB0B6_VIDEO_COMPOSITOR_EXECUTE,
             DRF_DEF(B0B6_VIDEO_COMPOSITOR, _EXECUTE, _AWAKEN, _ENABLE)));
#undef VIC_PUSH

    err = envideo_cmdbuf_end(cmdbuf);
    if (err < 0)
        goto fail;

    err = envideo_channel_submit(priv->vic_channel, cmdbuf, &fence);
    if (err)
        goto fail;

    err = envideo_fence_wait(hwctx->device, fence, UINT64_MAX);
    if (err)
        goto fail;

    if (from) {
        av_image_copy_plane(dst->data[0], dst->linesize[0], staging, st_surf.pitch,
                            width, rows);
        av_image_copy_plane(dst->data[1], dst->linesize[1], staging + chroma_off, st_surf.pitch,
                            FFALIGN(width, 2), AV_CEIL_RSHIFT(rows, 1));
    } else {
        evframe->fence = fence;
    }

    err = 0;
    goto end;

fail:
    av_log(ctx, AV_LOG_ERROR, "VIC transfer failed (%#x)\n", err);
    err = AVERROR_EXTERNAL;
end:
    ff_mutex_unlock(&priv->staging_lock);
    av_buffer_unref(&job_ref);
    return err;
}

/* Called with staging_lock held: the dma-buf as a VIC-pinned map, imported once */
static EnvideoMap *envideo_get_import(AVHWFramesContext *ctx, int fd) {
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;
    EnvideoMap *map = NULL;
    struct stat st;
    int i, err;

    if (fstat(fd, &st) < 0)
        return NULL;

    for (i = 0; i < ENVIDEO_MAX_IMPORTS; ++i) {
        if (priv->imports[i].map && priv->imports[i].dev == st.st_dev &&
            priv->imports[i].ino == st.st_ino)
            return priv->imports[i].map;
    }

    err = envideo_map_from_fd(hwctx->device, &map, fd, 0,
                              EnvideoMap_CpuUnmapped | EnvideoMap_GpuUncacheable |
                              EnvideoMap_LocationHost | EnvideoMap_UsageFramebuffer);
    if (err < 0) {
        av_log(ctx, AV_LOG_VERBOSE, "Can't import the dma-buf (%#x)\n", err);
        return NULL;
    }

    err = envideo_map_pin(map, priv->vic_channel);
    if (err < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to pin the dma-buf to VIC (%#x)\n", err);
        envideo_map_destroy(map);
        return NULL;
    }

    i = priv->next_import;
    priv->next_import = (i + 1) % ENVIDEO_MAX_IMPORTS;
    envideo_map_destroy(priv->imports[i].map);
    priv->imports[i].dev = st.st_dev;
    priv->imports[i].ino = st.st_ino;
    priv->imports[i].map = map;
    return map;
}

/*
 * Download into a DRM PRIME frame without a copy: VIC writes the frame straight into
 * the destination dma-buf (e.g. a gralloc buffer of a Codec2 output block). The
 * destination must be one pitch-linear NV12 layer in one object, its pitch and plane
 * offsets aligned for VIC (256 bytes); otherwise ENOSYS, and the caller copies through
 * system memory as before. The frame is complete when this returns.
 */
static int envideo_transfer_to_drm(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src) {
    EnvideoDevicePriv *priv = ctx->device_ctx->hwctx;
    const AVDRMFrameDescriptor *desc = (const AVDRMFrameDescriptor *)dst->data[0];
    const AVDRMLayerDescriptor *layer;
    AVEnvideoFrame *evframe = (AVEnvideoFrame *)src->buf[0]->data;
    int width  = FFMIN(dst->width,  src->width);
    int height = FFALIGN(FFMIN(dst->height, src->height), 2);
    EnvideoVicSurface hw_surf, out_surf;
    uint32_t hw_off[3] = { 0 }, out_off[3] = { 0 };
    EnvideoMap *out_map;
    EnvideoFence fence;
    ptrdiff_t pitch;
    int err;

    if (!priv->vic_channel || ctx->sw_format != AV_PIX_FMT_NV12 || !desc ||
        desc->nb_objects != 1 || desc->nb_layers != 1)
        return AVERROR(ENOSYS);

    layer = &desc->layers[0];
    pitch = layer->planes[0].pitch;
    if (layer->format != ENVIDEO_FOURCC('N', 'V', '1', '2') || layer->nb_planes != 2 ||
        (desc->objects[0].format_modifier != ENVIDEO_DRM_MOD_LINEAR &&
         desc->objects[0].format_modifier != ENVIDEO_DRM_MOD_INVALID) ||
        layer->planes[1].pitch != pitch || pitch <= 0 || pitch % 256 ||
        layer->planes[0].offset % 256 || layer->planes[1].offset % 256 ||
        layer->planes[1].offset <= layer->planes[0].offset)
        return AVERROR(ENOSYS);

    hw_surf = (EnvideoVicSurface){
        .tiled = !evframe->is_pitch,
        .pitch = src->linesize[0],
        .rows  = (src->data[1] - src->data[0]) / src->linesize[0],
    };
    out_surf = (EnvideoVicSurface){
        .tiled = false,
        .pitch = pitch,
        .rows  = (layer->planes[1].offset - layer->planes[0].offset) / pitch,
    };
    /* The destination must hold the (even) rows VIC writes, luma and chroma */
    if (out_surf.rows < height || pitch < width ||
        layer->planes[1].offset + (size_t)pitch * (height / 2) > desc->objects[0].size)
        return AVERROR(ENOSYS);

    hw_off[0]  = 0;
    hw_off[1]  = src->data[1] - src->data[0];
    out_off[0] = layer->planes[0].offset;
    out_off[1] = layer->planes[1].offset;

    ff_mutex_lock(&priv->staging_lock);

    out_map = envideo_get_import(ctx, desc->objects[0].fd);
    if (!out_map) {
        err = AVERROR(ENOSYS);
        goto end;
    }

    err = envideo_map_pin(evframe->map, priv->vic_channel);
    if (err < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to pin the frame to VIC (%#x)\n", err);
        err = AVERROR_EXTERNAL;
        goto end;
    }

    err = envideo_vic_run(ctx, width, height, src->chroma_location, evframe->fence,
                          evframe->map, hw_off, &hw_surf, out_map, out_off, &out_surf, &fence);

end:
    ff_mutex_unlock(&priv->staging_lock);
    return err;
}

/*
 * Upload from a DRM PRIME frame without a copy: VIC reads the source dma-buf (e.g. the
 * gralloc buffer of a Codec2 encoder input block, which the client filled) and writes
 * the envideo frame in its own layout, in one pass and with no CPU access to the pixels.
 * The source must be one pitch-linear 8-bit 4:2:0 layer in one object: NV12, NV21,
 * YUV420 (I420) or YVU420 (YV12), its pitches multiples of vic_read_align (256 unless
 * set) and its plane offsets of 256 bytes; otherwise ENOSYS, and the caller uploads
 * through system memory. Only the rectangle both frames have is written (rounded up to
 * even rows); the rest of the destination is left as it was. The frame is complete
 * when this returns.
 */
static int envideo_transfer_from_drm(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src) {
    EnvideoDevicePriv *priv = ctx->device_ctx->hwctx;
    const AVDRMFrameDescriptor *desc = (const AVDRMFrameDescriptor *)src->data[0];
    const AVDRMLayerDescriptor *layer;
    AVEnvideoFrame *evframe = (AVEnvideoFrame *)dst->buf[0]->data;
    int width  = FFMIN(dst->width,  src->width);
    int height = FFALIGN(FFMIN(dst->height, src->height), 2);
    int align  = priv->vic_read_align;
    EnvideoVicSurface in_surf, hw_surf;
    uint32_t in_off[3] = { 0 }, hw_off[3] = { 0 };
    ptrdiff_t pitch, chroma_pitch;
    EnvideoMap *in_map;
    EnvideoFence fence;
    int format, nb_planes, swap_uv = 0, chroma_bytes, i, err;

    if (!priv->vic_channel || ctx->sw_format != AV_PIX_FMT_NV12 || !desc ||
        desc->nb_objects != 1 || desc->nb_layers != 1 || width <= 0 || height <= 0)
        return AVERROR(ENOSYS);

    layer = &desc->layers[0];
    switch (layer->format) {
    case ENVIDEO_FOURCC('N', 'V', '1', '2'): format = NVB0B6_T_Y8___U8V8_N420;    nb_planes = 2; break;
    case ENVIDEO_FOURCC('N', 'V', '2', '1'): format = NVB0B6_T_Y8___V8U8_N420;    nb_planes = 2; break;
    case ENVIDEO_FOURCC('Y', 'U', '1', '2'): format = NVB0B6_T_Y8___U8___V8_N420; nb_planes = 3; break;
    case ENVIDEO_FOURCC('Y', 'V', '1', '2'): format = NVB0B6_T_Y8___U8___V8_N420; nb_planes = 3; swap_uv = 1; break;
    default:
        return AVERROR(ENOSYS);
    }
    if (layer->nb_planes != nb_planes ||
        (desc->objects[0].format_modifier != ENVIDEO_DRM_MOD_LINEAR &&
         desc->objects[0].format_modifier != ENVIDEO_DRM_MOD_INVALID))
        return AVERROR(ENOSYS);

    pitch        = layer->planes[0].pitch;
    chroma_pitch = layer->planes[1].pitch;
    /* What VIC reads of each chroma row: U/V pairs, or one plane's samples */
    chroma_bytes = nb_planes == 2 ? FFALIGN(width, 2) : (width + 1) / 2;
    if (pitch < width || pitch % align || chroma_pitch < chroma_bytes || chroma_pitch % align ||
        (nb_planes == 3 && layer->planes[2].pitch != chroma_pitch))
        return AVERROR(ENOSYS);
    for (i = 0; i < nb_planes; ++i) {
        size_t rows = i ? height / 2 : height;
        size_t end  = layer->planes[i].offset + (size_t)layer->planes[i].pitch * (rows - 1) +
                      (i ? chroma_bytes : width);
        /* VIC takes surface addresses in units of 256 bytes */
        if (layer->planes[i].object_index != 0 || layer->planes[i].offset % 256 ||
            end > desc->objects[0].size)
            return AVERROR(ENOSYS);
    }

    in_surf = (EnvideoVicSurface){
        .tiled        = false,
        .pitch        = pitch,
        .rows         = height,
        .format       = format,
        .chroma_pitch = chroma_pitch,
    };
    in_off[0] = layer->planes[0].offset;
    in_off[1] = layer->planes[swap_uv ? 2 : 1].offset;
    if (nb_planes == 3)
        in_off[2] = layer->planes[swap_uv ? 1 : 2].offset;

    hw_surf = (EnvideoVicSurface){
        .tiled = !evframe->is_pitch,
        .pitch = dst->linesize[0],
        .rows  = (dst->data[1] - dst->data[0]) / dst->linesize[0],
    };
    hw_off[1] = dst->data[1] - dst->data[0];
    if (hw_surf.rows < height)
        return AVERROR(ENOSYS);

    ff_mutex_lock(&priv->staging_lock);

    in_map = envideo_get_import(ctx, desc->objects[0].fd);
    if (!in_map) {
        err = AVERROR(ENOSYS);
        goto end;
    }

    err = envideo_map_pin(evframe->map, priv->vic_channel);
    if (err < 0) {
        av_log(ctx, AV_LOG_ERROR, "Failed to pin the frame to VIC (%#x)\n", err);
        err = AVERROR_EXTERNAL;
        goto end;
    }

    /* After former operations on the destination frame, e.g. an encoder reading it */
    err = envideo_vic_run(ctx, width, height, src->chroma_location, evframe->fence,
                          in_map, in_off, &in_surf, evframe->map, hw_off, &hw_surf, &fence);
    if (!err)
        evframe->fence = fence;

end:
    ff_mutex_unlock(&priv->staging_lock);
    return err;
}

static int envideo_transfer_data(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src) {
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;

    bool from;
    const AVFrame *swframe, *hwframe;
    AVEnvideoFrame *evframe;
    const AVPixFmtDescriptor *desc;
    EnvideoMap *maps[4] = {0};
    uint8_t *map_bases[4];
    uint32_t map_offsets[4];
    EnvideoMap *plane_maps[4] = {0};
    uint32_t plane_offsets[4];
    int plane_bpp[4] = {0};
    int num_planes = 0, num_maps = 0, i, j, err;
    AVBufferRef *job_ref = NULL;
    AVEnvideoJob *job;

    if (!dst->hw_frames_ctx && dst->format == AV_PIX_FMT_DRM_PRIME)
        return envideo_transfer_to_drm(ctx, dst, src);
    if (!src->hw_frames_ctx && src->format == AV_PIX_FMT_DRM_PRIME)
        return envideo_transfer_from_drm(ctx, dst, src);

    if (!priv->copy_channel) {
        if (priv->vic_channel && ctx->sw_format == AV_PIX_FMT_NV12)
            return envideo_transfer_data_vic(ctx, dst, src);
        return envideo_transfer_data_cpu(ctx, dst, src);
    }

    from    = !dst->hw_frames_ctx;
    swframe = from ? dst : src, hwframe = from ? src : dst;
    evframe = (AVEnvideoFrame *)hwframe->buf[0]->data;

    if (swframe->hw_frames_ctx)
        return AVERROR(ENOSYS);

    desc       = av_pix_fmt_desc_get(ctx->sw_format);
    num_planes = av_pix_fmt_count_planes(swframe->format);

    for (i = 0; i < desc->nb_components; ++i)
        plane_bpp[desc->comp[i].plane] = desc->comp[i].step;

    job_ref = av_envideo_job_pool_get(&priv->copy_pool, NULL);
    if (!job_ref)
        return AVERROR(ENOMEM);

    job = (AVEnvideoJob *)job_ref->data;

    /* Create a map for each frame backing buffer */
    for (i = 0; i < FF_ARRAY_ELEMS(maps); num_maps = ++i) {
        if (!swframe->buf[i])
            break;

        /**
         * In order to avoid a full-frame copy on the CPU, the provided memory
         * is mapped into the GPU and used directly as the target location.
         * The address and size are aligned to page boundaries.
         * Cache management is performed manually to not affect data outside the buffer.
         */
        map_bases  [i] = (uint8_t *)((uintptr_t)swframe->buf[i]->data & ~0xfff);
        map_offsets[i] = (uintptr_t)swframe->buf[i]->data & 0xfff;
        err = envideo_map_from_va(hwctx->device, &maps[i], map_bases[i], swframe->buf[i]->size + map_offsets[i], 0x100,
                                  EnvideoMap_CpuCacheable | EnvideoMap_GpuUncacheable |
                                  EnvideoMap_LocationHost | EnvideoMap_UsageFramebuffer);
        if (err < 0)
            goto fail;

        /* Flush/invalidate the CPU cache prior to the transfer */
        err = envideo_map_cache_op(maps[i], map_offsets[i], swframe->buf[i]->size,
                                   !from ? EnvideoCache_Writeback : EnvideoCache_Invalidate);
        if (err < 0)
            goto fail;
    }

    /* Find the corresponding map object and its offset for each plane */
    for (i = 0; i < num_planes; ++i) {
        for (j = 0; j < FF_ARRAY_ELEMS(swframe->buf); ++j) {
            if ((swframe->buf[j]->data <= swframe->data[i]) &&
                    (swframe->data[i] < swframe->buf[j]->data + swframe->buf[j]->size))
                break;
        }

        plane_maps   [i] = maps[j];
        plane_offsets[i] = swframe->data[i] - map_bases[j];
    }

    err = envideo_cmdbuf_clear(job->cmdbuf);
    if (err)
        goto fail;

    /* If transferring from a hardware frame, wait until former operations on the source data have completed */
    if (from) {
        err = envideo_cmdbuf_begin(job->cmdbuf, EnvideoEngine_Host);
        if (err < 0)
            return err;

        err = envideo_cmdbuf_wait_fence(job->cmdbuf, evframe->fence);
        if (err < 0)
            return err;

        err = envideo_cmdbuf_end(job->cmdbuf);
        if (err < 0)
            return err;
    }

    for (i = 0; i < num_planes; ++i) {
        EnvideoSurfaceInfo src_info = {
            .map        = from ? av_envideo_frame_get_fbuf_map(src) : plane_maps[i],
            .map_offset = from ? src->data[i] - src->data[0]        : plane_offsets[i],
            .width      = AV_CEIL_RSHIFT(src->width,  i ? desc->log2_chroma_w : 0) * plane_bpp[i],
            .height     = AV_CEIL_RSHIFT(src->height, i ? desc->log2_chroma_h : 0),
            .stride     = src->linesize[i],
            .tiled      = from && !evframe->is_pitch,
            .gob_height = from ? evframe->gob_height : 0,
        };

        EnvideoSurfaceInfo dst_info = {
            .map        = !from ? av_envideo_frame_get_fbuf_map(dst) : plane_maps[i],
            .map_offset = !from ? dst->data[i] - dst->data[0]        : plane_offsets[i],
            .width      = AV_CEIL_RSHIFT(dst->width,  i ? desc->log2_chroma_w : 0) * plane_bpp[i],
            .height     = AV_CEIL_RSHIFT(dst->height, i ? desc->log2_chroma_h : 0),
            .stride     = dst->linesize[i],
            .tiled      = !from && !evframe->is_pitch,
            .gob_height = !from ? evframe->gob_height : 0,
        };

        err = envideo_surface_transfer(job->cmdbuf, &src_info, &dst_info);
        if (err < 0)
            return err;
    }

    /* L2 cache flush will be performed by the kernel during map teardown */
    err = envideo_channel_submit(priv->copy_channel, job->cmdbuf, &evframe->fence);
    if (err)
        goto fail;

    err = envideo_fence_wait(hwctx->device, evframe->fence, UINT64_MAX);

fail:
    av_buffer_unref(&job_ref);

    for (i = 0; i < num_maps; ++i)
        envideo_map_destroy(maps[i]);

    return err;
}

static uint32_t envideo_drm_format(enum AVPixelFormat fmt) {
    switch (fmt) {
        case AV_PIX_FMT_GRAY8:   return ENVIDEO_FOURCC('R', '8', ' ', ' ');
        case AV_PIX_FMT_NV12:    return ENVIDEO_FOURCC('N', 'V', '1', '2');
        case AV_PIX_FMT_NV16:    return ENVIDEO_FOURCC('N', 'V', '1', '6');
        case AV_PIX_FMT_P010:    return ENVIDEO_FOURCC('P', '0', '1', '0');
        case AV_PIX_FMT_P012:    return ENVIDEO_FOURCC('P', '0', '1', '2');
        case AV_PIX_FMT_P210LE:  return ENVIDEO_FOURCC('P', '2', '1', '0');
        case AV_PIX_FMT_YUV420P: return ENVIDEO_FOURCC('Y', 'U', '1', '2');
        case AV_PIX_FMT_YUV422P: return ENVIDEO_FOURCC('Y', 'U', '1', '6');
        case AV_PIX_FMT_YUV444P: return ENVIDEO_FOURCC('Y', 'U', '2', '4');
        default:                 return 0;
    }
}

static void envideo_unmap_from_drm(AVHWFramesContext *ctx, HWMapDescriptor *hwmap) {
    AVDRMFrameDescriptor *desc = hwmap->priv;
    int i;

    for (i = 0; i < desc->nb_objects; ++i)
        close(desc->objects[i].fd);

    av_free(desc);
}

/*
 * Maps a frame to DRM PRIME: one object (the frame's dma-buf) and one layer with all
 * planes, block-linear frames carrying DRM_FORMAT_MOD_NVIDIA_16BX2_BLOCK. Consumers
 * such as display planes can't wait on the engines' syncpoints, so the frame is complete
 * when the mapping returns.
 */
static int envideo_map_to_drm(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags) {
    EnvideoDevicePriv       *priv = ctx->device_ctx->hwctx;
    AVEnvideoDeviceContext *hwctx = &priv->p;
    AVEnvideoFrame *evframe = (AVEnvideoFrame *)src->buf[0]->data;

    AVDRMFrameDescriptor *desc;
    uint32_t drm_format;
    int fd, i, err;

    drm_format = envideo_drm_format(ctx->sw_format);
    if (!drm_format) {
        av_log(ctx, AV_LOG_ERROR, "No DRM format for %s\n", av_get_pix_fmt_name(ctx->sw_format));
        return AVERROR(ENOSYS);
    }

    fd = envideo_map_get_fd(evframe->map);
    if (fd < 0) {
        av_log(ctx, AV_LOG_ERROR, "Frame has no dma-buf\n");
        return AVERROR(ENOSYS);
    }

    err = envideo_fence_wait(hwctx->device, evframe->fence, UINT64_MAX);
    if (err) {
        av_log(ctx, AV_LOG_ERROR, "Failed to wait for the frame (%#x)\n", err);
        return AVERROR_EXTERNAL;
    }

    desc = av_mallocz(sizeof(*desc));
    if (!desc)
        return AVERROR(ENOMEM);

    desc->nb_objects = 1;
    desc->objects[0].fd = dup(fd);
    desc->objects[0].size = envideo_map_get_size(evframe->map);
    desc->objects[0].format_modifier = evframe->is_pitch ? ENVIDEO_DRM_MOD_LINEAR :
        ENVIDEO_DRM_MOD_NVIDIA_16BX2_BLOCK(ff_ctz(evframe->gob_height));
    if (desc->objects[0].fd < 0) {
        err = AVERROR(errno);
        av_free(desc);
        return err;
    }

    desc->nb_layers = 1;
    desc->layers[0].format = drm_format;
    desc->layers[0].nb_planes = av_pix_fmt_count_planes(ctx->sw_format);
    for (i = 0; i < desc->layers[0].nb_planes; ++i) {
        desc->layers[0].planes[i].object_index = 0;
        desc->layers[0].planes[i].offset = src->data[i] - src->data[0];
        desc->layers[0].planes[i].pitch  = src->linesize[i];
    }

    err = ff_hwframe_map_create(src->hw_frames_ctx, dst, src, &envideo_unmap_from_drm, desc);
    if (err < 0) {
        close(desc->objects[0].fd);
        av_free(desc);
        return err;
    }

    dst->data[0] = (uint8_t *)desc;
    dst->width   = src->width;
    dst->height  = src->height;

    return 0;
}

static int envideo_map_from(AVHWFramesContext *ctx, AVFrame *dst, const AVFrame *src, int flags) {
    if (dst->format == AV_PIX_FMT_DRM_PRIME)
        return envideo_map_to_drm(ctx, dst, src, flags);
    return AVERROR(ENOSYS);
}

const HWContextType ff_hwcontext_type_envideo = {
    .type                   = AV_HWDEVICE_TYPE_ENVIDEO,
    .name                   = "envideo",

    .device_hwctx_size      = sizeof(EnvideoDevicePriv),
    .device_hwconfig_size   = 0,
    .frames_hwctx_size      = 0,

    .device_create          = &envideo_dev_create,
    .device_init            = &envideo_dev_init,
    .device_uninit          = &envideo_dev_uninit,

    .frames_get_constraints = &envideo_frames_get_constraints,
    .frames_init            = &envideo_frames_init,
    .frames_uninit          = &envideo_frames_uninit,
    .frames_get_buffer      = &envideo_get_buffer,

    .transfer_get_formats   = &envideo_transfer_get_formats,
    .transfer_data_to       = &envideo_transfer_data,
    .transfer_data_from     = &envideo_transfer_data,

    .map_from               = &envideo_map_from,

    .pix_fmts = (const enum AVPixelFormat[]) {
        AV_PIX_FMT_ENVIDEO,
        AV_PIX_FMT_NONE,
    },
};

static void envideo_job_free(void *opaque, uint8_t *data) {
    AVEnvideoJob *job = (AVEnvideoJob *)data;

    if (!job)
        return;

    envideo_cmdbuf_destroy(job->cmdbuf);
    envideo_map_destroy(job->input_map);

    av_freep(&job);
}

static AVBufferRef *envideo_job_alloc(void *opaque, size_t size) {
    AVEnvideoJobPool *pool = opaque;

    AVBufferRef  *buffer;
    AVEnvideoJob *job;
    int err;

    job = av_mallocz(sizeof(*job));
    if (!job)
        return NULL;

    err = envideo_map_create(pool->device, &job->input_map,
                             pool->input_map_size, pool->input_map_align, pool->input_map_flags);
    if (err < 0)
        return NULL;

    err = envideo_map_pin(job->input_map, pool->channel);
    if (err < 0)
        return NULL;

    err = envideo_cmdbuf_create(pool->channel, &job->cmdbuf);
    if (err < 0)
        goto fail;

    err = envideo_cmdbuf_add_memory(job->cmdbuf, job->input_map,
                                    pool->cmdbuf_off, pool->max_cmdbuf_size);
    if (err < 0)
        goto fail;

    buffer = av_buffer_create((uint8_t *)job, sizeof(*job), envideo_job_free, pool, 0);
    if (!buffer)
        goto fail;

    pool->new_job = true;

    return buffer;

fail:
    envideo_cmdbuf_destroy(job->cmdbuf);
    envideo_map_destroy(job->input_map);
    av_freep(job);
    return NULL;
}

int av_envideo_job_pool_init(AVEnvideoJobPool *pool, EnvideoDevice *device, EnvideoChannel *channel,
                             size_t input_map_size, size_t input_map_align, EnvideoMapFlags input_map_flags,
                             off_t cmdbuf_off, size_t max_cmdbuf_size)
{
    pool->device           = device;
    pool->channel          = channel;
    pool->input_map_size   = input_map_size;
    pool->input_map_align  = input_map_align;
    pool->input_map_flags  = input_map_flags;
    pool->cmdbuf_off       = cmdbuf_off;
    pool->max_cmdbuf_size  = max_cmdbuf_size;
    pool->pool             = av_buffer_pool_init2(sizeof(AVEnvideoJob), pool,
                                                  envideo_job_alloc, NULL);
    if (!pool->pool)
        return AVERROR(ENOMEM);

    return 0;
}

int av_envideo_job_pool_uninit(AVEnvideoJobPool *pool) {
    av_buffer_pool_uninit(&pool->pool);
    return 0;
}

AVBufferRef *av_envideo_job_pool_get(AVEnvideoJobPool *pool, bool *new_buffer) {
    AVBufferRef *job = av_buffer_pool_get(pool->pool);
    if (!job)
        return NULL;

    if (pool->new_job) {
        pool->new_job = false;
        if (new_buffer)
            *new_buffer = true;
    }

    return job;
}

int av_envideo_job_realloc(AVEnvideoJobPool *pool, AVEnvideoJob *job, size_t size, size_t align) {
    int err;

    err = envideo_map_realloc(job->input_map, size, align);
    if (err < 0)
        return err;

    err = envideo_cmdbuf_add_memory(job->cmdbuf, job->input_map,
                                    pool->cmdbuf_off, pool->max_cmdbuf_size);
    if (err < 0)
        return err;

    return 0;
}
