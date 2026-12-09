/*
 * Shared code of the envideo (Tegra X1 NVENC) encoders
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/*
 * The engine takes one job per picture: a picture set-up block in NVIDIA's documented
 * layout (nvenc_drv.h, interface 5.0 on the Tegra X1), buffer methods for the input,
 * reconstruction, references, status and bitstream, and EXECUTE. Jobs go to the engine
 * through envideo with relocations only (tegra-drm gives user space no device addresses).
 * The codec files fill the set-up and write the parameter sets; this file owns the buffers,
 * the submission and the status. GOP and reference bookkeeping is hw_base_encode's.
 */

#include <envideo/classes/nvenc_drv.h>

#include "libavutil/mem.h"

#include "encode.h"
#include "envideo_encode.h"

#define CMDBUF_OFF   FF_ENVIDEO_ENC_SETUP_SIZE
#define JOB_MAP_SIZE (FF_ENVIDEO_ENC_SETUP_SIZE + FF_ENVIDEO_ENC_CMDBUF_SIZE)
#define STATUS_SIZE  (2 << 20)   /* the firmware writes per-slice data after the picture's */
#define RC_BUF_SIZE  (256 << 10)

EnvideoMap *ff_envideo_encode_new_map(FFEnvideoEncodeContext *ctx, size_t size)
{
    EnvideoMap *m;
    if (envideo_map_create(ctx->device, &m, size, ENVIDEO_MAP_ALIGN,
                           EnvideoMap_CpuWriteCombine | EnvideoMap_GpuUncacheable |
                           EnvideoMap_LocationDevice  | EnvideoMap_UsageFramebuffer) < 0)
        return NULL;
    if (envideo_map_pin(m, ctx->channel) < 0) {
        envideo_map_destroy(m);
        return NULL;
    }
    memset(envideo_map_get_cpu_addr(m), 0, size);
    return m;
}

void ff_envideo_encode_free_map(EnvideoMap **m)
{
    if (*m)
        envideo_map_destroy(*m);
    *m = NULL;
}

static int envideo_encode_init_picture(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    FFEnvideoEncodeContext *ctx = avctx->priv_data;
    FFEnvideoEncodePicture *priv = pic->priv;
    bool new_buffer;

    priv->job_ref = av_envideo_job_pool_get(&ctx->pool, &new_buffer);
    if (!priv->job_ref)
        return AVERROR(ENOMEM);
    if (ctx->nb_spare) {
        ctx->nb_spare--;
        priv->status    = ctx->spare[ctx->nb_spare].status;
        priv->bitstream = ctx->spare[ctx->nb_spare].bitstream;
        priv->recon     = ctx->spare[ctx->nb_spare].recon;
        /* the status is read only after the job's fence, but start it clean */
        memset(envideo_map_get_cpu_addr(priv->status), 0, STATUS_SIZE);
    } else {
        priv->status    = ff_envideo_encode_new_map(ctx, STATUS_SIZE);
        priv->bitstream = ff_envideo_encode_new_map(ctx, ctx->bitstream_size);
        priv->recon     = ff_envideo_encode_new_map(ctx, ctx->recon_size);
    }
    if (!priv->status || !priv->bitstream || !priv->recon)
        return AVERROR(ENOMEM);
    return ctx->codec->init_picture ? ctx->codec->init_picture(avctx, pic) : 0;
}

static int envideo_encode_issue(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    FFEnvideoEncodeContext *ctx = avctx->priv_data;
    FFEnvideoEncodePicture *priv = pic->priv;
    AVEnvideoJob            *job = (AVEnvideoJob *)priv->job_ref->data;
    const AVFrame           *in  = pic->input_image;
    AVEnvideoFrame      *evframe = (AVEnvideoFrame *)in->buf[0]->data;
    EnvideoCmdbuf *cb = job->cmdbuf;
    int is_p = pic->type == FF_HW_PICTURE_TYPE_P;

    if (is_p && (!pic->refs[0][0] || !pic->refs[0][0]->priv))
        return AVERROR_BUG;
    if (envideo_map_pin(evframe->map, ctx->channel) < 0)
        return AVERROR(EIO);

    ctx->codec->fill_setup(avctx, pic, envideo_map_get_cpu_addr(job->input_map),
                           evframe, in->linesize[0]);

#define VAL(m, v)    do { if (envideo_cmdbuf_push_value(cb, m, v) < 0) return AVERROR(EIO); } while (0)
#define REL(m, t, o) do { if (envideo_cmdbuf_push_reloc(cb, m, t, o, EnvideoRelocType_Default, 8) < 0) \
                              return AVERROR(EIO); } while (0)
    if (envideo_cmdbuf_clear(cb) < 0)
        return AVERROR(EIO);
    /*
     * The frame's last writer, e.g. a VIC upload, may still be running: start reading it
     * only once that job is done.
     */
    if (evframe->fence && (envideo_cmdbuf_begin(cb, EnvideoEngine_Host) < 0 ||
                           envideo_cmdbuf_wait_fence(cb, evframe->fence) < 0 ||
                           envideo_cmdbuf_end(cb) < 0))
        return AVERROR(EIO);
    if (envideo_cmdbuf_begin(cb, EnvideoEngine_Nvenc) < 0)
        return AVERROR(EIO);
    VAL(NVENC_SET_APPLICATION_ID, ctx->codec->app_id);
    VAL(NVENC_SET_CONTROL_PARAMS, ctx->codec->control_params(avctx, pic));
    VAL(NVENC_SET_PICTURE_INDEX, (uint32_t)pic->encode_order);
    REL(NVENC_SET_IN_DRV_PIC_SETUP, job->input_map, 0);
    REL(NVENC_SET_IN_RCDATA,        ctx->rcdata, 0);
    REL(NVENC_SET_OUT_ENC_STATUS,   priv->status, 0);
    REL(NVENC_SET_OUT_BITSTREAM,    priv->bitstream, 0);
    REL(NVENC_SET_IOHISTORY,        ctx->history, 0);
    REL(NVENC_SET_IO_RC_PROCESS,    ctx->rc_process, 0);
    REL(NVENC_SET_OUT_COLOC_DATA,   ctx->coloc, 0);
    REL(NVENC_SET_OUT_REF_PIC_LUMA, priv->recon, 0);
    if (is_p) {
        /* reference slot 0; its chroma follows from the reference surface configuration */
        FFEnvideoEncodePicture *ref = pic->refs[0][0]->priv;
        REL(NVENC_SET_IN_REF_PIC_LUMA(0), ref->recon, 0);
    }
    /*
     * Motion-estimation predictors: a P picture stalls a few macroblocks in without them
     * (H.264, runs s8-s12); the H.265 code takes them on every picture.
     */
    if (is_p || ctx->codec->mepred_on_every_picture) {
        REL(NVENC_SET_IN_MEPRED,  ctx->mepred[ctx->mepred_cur], 0);
        REL(NVENC_SET_OUT_MEPRED, ctx->mepred[ctx->mepred_cur ^ 1], 0);
        ctx->mepred_cur ^= 1;
    }
    REL(NVENC_SET_IN_CUR_PIC,          evframe->map, 0);
    REL(NVENC_SET_IN_CUR_PIC_CHROMA_U, evframe->map, in->data[1] - in->data[0]);
    if (ctx->codec->push_methods) {
        int err = ctx->codec->push_methods(avctx, pic, cb);
        if (err < 0)
            return err;
    }
    VAL(NVENC_EXECUTE, NVENC_EXECUTE_AWAKEN);
#undef VAL
#undef REL
    if (envideo_cmdbuf_end(cb) < 0 || envideo_channel_submit(ctx->channel, cb, &priv->fence) < 0)
        return AVERROR(EIO);
    /* the next writer of this frame (e.g. an upload into it from the pool) waits for us */
    evframe->fence = priv->fence;
    return 0;
}

static int envideo_encode_output(AVCodecContext *avctx, FFHWBaseEncodePicture *pic, AVPacket *pkt)
{
    FFEnvideoEncodeContext *ctx = avctx->priv_data;
    FFEnvideoEncodePicture *priv = pic->priv;
    /* every codec's status starts this way: picture_index (method 0x704), error, bits */
    const nvenc_pic_stat_s *stat = envideo_map_get_cpu_addr(priv->status);
    uint8_t headers[512];
    size_t hlen = 0, bytes;
    int err, filler = 0;

    if (envideo_fence_wait(ctx->device, priv->fence, 2000000) < 0) {
        av_log(avctx, AV_LOG_ERROR, "Picture %"PRId64" did not complete.\n", pic->encode_order);
        return AVERROR(EIO);
    }
    /* the engine is done: hw_base_encode may free the picture and finish the stream */
    pic->encode_complete = 1;
    if (ctx->codec->output) {
        err = ctx->codec->output(avctx, pic, pkt);
        if (err < 0)
            return err;
        return ff_hw_base_encode_set_output_property(&ctx->base, avctx, pic, pkt, 0);
    }
    if (stat->error_status != 2 || stat->ucode_error_status) {
        av_log(avctx, AV_LOG_ERROR, "Picture %"PRId64": firmware status %u, code 0x%x.\n",
               pic->encode_order, stat->error_status, stat->ucode_error_status);
        return AVERROR_EXTERNAL;
    }
    bytes = stat->total_bit_count / 8;
    av_log(avctx, AV_LOG_VERBOSE, "pic %"PRId64" type %s bits %u avgQP %d intra %u\n",
           pic->encode_order, ff_hw_base_encode_get_pictype_name(pic->type),
           stat->total_bit_count, stat->avgQP, stat->intra_mb_count);
    if (!bytes || bytes > ctx->bitstream_size)
        return AVERROR_EXTERNAL;
    if (ctx->codec->picture_done) {
        filler = ctx->codec->picture_done(avctx, pic, stat);
        if (filler < 0)
            return filler;
    }

    /* parameter sets before every IDR unless the caller takes them as extradata */
    if (pic->type == FF_HW_PICTURE_TYPE_IDR && ctx->codec->write_headers &&
        !(avctx->flags & AV_CODEC_FLAG_GLOBAL_HEADER)) {
        hlen = sizeof(headers);
        err = ctx->codec->write_headers(avctx, headers, &hlen);
        if (err < 0)
            return err;
    }
    err = ff_get_encode_buffer(avctx, pkt, hlen + bytes + filler, 0);
    if (err < 0)
        return err;
    memcpy(pkt->data, headers, hlen);
    memcpy(pkt->data + hlen, envideo_map_get_cpu_addr(priv->bitstream), bytes);
    if (filler)
        ctx->codec->write_filler(pkt->data + hlen + bytes, filler);
    return ff_hw_base_encode_set_output_property(&ctx->base, avctx, pic, pkt, 0);
}

static int envideo_encode_free_picture(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    FFEnvideoEncodeContext *ctx = avctx->priv_data;
    FFEnvideoEncodePicture *priv = pic->priv;
    if (!priv)
        return 0;
    if (ctx->codec->free_picture)
        ctx->codec->free_picture(avctx, pic);
    av_buffer_unref(&priv->job_ref);
    if (priv->status && priv->bitstream && priv->recon &&
        ctx->nb_spare < FF_ARRAY_ELEMS(ctx->spare)) {
        ctx->spare[ctx->nb_spare].status    = priv->status;
        ctx->spare[ctx->nb_spare].bitstream = priv->bitstream;
        ctx->spare[ctx->nb_spare].recon     = priv->recon;
        ctx->nb_spare++;
        priv->status = priv->bitstream = priv->recon = NULL;
    }
    ff_envideo_encode_free_map(&priv->status);
    ff_envideo_encode_free_map(&priv->bitstream);
    ff_envideo_encode_free_map(&priv->recon);
    return 0;
}

int ff_envideo_encode_receive_packet(AVCodecContext *avctx, AVPacket *pkt)
{
    FFEnvideoEncodeContext *ctx = avctx->priv_data;
    return ff_hw_base_encode_receive_packet(&ctx->base, avctx, pkt);
}

int ff_envideo_encode_init(AVCodecContext *avctx, const FFEnvideoEncodeType *codec,
                           int coded_width, int coded_height,
                           int mepred_units, int mepred_rows)
{
    FFEnvideoEncodeContext *ctx = avctx->priv_data;
    FFHWBaseEncodeContext *base = &ctx->base;
    AVEnvideoDeviceContext *hwctx;
    int mbs_w = coded_width / 16, mbs_h = coded_height / 16;
    int err;

    ctx->codec = codec;
    ctx->op = (FFHWEncodePictureOperation) {
        .priv_size = sizeof(FFEnvideoEncodePicture) + codec->picture_priv_size,
        .init      = &envideo_encode_init_picture,
        .issue     = &envideo_encode_issue,
        .output    = &envideo_encode_output,
        .free      = &envideo_encode_free_picture,
    };

    err = ff_hw_base_encode_init(avctx, base);
    if (err < 0)
        return err;
    base->op = &ctx->op;
    if (base->input_frames->format != AV_PIX_FMT_ENVIDEO ||
        base->input_frames->sw_format != AV_PIX_FMT_NV12) {
        av_log(avctx, AV_LOG_ERROR, "Input must be envideo NV12 frames.\n");
        return AVERROR(EINVAL);
    }
    hwctx = base->device->hwctx;
    ctx->device = hwctx->device;
    if (envideo_channel_create(ctx->device, &ctx->channel, EnvideoEngine_Nvenc) < 0) {
        av_log(avctx, AV_LOG_ERROR, "No NVENC channel (kernel driver or firmware missing).\n");
        return AVERROR(ENODEV);
    }
    if (av_envideo_job_pool_init(&ctx->pool, ctx->device, ctx->channel, JOB_MAP_SIZE,
                                 ENVIDEO_MAP_ALIGN,
                                 EnvideoMap_CpuWriteCombine | EnvideoMap_GpuUncacheable |
                                 EnvideoMap_LocationDevice  | EnvideoMap_UsageCmdbuf,
                                 CMDBUF_OFF, FF_ENVIDEO_ENC_CMDBUF_SIZE) < 0)
        return AVERROR(ENOMEM);
    ctx->pool_ready = 1;

    ctx->coded_width     = coded_width;
    ctx->coded_height    = coded_height;
    ctx->recon_pitch     = coded_width;
    ctx->recon_luma_size = FFALIGN((size_t)ctx->recon_pitch * coded_height, 256);
    ctx->recon_size      = ctx->recon_luma_size + (size_t)ctx->recon_pitch * FFALIGN(coded_height / 2, 16);
    /* raw 4:2:0 size bounds a picture at sane QPs; at least the probe's 1 MiB */
    ctx->bitstream_size  = FFMAX(1 << 20, FFALIGN((size_t)coded_width * coded_height * 3 / 2, 4096));
    /* 192 bytes per macroblock for one row more than the picture (at least 256 KiB) */
    ctx->history_size    = FFMAX((size_t)RC_BUF_SIZE, FFALIGN((size_t)192 * mbs_w * (mbs_h + 1), 4096));

    ctx->history    = ff_envideo_encode_new_map(ctx, ctx->history_size);
    ctx->rc_process = ff_envideo_encode_new_map(ctx, RC_BUF_SIZE);
    ctx->rcdata     = ff_envideo_encode_new_map(ctx, RC_BUF_SIZE);
    ctx->coloc      = ff_envideo_encode_new_map(ctx, FFMAX((size_t)mbs_w * (mbs_h + 1) * 64, (size_t)RC_BUF_SIZE));
    /* 4 bytes per unit of a row (rounded up to 4) for one row more than the picture */
    for (int i = 0; i < 2; i++)
        ctx->mepred[i] = ff_envideo_encode_new_map(ctx, FFMAX((size_t)FFALIGN(mepred_units, 4) *
                                                              (mepred_rows + 1) * 4, 4096));
    if (!ctx->history || !ctx->rc_process || !ctx->rcdata || !ctx->coloc ||
        !ctx->mepred[0] || !ctx->mepred[1])
        return AVERROR(ENOMEM);

    /* P pictures with one reference, no B (the Tegra X1 NVENC has none) */
    return ff_hw_base_init_gop_structure(base, avctx, 1, 0, 0, 0);
}

int ff_envideo_encode_write_extradata(AVCodecContext *avctx, size_t max_len)
{
    FFEnvideoEncodeContext *ctx = avctx->priv_data;
    size_t len = max_len;
    int err;

    if (!(avctx->flags & AV_CODEC_FLAG_GLOBAL_HEADER) || !ctx->codec->write_headers)
        return 0;
    avctx->extradata = av_mallocz(max_len + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!avctx->extradata)
        return AVERROR(ENOMEM);
    err = ctx->codec->write_headers(avctx, avctx->extradata, &len);
    if (err < 0)
        return err;
    avctx->extradata_size = len;
    return 0;
}

int ff_envideo_encode_close(AVCodecContext *avctx)
{
    FFEnvideoEncodeContext *ctx = avctx->priv_data;
    FFHWBaseEncodePicture *pic, *next;

    /* ff_hw_base_encode_close() frees the pictures still queued (the
     * references among them) without the encoder's free callback, so
     * release their jobs and buffers here first, as vaapi_encode does.
     * A job left referenced keeps the whole job pool alive after close,
     * and with it the device's DRM file and the channels' syncpoints. */
    for (pic = ctx->base.pic_start; pic; pic = next) {
        next = pic->next;
        envideo_encode_free_picture(avctx, pic);
    }

    ff_hw_base_encode_close(&ctx->base);
    while (ctx->nb_spare > 0) {
        ctx->nb_spare--;
        ff_envideo_encode_free_map(&ctx->spare[ctx->nb_spare].status);
        ff_envideo_encode_free_map(&ctx->spare[ctx->nb_spare].bitstream);
        ff_envideo_encode_free_map(&ctx->spare[ctx->nb_spare].recon);
    }
    if (ctx->pool_ready)
        av_envideo_job_pool_uninit(&ctx->pool);
    ctx->pool_ready = 0;
    ff_envideo_encode_free_map(&ctx->history);
    ff_envideo_encode_free_map(&ctx->rc_process);
    ff_envideo_encode_free_map(&ctx->rcdata);
    ff_envideo_encode_free_map(&ctx->coloc);
    ff_envideo_encode_free_map(&ctx->mepred[0]);
    ff_envideo_encode_free_map(&ctx->mepred[1]);
    if (ctx->channel)
        envideo_channel_destroy(ctx->channel);
    ctx->channel = NULL;
    return 0;
}
