/*
 * H.264 encoding on NVENC through envideo (Tegra X1 / NVENC interface 5.0)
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
 * The engine codes the slices (slice headers included) from a picture set-up block in
 * NVIDIA's documented layout (nvenc_drv.h, interface 5.0 on the Tegra X1); this encoder
 * writes the parameter sets with CBS and leaves GOP and reference bookkeeping to
 * hw_base_encode, as the VAAPI and D3D12VA encoders do. Jobs go to the engine through
 * envideo with relocations only (tegra-drm gives user space no device addresses).
 *
 * Output: control params sub-frame mode 1 (SLICE_FLUSH). With this firmware a picture
 * completes only in a sub-frame mode that flushes the bitstream writer; in frame mode the
 * last 128-byte block is never written and the job never ends.
 */

#include <envideo/envideo.h>
#include <envideo/classes/nvenc_drv.h>

#include "libavutil/hwcontext_envideo.h"
#include "libavutil/internal.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"

#include "avcodec.h"
#include "cbs.h"
#include "cbs_h264.h"
#include "codec_internal.h"
#include "encode.h"
#include "h264.h"
#include "hw_base_encode.h"
#include "hw_base_encode_h264.h"
#include "hwconfig.h"

/* Methods of the NVENC class (open-gpu-doc clc5b7.h; the same offsets in clc9b7.h) */
#define NVENC_SET_APPLICATION_ID        0x200
#define   NVENC_APP_ID_H264             1
#define NVENC_EXECUTE                   0x300
#define   NVENC_EXECUTE_AWAKEN          (1u << 8)
#define NVENC_SET_IN_REF_PIC_LUMA(i)    (0x400 + 4 * (i))
#define NVENC_SET_IN_REF_PIC0_CHROMA    0x440
#define NVENC_SET_CONTROL_PARAMS        0x700
#define   NVENC_CTRL_CODEC_H264         3
#define   NVENC_CTRL_SUBFRAME_SLICE_FLUSH (1u << 17)
#define   NVENC_CTRL_RC_MODE(m)         ((uint32_t)(m) << 24)
#define NVENC_SET_PICTURE_INDEX         0x704
#define NVENC_SET_IN_RCDATA             0x70c
#define NVENC_SET_IN_DRV_PIC_SETUP      0x710
#define NVENC_SET_OUT_ENC_STATUS        0x718
#define NVENC_SET_OUT_BITSTREAM         0x71c
#define NVENC_SET_IOHISTORY             0x720
#define NVENC_SET_IO_RC_PROCESS         0x724
#define NVENC_SET_OUT_COLOC_DATA        0x72c
#define NVENC_SET_OUT_REF_PIC_LUMA      0x730
#define NVENC_SET_IN_CUR_PIC            0x734
#define NVENC_SET_IN_MEPRED             0x738
#define NVENC_SET_OUT_MEPRED            0x73c
#define NVENC_SET_IN_CUR_PIC_CHROMA_U   0x740

/* Interface 5.0: the Tegra X1 firmware rejects other magics (status code 0x20) */
#define NVENC_H264_MAGIC_5_0            0xd0b70006

/* One job map: picture set-up and its control blocks, then the command buffer */
#define SETUP_OFF_SLICE  512
#define SETUP_OFF_ME     (SETUP_OFF_SLICE + 128)
#define SETUP_OFF_MD     (SETUP_OFF_ME + 192)
#define SETUP_OFF_Q      (SETUP_OFF_MD + 128)
#define SETUP_SIZE       4096
#define CMDBUF_OFF       SETUP_SIZE
#define CMDBUF_SIZE      4096
#define JOB_MAP_SIZE     (CMDBUF_OFF + CMDBUF_SIZE)

#define STATUS_SIZE      (2 << 20)   /* as in the probe; the firmware writes per-slice data after the picture's */
#define HISTORY_SIZE     (256 << 10)
#define RC_BUF_SIZE      (256 << 10)

typedef struct EnvideoEncodePicture {
    AVBufferRef  *job_ref;           /* AVEnvideoJob: set-up + command buffer */
    EnvideoMap   *status;
    EnvideoMap   *bitstream;
    EnvideoMap   *recon;             /* reconstructed picture, 16x16-tiled, luma then chroma */
    EnvideoFence  fence;
    int           frame_num;
    int           idr_pic_id;
} EnvideoEncodePicture;

typedef struct EnvideoEncodeH264Context {
    FFHWBaseEncodeContext base;      /* must be first */

    /* options */
    int qp;
    /*
     * Firmware rate control, an option for measuring the engine's own rate control:
     * mode 1-3 (0 = constant QP), per-row QP, the unit of R/Ravg (0 = bits per
     * pixel, 1 = bits per macroblock, per picture), the expected bits per pixel at QP scale 1
     * that seeds the complexity estimates, and the I/P size ratio.
     */
    int fw_rc, fw_rc_rows, fw_rc_unit, isize_ratio;
    double init_bpp;
    int profile;
    int level;

    FFHWBaseEncodeH264 units;
    CodedBitstreamContext *cbc;
    CodedBitstreamFragment au;

    EnvideoDevice  *device;
    EnvideoChannel *channel;
    AVEnvideoJobPool pool;
    int pool_ready;

    /* shared by every picture of the stream */
    EnvideoMap *history, *rc_process, *rcdata, *coloc;
    /*
     * Motion-estimation predictors, written by one P picture and read by the next: without
     * them a P picture stalls a few macroblocks in (runs s8-s12 on the Tegra X1).
     */
    EnvideoMap *mepred[2];
    int mepred_cur;

    int mb_width, mb_height;
    int recon_pitch;
    size_t recon_luma_size, recon_size, bitstream_size;
    int frame_num, idr_pic_id;
} EnvideoEncodeH264Context;

static EnvideoMap *envideo_encode_new_map(AVCodecContext *avctx, size_t size)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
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

static void envideo_encode_free_map(EnvideoMap **m)
{
    if (*m)
        envideo_map_destroy(*m);
    *m = NULL;
}

/* SPS/PPS as CBS writes them; the set-up's sps_data/pps_data are derived from these */
static int envideo_encode_h264_write_headers(AVCodecContext *avctx, uint8_t *data, size_t *len)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    CodedBitstreamFragment *au = &ctx->au;
    int err;

    err = ff_cbs_insert_unit_content(au, -1, H264_NAL_SPS, &ctx->units.raw_sps, NULL);
    if (err < 0)
        goto fail;
    err = ff_cbs_insert_unit_content(au, -1, H264_NAL_PPS, &ctx->units.raw_pps, NULL);
    if (err < 0)
        goto fail;
    err = ff_cbs_write_fragment_data(ctx->cbc, au);
    if (err < 0)
        goto fail;
    if (au->data_size > *len) {
        err = AVERROR(ENOSPC);
        goto fail;
    }
    memcpy(data, au->data, au->data_size);
    *len = au->data_size;
fail:
    ff_cbs_fragment_reset(au);
    return err;
}

/*
 * Firmware picture-level rate control (modes 1-3), field meanings from NVIDIA's public
 * nvenc_drv.h; the units of R/Ravg are what rcsweep measures (fw_rc_unit).
 */
static void envideo_encode_h264_fill_rc(AVCodecContext *avctx, nvenc_h264_rc_s *rc)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    double fps   = avctx->framerate.num > 0 ? av_q2d(avctx->framerate) : 30.0;
    double units = ctx->fw_rc_unit ? (double)ctx->mb_width * ctx->mb_height
                                   : (double)avctx->width * avctx->height;
    int64_t rate = avctx->bit_rate > 0 ? avctx->bit_rate : 2000000;
    int64_t peak = avctx->rc_max_rate > rate ? avctx->rc_max_rate : rate;
    int64_t buf  = avctx->rc_buffer_size > 0 ? avctx->rc_buffer_size : rate;
    int qmin = avctx->qmin > 0 ? avctx->qmin : 1, qmax = avctx->qmax > 0 && avctx->qmax <= 51 ? avctx->qmax : 51;

    rc->hrd_type = 1;                                 /* VCL */
    for (int t = 0; t < 3; t++) {
        rc->minQP[t] = qmin;
        rc->maxQP[t] = qmax;
        rc->rhopbi[t] = 1u << 8;                      /* 1.0, 23.8 */
    }
    rc->maxQPD = 51;
    rc->baseQPD = 0;
    rc->framerate = (uint32_t)lrint(fps);
    rc->buffersize = rc->nal_cpb_size = rc->vcl_cpb_size = (uint32_t)FFMIN(buf, UINT32_MAX);
    rc->nal_bitrate = rc->vcl_bitrate = (uint32_t)FFMIN(peak, UINT32_MAX);
    rc->gop_length = avctx->gop_size > 0 ? avctx->gop_size : 0xffffffff;
    rc->Np = (uint32_t)FFMIN(avctx->gop_size > 0 ? avctx->gop_size : 1 << 20, 1 << 20) << 4;   /* 27.4 */
    rc->Ravg = (uint32_t)lrint(rate * 256.0 / (fps * units));
    rc->R    = (uint32_t)lrint(peak * 256.0 / (fps * units));
    rc->ab_alpha = ctx->qp;
    rc->iSizeRatioX = ctx->isize_ratio;
    rc->iSizeRatioY = 1;
}

static void envideo_encode_h264_fill_setup(AVCodecContext *avctx, FFHWBaseEncodePicture *pic,
                                           uint8_t *base, const AVEnvideoFrame *in, int in_pitch)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    EnvideoEncodePicture    *priv = pic->priv;
    const H264RawSPS *sps = &ctx->units.raw_sps;
    const H264RawPPS *pps = &ctx->units.raw_pps;
    nvenc_h264_drv_pic_setup_s *s  = (void *)base;
    nvenc_h264_slice_control_s *sl = (void *)(base + SETUP_OFF_SLICE);
    nvenc_h264_md_control_s    *md = (void *)(base + SETUP_OFF_MD);
    nvenc_h264_pic_control_s   *pc = &s->pic_control;
    int is_p = pic->type == FF_HW_PICTURE_TYPE_P;
    int qp   = ctx->qp;

    memset(base, 0, SETUP_SIZE);
    s->magic = NVENC_H264_MAGIC_5_0;

    /* input: NV12 as the envideo frame lays it out (block-linear, or pitch-linear) */
    s->input_cfg.frame_width_minus1  = avctx->width  - 1;
    s->input_cfg.frame_height_minus1 = avctx->height - 1;
    s->input_cfg.sfc_pitch           = in_pitch;
    s->input_cfg.sfc_pitch_chroma    = in_pitch;
    s->input_cfg.tiled_16x16         = 0;
    s->input_cfg.block_height        = in->is_pitch ? 0 : ff_ctz(in->gob_height);
    s->input_cfg.memory_mode         = 0;   /* semi-planar */

    /* reconstruction and references: 16x16-tiled, luma then chroma in one buffer */
    s->refpic_cfg = s->input_cfg;
    s->refpic_cfg.sfc_pitch = s->refpic_cfg.sfc_pitch_chroma = ctx->recon_pitch;
    s->refpic_cfg.tiled_16x16 = 1;
    s->refpic_cfg.block_height = 0;
    s->refpic_cfg.chroma_top_frm_offset = ctx->recon_luma_size / 256;
    s->outputpic_cfg = s->refpic_cfg;

    s->sps_data.profile_idc       = sps->profile_idc;
    s->sps_data.level_idc         = sps->level_idc;
    s->sps_data.chroma_format_idc = sps->chroma_format_idc;
    s->sps_data.pic_order_cnt_type = sps->pic_order_cnt_type;
    s->sps_data.log2_max_frame_num_minus4 = sps->log2_max_frame_num_minus4;
    s->sps_data.log2_max_pic_order_cnt_lsb_minus4 = sps->log2_max_pic_order_cnt_lsb_minus4;
    s->sps_data.frame_mbs_only    = sps->frame_mbs_only_flag;

    s->pps_data.pic_param_set_id  = pps->pic_parameter_set_id;
    s->pps_data.entropy_coding_mode_flag = pps->entropy_coding_mode_flag;
    s->pps_data.num_ref_idx_l0_active_minus1 = pps->num_ref_idx_l0_default_active_minus1;
    s->pps_data.pic_init_qp_minus26 = pps->pic_init_qp_minus26;
    s->pps_data.chroma_qp_index_offset = pps->chroma_qp_index_offset;
    s->pps_data.second_chroma_qp_index_offset = pps->second_chroma_qp_index_offset;
    s->pps_data.constrained_intra_pred_flag = pps->constrained_intra_pred_flag;
    s->pps_data.deblocking_filter_control_present_flag = pps->deblocking_filter_control_present_flag;
    s->pps_data.transform_8x8_mode_flag = pps->transform_8x8_mode_flag;
    s->pps_data.pic_order_present_flag = pps->bottom_field_pic_order_in_frame_present_flag;

    s->rate_control.QP[0] = s->rate_control.QP[1] = s->rate_control.QP[2] = qp;
    s->rate_control.maxQP[0] = s->rate_control.maxQP[1] = s->rate_control.maxQP[2] = 51;
    s->rate_control.gop_length = 0xffffffff;
    if (ctx->fw_rc)
        envideo_encode_h264_fill_rc(avctx, &s->rate_control);

    pc->slice_control_offset = SETUP_OFF_SLICE;
    pc->me_control_offset    = SETUP_OFF_ME;
    pc->md_control_offset    = SETUP_OFF_MD;
    pc->q_control_offset     = SETUP_OFF_Q;
    pc->hist_buf_size        = HISTORY_SIZE;
    pc->bitstream_buf_size   = ctx->bitstream_size;
    pc->pic_type             = pic->type == FF_HW_PICTURE_TYPE_IDR ? 3 :
                               pic->type == FF_HW_PICTURE_TYPE_I   ? 2 : 0;
    pc->ref_pic_flag         = pic->is_reference;
    pc->frame_num            = priv->frame_num;
    pc->idr_pic_id           = priv->idr_pic_id;
    pc->slice_mode           = 1;   /* static slices from the control array */
    pc->e4byteStartCode      = 1;
    pc->base_view            = 1;
    pc->mpec_threshold       = ctx->mb_width;
    memset(pc->l0, -1, sizeof(pc->l0));
    memset(pc->l1, -1, sizeof(pc->l1));
    if (is_p) {
        pc->l0[0]          = 0;     /* reference slot 0: methods 0x400/0x440 */
        pc->temp_dist_l0[0] = 1;
    }

    sl->num_mb       = ctx->mb_width * ctx->mb_height;
    sl->qp_avr       = qp;
    sl->qp_slice_max = 51;
    sl->force_intra  = !is_p;

    md->intra_luma4x4_mode_enable   = 0x1ff;
    md->intra_luma16x16_mode_enable = 0xf;
    md->intra_chroma_mode_enable    = 0xf;
    md->ip_search_mode              = pps->transform_8x8_mode_flag ? 0x7 : 0x5;
    md->early_intra_mode_control    = 3;
    if (is_p) {
        md->l0_part_16x16_enable = md->l0_part_16x8_enable = 1;
        md->l0_part_8x16_enable  = md->l0_part_8x8_enable  = 1;
        md->pskip_enable  = 1;
        md->mv_cost_enable = 1;
    }
}

static int envideo_encode_h264_init_picture(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    EnvideoEncodePicture    *priv = pic->priv;
    bool new_buffer;

    priv->job_ref = av_envideo_job_pool_get(&ctx->pool, &new_buffer);
    if (!priv->job_ref)
        return AVERROR(ENOMEM);
    priv->status    = envideo_encode_new_map(avctx, STATUS_SIZE);
    priv->bitstream = envideo_encode_new_map(avctx, ctx->bitstream_size);
    priv->recon     = envideo_encode_new_map(avctx, ctx->recon_size);
    if (!priv->status || !priv->bitstream || !priv->recon)
        return AVERROR(ENOMEM);

    if (pic->type == FF_HW_PICTURE_TYPE_IDR) {
        ctx->frame_num = 0;
        priv->idr_pic_id = ctx->idr_pic_id++ & 0xffff;
    }
    priv->frame_num = ctx->frame_num;
    if (pic->is_reference)
        ctx->frame_num = (ctx->frame_num + 1) &
                         ((1 << (ctx->units.raw_sps.log2_max_frame_num_minus4 + 4)) - 1);
    return 0;
}

static int envideo_encode_h264_issue(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    EnvideoEncodePicture    *priv = pic->priv;
    AVEnvideoJob             *job = (AVEnvideoJob *)priv->job_ref->data;
    const AVFrame            *in  = pic->input_image;
    const AVEnvideoFrame *evframe = (const AVEnvideoFrame *)in->buf[0]->data;
    EnvideoMap          *in_map   = evframe->map;
    uint32_t chroma_off = in->data[1] - in->data[0];
    EnvideoCmdbuf *cb = job->cmdbuf;
    int err;

    if (pic->type == FF_HW_PICTURE_TYPE_P && (!pic->refs[0][0] || !pic->refs[0][0]->priv))
        return AVERROR_BUG;

    err = envideo_map_pin(in_map, ctx->channel);
    if (err < 0)
        return AVERROR(EIO);

    envideo_encode_h264_fill_setup(avctx, pic, envideo_map_get_cpu_addr(job->input_map),
                                   evframe, in->linesize[0]);

#define VAL(m, v)    do { if (envideo_cmdbuf_push_value(cb, m, v) < 0) return AVERROR(EIO); } while (0)
#define REL(m, t, o) do { if (envideo_cmdbuf_push_reloc(cb, m, t, o, EnvideoRelocType_Default, 8) < 0) \
                              return AVERROR(EIO); } while (0)
    if (envideo_cmdbuf_clear(cb) < 0 || envideo_cmdbuf_begin(cb, EnvideoEngine_Nvenc) < 0)
        return AVERROR(EIO);
    VAL(NVENC_SET_APPLICATION_ID, NVENC_APP_ID_H264);
    VAL(NVENC_SET_CONTROL_PARAMS, NVENC_CTRL_CODEC_H264 | NVENC_CTRL_SUBFRAME_SLICE_FLUSH |
                                  NVENC_CTRL_RC_MODE(ctx->fw_rc ? ctx->fw_rc | (ctx->fw_rc_rows ? 0x10 : 0) : 0));
    VAL(NVENC_SET_PICTURE_INDEX, (uint32_t)pic->encode_order);
    REL(NVENC_SET_IN_DRV_PIC_SETUP, job->input_map, 0);
    REL(NVENC_SET_IN_RCDATA,        ctx->rcdata, 0);
    REL(NVENC_SET_OUT_ENC_STATUS,   priv->status, 0);
    REL(NVENC_SET_OUT_BITSTREAM,    priv->bitstream, 0);
    REL(NVENC_SET_IOHISTORY,        ctx->history, 0);
    REL(NVENC_SET_IO_RC_PROCESS,    ctx->rc_process, 0);
    REL(NVENC_SET_OUT_COLOC_DATA,   ctx->coloc, 0);
    REL(NVENC_SET_OUT_REF_PIC_LUMA, priv->recon, 0);
    if (pic->type == FF_HW_PICTURE_TYPE_P) {
        EnvideoEncodePicture *ref = pic->refs[0][0]->priv;
        REL(NVENC_SET_IN_REF_PIC_LUMA(0),   ref->recon, 0);
        REL(NVENC_SET_IN_REF_PIC0_CHROMA,   ref->recon, ctx->recon_luma_size);
        REL(NVENC_SET_IN_MEPRED,  ctx->mepred[ctx->mepred_cur], 0);
        REL(NVENC_SET_OUT_MEPRED, ctx->mepred[ctx->mepred_cur ^ 1], 0);
        ctx->mepred_cur ^= 1;
    }
    REL(NVENC_SET_IN_CUR_PIC,          in_map, 0);
    REL(NVENC_SET_IN_CUR_PIC_CHROMA_U, in_map, chroma_off);
    VAL(NVENC_EXECUTE, NVENC_EXECUTE_AWAKEN);
#undef VAL
#undef REL
    if (envideo_cmdbuf_end(cb) < 0 || envideo_channel_submit(ctx->channel, cb, &priv->fence) < 0)
        return AVERROR(EIO);
    return 0;
}

static int envideo_encode_h264_output(AVCodecContext *avctx, FFHWBaseEncodePicture *pic,
                                      AVPacket *pkt)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    EnvideoEncodePicture    *priv = pic->priv;
    /* the status starts with picture_index, the value of method 0x704 */
    const nvenc_pic_stat_s *stat = envideo_map_get_cpu_addr(priv->status);
    uint8_t headers[256];
    size_t hlen = 0, bytes;
    int err;

    if (envideo_fence_wait(ctx->device, priv->fence, 2000000) < 0) {
        av_log(avctx, AV_LOG_ERROR, "Picture %"PRId64" did not complete.\n", pic->encode_order);
        return AVERROR(EIO);
    }
    /*
     * The engine is done with the picture: hw_base_encode may now free it (and, at the end
     * of the stream, stop waiting for it), as the VAAPI and D3D12VA backends do after their wait.
     */
    pic->encode_complete = 1;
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

    /* parameter sets before every IDR unless the caller takes them as extradata */
    if (pic->type == FF_HW_PICTURE_TYPE_IDR && !(avctx->flags & AV_CODEC_FLAG_GLOBAL_HEADER)) {
        hlen = sizeof(headers);
        err = envideo_encode_h264_write_headers(avctx, headers, &hlen);
        if (err < 0)
            return err;
    }
    err = ff_get_encode_buffer(avctx, pkt, hlen + bytes, 0);
    if (err < 0)
        return err;
    memcpy(pkt->data, headers, hlen);
    memcpy(pkt->data + hlen, envideo_map_get_cpu_addr(priv->bitstream), bytes);

    return ff_hw_base_encode_set_output_property(&ctx->base, avctx, pic, pkt, 0);
}

static int envideo_encode_h264_free_picture(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodePicture *priv = pic->priv;
    if (!priv)
        return 0;
    av_buffer_unref(&priv->job_ref);
    envideo_encode_free_map(&priv->status);
    envideo_encode_free_map(&priv->bitstream);
    envideo_encode_free_map(&priv->recon);
    return 0;
}

static const FFHWEncodePictureOperation envideo_encode_h264_ops = {
    .priv_size = sizeof(EnvideoEncodePicture),
    .init      = &envideo_encode_h264_init_picture,
    .issue     = &envideo_encode_h264_issue,
    .output    = &envideo_encode_h264_output,
    .free      = &envideo_encode_h264_free_picture,
};

static int envideo_encode_h264_receive_packet(AVCodecContext *avctx, AVPacket *pkt)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    return ff_hw_base_encode_receive_packet(&ctx->base, avctx, pkt);
}

static int envideo_encode_h264_init_params(AVCodecContext *avctx)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    FFHWBaseEncodeH264Opts opts = { 0 };
    H264RawSPS *sps = &ctx->units.raw_sps;
    H264RawPPS *pps = &ctx->units.raw_pps;
    int err;

    opts.mb_width     = ctx->mb_width;
    opts.mb_height    = ctx->mb_height;
    opts.cabac        = 0;            /* CAVLC until CABAC is measured on this firmware */
    opts.fixed_qp_idr = ctx->qp;
    opts.bit_rate     = avctx->bit_rate;

    err = ff_hw_base_encode_init_params_h264(&ctx->base, avctx, &ctx->units, &opts);
    if (err < 0)
        return err;

    /*
     * What the engine's slice headers assume (runs s5-s10): Constrained Baseline, frame
     * pictures, POC type 2 (no B-frames), one reference, CAVLC, no 8x8 transform.
     */
    sps->profile_idc             = AV_PROFILE_H264_BASELINE;
    sps->constraint_set1_flag    = 1;
    sps->pic_order_cnt_type      = 2;
    sps->max_num_ref_frames      = 1;
    sps->frame_mbs_only_flag     = 1;
    pps->entropy_coding_mode_flag = 0;
    pps->transform_8x8_mode_flag  = 0;
    pps->num_ref_idx_l0_default_active_minus1 = 0;
    pps->num_ref_idx_l1_default_active_minus1 = 0;
    pps->pic_init_qp_minus26     = ctx->qp - 26;
    pps->deblocking_filter_control_present_flag = 1;
    return 0;
}

static av_cold int envideo_encode_h264_close(AVCodecContext *avctx)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;

    ff_hw_base_encode_close(&ctx->base);
    if (ctx->pool_ready)
        av_envideo_job_pool_uninit(&ctx->pool);
    envideo_encode_free_map(&ctx->history);
    envideo_encode_free_map(&ctx->rc_process);
    envideo_encode_free_map(&ctx->rcdata);
    envideo_encode_free_map(&ctx->coloc);
    envideo_encode_free_map(&ctx->mepred[0]);
    envideo_encode_free_map(&ctx->mepred[1]);
    if (ctx->channel)
        envideo_channel_destroy(ctx->channel);
    ctx->channel = NULL;
    ff_cbs_fragment_free(&ctx->au);
    ff_cbs_close(&ctx->cbc);
    return 0;
}

static av_cold int envideo_encode_h264_init(AVCodecContext *avctx)
{
    EnvideoEncodeH264Context *ctx = avctx->priv_data;
    FFHWBaseEncodeContext   *base = &ctx->base;
    AVEnvideoDeviceContext *hwctx;
    int err;

    if (avctx->width % 16 || avctx->height % 16) {
        /* cropping in the SPS comes with the size work (capability matrix) */
        av_log(avctx, AV_LOG_ERROR, "Width and height must be multiples of 16 for now.\n");
        return AVERROR(ENOSYS);
    }

    err = ff_hw_base_encode_init(avctx, base);
    if (err < 0)
        return err;
    base->op = &envideo_encode_h264_ops;
    if (base->input_frames->format != AV_PIX_FMT_ENVIDEO ||
        base->input_frames->sw_format != AV_PIX_FMT_NV12) {
        av_log(avctx, AV_LOG_ERROR, "Input must be envideo NV12 frames.\n");
        return AVERROR(EINVAL);
    }
    hwctx = base->device->hwctx;
    ctx->device = hwctx->device;

    err = envideo_channel_create(ctx->device, &ctx->channel, EnvideoEngine_Nvenc);
    if (err < 0) {
        av_log(avctx, AV_LOG_ERROR, "No NVENC channel (kernel driver or firmware missing).\n");
        return AVERROR(ENODEV);
    }
    err = av_envideo_job_pool_init(&ctx->pool, ctx->device, ctx->channel, JOB_MAP_SIZE,
                                   ENVIDEO_MAP_ALIGN,
                                   EnvideoMap_CpuWriteCombine | EnvideoMap_GpuUncacheable |
                                   EnvideoMap_LocationDevice  | EnvideoMap_UsageCmdbuf,
                                   CMDBUF_OFF, CMDBUF_SIZE);
    if (err < 0)
        return AVERROR(ENOMEM);
    ctx->pool_ready = 1;

    ctx->mb_width        = avctx->width  / 16;
    ctx->mb_height       = avctx->height / 16;
    ctx->recon_pitch     = FFALIGN(avctx->width, 16);
    ctx->recon_luma_size = FFALIGN((size_t)ctx->recon_pitch * avctx->height, 256);
    ctx->recon_size      = ctx->recon_luma_size + (size_t)ctx->recon_pitch * FFALIGN(avctx->height / 2, 16);
    /* the probe's 1 MiB at 320x240; raw 4:2:0 size bounds an intra picture at sane QPs */
    ctx->bitstream_size  = FFMAX(1 << 20, FFALIGN((size_t)avctx->width * avctx->height * 3 / 2, 4096));

    ctx->history    = envideo_encode_new_map(avctx, HISTORY_SIZE);
    ctx->rc_process = envideo_encode_new_map(avctx, RC_BUF_SIZE);
    ctx->rcdata     = envideo_encode_new_map(avctx, RC_BUF_SIZE);
    ctx->coloc      = envideo_encode_new_map(avctx, FFMAX((size_t)ctx->mb_width * ctx->mb_height * 64,
                                                          RC_BUF_SIZE));
    /* 4 bytes per macroblock of a row (rounded up to 4) for one row more than the picture */
    for (int i = 0; i < 2; i++)
        ctx->mepred[i] = envideo_encode_new_map(avctx, FFMAX((size_t)FFALIGN(ctx->mb_width, 4) *
                                                             (ctx->mb_height + 1) * 4, 4096));
    if (!ctx->history || !ctx->rc_process || !ctx->rcdata || !ctx->coloc ||
        !ctx->mepred[0] || !ctx->mepred[1])
        return AVERROR(ENOMEM);

    /*
     * Persistent RC state (method 0x724), as NVIDIA's public header says to start a stream:
     * zero, VBR fullness 0, complexities 16 x the expected bits per pixel at QP scale 1.
     */
    if (ctx->fw_rc) {
        nvenc_persistent_state_s *ps = envideo_map_get_cpu_addr(ctx->rc_process);
        int32_t w = (int32_t)(ctx->init_bpp * 16);
        memset(ps, 0, sizeof(*ps));
        ps->Bavg = 0;
        for (int i = 0; i < 3; i++) {
            ps->Wpbi[i] = w;
            for (int t = 0; t < 3; t++)
                ps->Whist[i][t] = w;
        }
    }

    /* P pictures with one reference, no B (the T210 NVENC has none) */
    err = ff_hw_base_init_gop_structure(base, avctx, 1, 0, 0, 0);
    if (err < 0)
        return err;

    err = ff_cbs_init(&ctx->cbc, AV_CODEC_ID_H264, avctx);
    if (err < 0)
        return err;
    err = envideo_encode_h264_init_params(avctx);
    if (err < 0)
        return err;

    if (avctx->flags & AV_CODEC_FLAG_GLOBAL_HEADER) {
        size_t len = 256;
        avctx->extradata = av_mallocz(len + AV_INPUT_BUFFER_PADDING_SIZE);
        if (!avctx->extradata)
            return AVERROR(ENOMEM);
        err = envideo_encode_h264_write_headers(avctx, avctx->extradata, &len);
        if (err < 0)
            return err;
        avctx->extradata_size = len;
    }
    return 0;
}

#define OFFSET(x) offsetof(EnvideoEncodeH264Context, x)
#define FLAGS (AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM)
static const AVOption envideo_encode_h264_options[] = {
    /* hw_base_encode's common options, minus b_depth: this engine has no B-frames */
    { "idr_interval", "Distance (in I-frames) between key frames",
      OFFSET(base.idr_interval), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, INT_MAX, FLAGS },
    { "async_depth", "Pictures in flight on the engine",
      OFFSET(base.async_depth), AV_OPT_TYPE_INT, { .i64 = 2 }, 1, MAX_ASYNC_DEPTH, FLAGS },
    { "qp", "Constant QP (I and P)", OFFSET(qp), AV_OPT_TYPE_INT, { .i64 = 26 }, 0, 51, FLAGS },
    /* firmware rate control, for measurement only (not a supported mode yet) */
    { "fw_rc", "Firmware RC mode (0 constant QP, 1-3 picture-level)", OFFSET(fw_rc), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 3, FLAGS },
    { "fw_rc_rows", "Firmware per-row QP (RC bit 0x10)", OFFSET(fw_rc_rows), AV_OPT_TYPE_BOOL, { .i64 = 0 }, 0, 1, FLAGS },
    { "fw_rc_unit", "Unit of R/Ravg: 0 bits per pixel, 1 bits per macroblock", OFFSET(fw_rc_unit), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, 1, FLAGS },
    { "isize_ratio", "Firmware RC I/P picture size ratio", OFFSET(isize_ratio), AV_OPT_TYPE_INT, { .i64 = 3 }, 1, 16, FLAGS },
    { "init_bpp", "Expected bits per pixel at QP scale 1 (seeds the RC state)", OFFSET(init_bpp), AV_OPT_TYPE_DOUBLE, { .dbl = 1.0 }, 0.01, 16, FLAGS },
    { NULL },
};

static const FFCodecDefault envideo_encode_h264_defaults[] = {
    { "b",  "0" },
    { "g",  "30" },
    { "bf", "0" },
    { NULL },
};

static const AVClass envideo_encode_h264_class = {
    .class_name = "h264_envideo",
    .item_name  = av_default_item_name,
    .option     = envideo_encode_h264_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

static const AVCodecHWConfigInternal *const envideo_encode_h264_hw_configs[] = {
    HW_CONFIG_ENCODER_FRAMES(ENVIDEO, ENVIDEO),
    NULL,
};

const FFCodec ff_h264_envideo_encoder = {
    .p.name         = "h264_envideo",
    CODEC_LONG_NAME("H.264/AVC (envideo, NVENC)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_H264,
    .priv_data_size = sizeof(EnvideoEncodeH264Context),
    .init           = &envideo_encode_h264_init,
    FF_CODEC_RECEIVE_PACKET_CB(&envideo_encode_h264_receive_packet),
    .close          = &envideo_encode_h264_close,
    .p.priv_class   = &envideo_encode_h264_class,
    .p.capabilities = AV_CODEC_CAP_DELAY | AV_CODEC_CAP_HARDWARE |
                      AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    .caps_internal  = FF_CODEC_CAP_NOT_INIT_THREADSAFE | FF_CODEC_CAP_INIT_CLEANUP,
    .defaults       = envideo_encode_h264_defaults,
    CODEC_PIXFMTS(AV_PIX_FMT_ENVIDEO),
    .hw_configs     = envideo_encode_h264_hw_configs,
    .p.wrapper_name = "envideo",
};
