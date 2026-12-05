/*
 * H.265 encoding on NVENC through envideo (Tegra X1 / NVENC interface 5.0)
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
 * Same split as h264_envideo: the engine writes the slice segment headers and the slice
 * data from the picture set-up (NVIDIA's documented nvenc_h265_* layout); VPS/SPS/PPS come
 * from CBS through hw_base_encode_h265, and every SPS/PPS field the engine is programmed
 * with is copied from the CBS structures so the two cannot disagree. Tools the set-up
 * has no field for stay off in the parameter sets (SAO, temporal MV prediction, PCM,
 * long-term references, tiles, weighted prediction, scaling lists).
 *
 * TODO: the job/buffer/submission code is shared with h264_envideo; move it into a common
 * envideo_encode.c (as vaapi_encode.c) before this goes upstream.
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
#include "cbs_h265.h"
#include "codec_internal.h"
#include "encode.h"
#include "hevc/hevc.h"
#include "hw_base_encode.h"
#include "hw_base_encode_h265.h"
#include "hwconfig.h"

#define NVENC_SET_APPLICATION_ID        0x200
#define   NVENC_APP_ID_H265             3
#define NVENC_EXECUTE                   0x300
#define   NVENC_EXECUTE_AWAKEN          (1u << 8)
#define NVENC_SET_IN_REF_PIC_LUMA(i)    (0x400 + 4 * (i))
#define NVENC_SET_CONTROL_PARAMS        0x700
#define   NVENC_CTRL_SUBFRAME(m)        ((uint32_t)(m) << 17)
#define NVENC_SET_PICTURE_INDEX         0x704
#define NVENC_SET_IN_RCDATA             0x70c
#define NVENC_SET_IN_DRV_PIC_SETUP      0x710
#define NVENC_SET_OUT_ENC_STATUS        0x718
#define NVENC_SET_OUT_BITSTREAM         0x71c
#define NVENC_SET_IOHISTORY             0x720
#define NVENC_SET_IO_RC_PROCESS         0x724
#define NVENC_SET_OUT_COLOC_DATA        0x72c
#define NVENC_SET_OUT_REF_PIC_LUMA      0x730
#define NVENC_SET_IN_MEPRED             0x738
#define NVENC_SET_OUT_MEPRED            0x73c
#define NVENC_SET_IN_CUR_PIC            0x734
#define NVENC_SET_IN_CUR_PIC_CHROMA_U   0x740

#define NVENC_MAGIC_5_0                 0xd0b70006

/* job map: the 1024-byte picture set-up, its control blocks, then the command buffer */
#define SETUP_OFF_SLICE  1024
#define SETUP_OFF_ME     (SETUP_OFF_SLICE + 128)
#define SETUP_OFF_MD     (SETUP_OFF_ME + 192)
#define SETUP_OFF_Q      (SETUP_OFF_MD + 128)
#define SETUP_SIZE       4096
#define CMDBUF_OFF       SETUP_SIZE
#define CMDBUF_SIZE      4096
#define JOB_MAP_SIZE     (CMDBUF_OFF + CMDBUF_SIZE)

#define STATUS_SIZE      (2 << 20)
#define RC_BUF_SIZE      (256 << 10)

typedef struct EnvideoEncodePicture {
    AVBufferRef  *job_ref;
    EnvideoMap   *status;
    EnvideoMap   *bitstream;
    EnvideoMap   *recon;
    EnvideoFence  fence;
    int           poc;
} EnvideoEncodePicture;

typedef struct EnvideoEncodeH265Context {
    FFHWBaseEncodeContext base;      /* must be first */

    int qp;
    int subframe;                    /* control params bits 17-18 */

    FFHWBaseEncodeH265 units;
    CodedBitstreamContext *cbc;
    CodedBitstreamFragment au;

    EnvideoDevice  *device;
    EnvideoChannel *channel;
    AVEnvideoJobPool pool;
    int pool_ready;

    EnvideoMap *history, *rc_process, *rcdata, *coloc, *mepred[2];
    int mepred_cur;

    int ctb_size, ctb_width, ctb_height;
    int coded_width, coded_height;   /* 16-aligned: the engine codes whole 16-row units */
    int recon_pitch;
    size_t recon_luma_size, recon_size, bitstream_size, history_size;
    int64_t idr_display_order;
} EnvideoEncodeH265Context;

static EnvideoMap *new_map(AVCodecContext *avctx, size_t size)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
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

static void free_map(EnvideoMap **m)
{
    if (*m)
        envideo_map_destroy(*m);
    *m = NULL;
}

static int envideo_encode_h265_write_headers(AVCodecContext *avctx, uint8_t *data, size_t *len)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    CodedBitstreamFragment *au = &ctx->au;
    int err;

    err = ff_cbs_insert_unit_content(au, -1, HEVC_NAL_VPS, &ctx->units.raw_vps, NULL);
    if (err >= 0)
        err = ff_cbs_insert_unit_content(au, -1, HEVC_NAL_SPS, &ctx->units.raw_sps, NULL);
    if (err >= 0)
        err = ff_cbs_insert_unit_content(au, -1, HEVC_NAL_PPS, &ctx->units.raw_pps, NULL);
    if (err >= 0)
        err = ff_cbs_write_fragment_data(ctx->cbc, au);
    if (err >= 0 && au->data_size > *len)
        err = AVERROR(ENOSPC);
    if (err >= 0) {
        memcpy(data, au->data, au->data_size);
        *len = au->data_size;
    }
    ff_cbs_fragment_reset(au);
    return err;
}

static void envideo_encode_h265_fill_setup(AVCodecContext *avctx, FFHWBaseEncodePicture *pic,
                                           uint8_t *base, const AVEnvideoFrame *in, int in_pitch)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    EnvideoEncodePicture    *priv = pic->priv;
    const H265RawSPS *sps = &ctx->units.raw_sps;
    const H265RawPPS *pps = &ctx->units.raw_pps;
    nvenc_h265_drv_pic_setup_s *s  = (void *)base;
    nvenc_h265_slice_control_s *sl = (void *)(base + SETUP_OFF_SLICE);
    nvenc_h265_md_control_s    *md = (void *)(base + SETUP_OFF_MD);
    nvenc_h265_pic_control_s   *pc = &s->pic_control;
    int is_p = pic->type == FF_HW_PICTURE_TYPE_P;
    int ctbs = ctx->ctb_width * ctx->ctb_height;

    memset(base, 0, SETUP_SIZE);
    s->magic = NVENC_MAGIC_5_0;

    s->input_cfg.frame_width_minus1  = ctx->coded_width - 1;
    s->input_cfg.frame_height_minus1 = ctx->coded_height - 1;
    s->input_cfg.sfc_pitch           = in_pitch;
    s->input_cfg.sfc_pitch_chroma    = in_pitch;
    s->input_cfg.tiled_16x16         = 0;
    s->input_cfg.block_height        = in->is_pitch ? 0 : ff_ctz(in->gob_height);
    s->refpic_cfg = s->input_cfg;
    s->refpic_cfg.sfc_pitch = s->refpic_cfg.sfc_pitch_chroma = ctx->recon_pitch;
    s->refpic_cfg.tiled_16x16 = 1;
    s->refpic_cfg.block_height = 0;
    s->refpic_cfg.chroma_top_frm_offset = ctx->recon_luma_size / 256;
    s->outputpic_cfg = s->refpic_cfg;

    /* the engine's copy of the parameter sets: exactly what CBS writes */
    s->sps_data.chroma_format_idc = sps->chroma_format_idc;
    s->sps_data.log2_max_pic_order_cnt_lsb_minus4 = sps->log2_max_pic_order_cnt_lsb_minus4;
    s->sps_data.min_cu_size = sps->log2_min_luma_coding_block_size_minus3;
    s->sps_data.max_cu_size = sps->log2_min_luma_coding_block_size_minus3 +
                              sps->log2_diff_max_min_luma_coding_block_size;
    s->sps_data.min_tu_size = sps->log2_min_luma_transform_block_size_minus2;
    s->sps_data.max_tu_size = sps->log2_min_luma_transform_block_size_minus2 +
                              sps->log2_diff_max_min_luma_transform_block_size;
    s->sps_data.max_transform_depth_inter = sps->max_transform_hierarchy_depth_inter;
    s->sps_data.max_transform_depth_intra = sps->max_transform_hierarchy_depth_intra;
    s->sps_data.amp_enabled_flag = sps->amp_enabled_flag;
    s->sps_data.strong_intra_smoothing_enabled_flag = sps->strong_intra_smoothing_enabled_flag;
    s->sps_data.num_short_term_ref_pic_sets = sps->num_short_term_ref_pic_sets;

    s->pps_data.pic_param_set_id = pps->pps_pic_parameter_set_id;
    s->pps_data.num_ref_idx_l0_active_minus1 = pps->num_ref_idx_l0_default_active_minus1;
    s->pps_data.constrained_intra_pred_flag = pps->constrained_intra_pred_flag;
    s->pps_data.transquant_bypass_enabled_flag = pps->transquant_bypass_enabled_flag;
    s->pps_data.transform_skip_enabled_flag = pps->transform_skip_enabled_flag;
    s->pps_data.deblocking_filter_override_enabled_flag = pps->deblocking_filter_override_enabled_flag;
    s->pps_data.pps_loop_filter_across_slices_enabled_flag = pps->pps_loop_filter_across_slices_enabled_flag;
    s->pps_data.cu_qp_delta_enabled_flag = pps->cu_qp_delta_enabled_flag;
    s->pps_data.diff_cu_qp_delta_depth = pps->diff_cu_qp_delta_depth;
    s->pps_data.output_flag_present_flag = pps->output_flag_present_flag;
    s->pps_data.cabac_init_present_flag = pps->cabac_init_present_flag;
    s->pps_data.pps_slice_chroma_qp_offsets_present = pps->pps_slice_chroma_qp_offsets_present_flag;
    s->pps_data.pic_init_qp_minus26 = pps->init_qp_minus26;
    s->pps_data.pps_cb_qp_offset = pps->pps_cb_qp_offset;
    s->pps_data.pps_cr_qp_offset = pps->pps_cr_qp_offset;
    s->pps_data.dependent_slice_segments_enabled_flag = pps->dependent_slice_segments_enabled_flag;
    s->pps_data.sign_data_hiding_enabled_flag = pps->sign_data_hiding_enabled_flag;
    s->pps_data.log2_parallel_merge_level_minus2 = pps->log2_parallel_merge_level_minus2;

    s->rate_control.QP[0] = s->rate_control.QP[1] = s->rate_control.QP[2] = ctx->qp;
    s->rate_control.maxQP[0] = s->rate_control.maxQP[1] = s->rate_control.maxQP[2] = 51;
    s->rate_control.gop_length = 0xffffffff;

    pc->slice_control_offset = SETUP_OFF_SLICE;
    pc->me_control_offset    = SETUP_OFF_ME;
    pc->md_control_offset    = SETUP_OFF_MD;
    pc->q_control_offset     = SETUP_OFF_Q;
    pc->hist_buf_size        = ctx->history_size;
    pc->bitstream_buf_size   = ctx->bitstream_size;
    pc->pic_type             = pic->type == FF_HW_PICTURE_TYPE_IDR ? 3 :
                               pic->type == FF_HW_PICTURE_TYPE_I   ? 2 : 0;
    pc->ref_pic_flag         = pic->is_reference;
    pc->slice_mode           = 1;
    pc->e4byteStartCode      = 1;
    pc->pic_output_flag      = 1;
    pc->pic_order_cnt_lsb    = priv->poc & ((1 << (sps->log2_max_pic_order_cnt_lsb_minus4 + 4)) - 1);
    pc->ceil_log2_pic_size_in_ctbs = av_ceil_log2(ctbs);
    pc->nal_unit_type        = pic->type == FF_HW_PICTURE_TYPE_IDR ? HEVC_NAL_IDR_W_RADL : HEVC_NAL_TRAIL_R;
    pc->nuh_temporal_id_plus1 = 1;
    pc->mpec_threshold       = ctx->ctb_width;
    memset(pc->l0, -1, sizeof(pc->l0));
    memset(pc->l1, -1, sizeof(pc->l1));
    if (is_p) {
        /* explicit short-term RPS in the slice header: the previous picture only */
        pc->short_term_ref_pic_set_sps_flag = 0;
        pc->short_term_rps.num_negative_pics = 1;
        pc->short_term_rps.delta_poc_s0_minus1[0] = 0;
        pc->short_term_rps.used_by_curr_pic_s0_flag = 1;
        pc->l0[0] = 0;
        pc->temp_dist_l0[0] = 1;
    }

    sl->num_ctus     = ctbs;
    sl->qp_avr       = ctx->qp;
    sl->qp_slice_min = 0;
    sl->qp_slice_max = 51;
    sl->slice_type   = is_p ? HEVC_SLICE_P : HEVC_SLICE_I;
    sl->force_intra  = !is_p;
    sl->slice_loop_filter_across_slices_enabled_flag = pps->pps_loop_filter_across_slices_enabled_flag;

    /* mode decision: intra everywhere; inter partitions and skip for P */
    md->h265_intra_luma4x4_mode_enable = md->h265_intra_luma8x8_mode_enable = 0xffffffff;
    md->h265_intra_luma16x16_mode_enable = md->h265_intra_luma32x32_mode_enable = 0xffffffff;
    md->h265_intra_luma_mode_enable_leftbits = 0x3fffffff;
    md->intra_mode_4x4_enable = md->intra_mode_8x8_enable = 1;
    md->intra_mode_16x16_enable = md->intra_mode_32x32_enable = 1;
    md->h265_intra_chroma_mode_enable = 0x1f;
    md->tusize_4x4_enable = md->tusize_8x8_enable = 1;
    md->tusize_16x16_enable = md->tusize_32x32_enable = 1;
    if (is_p) {
        md->cu16x16_part_2Nx2N_enable = md->cu32x32_part_2Nx2N_enable = 1;
        md->pskip_enable = 1;
        md->mv_cost_enable = 1;
    }
}

static int envideo_encode_h265_init_picture(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    EnvideoEncodePicture    *priv = pic->priv;
    bool new_buffer;

    priv->job_ref = av_envideo_job_pool_get(&ctx->pool, &new_buffer);
    if (!priv->job_ref)
        return AVERROR(ENOMEM);
    priv->status    = new_map(avctx, STATUS_SIZE);
    priv->bitstream = new_map(avctx, ctx->bitstream_size);
    priv->recon     = new_map(avctx, ctx->recon_size);
    if (!priv->status || !priv->bitstream || !priv->recon)
        return AVERROR(ENOMEM);
    if (pic->type == FF_HW_PICTURE_TYPE_IDR)
        ctx->idr_display_order = pic->display_order;
    priv->poc = pic->display_order - ctx->idr_display_order;
    return 0;
}

static int envideo_encode_h265_issue(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    EnvideoEncodePicture    *priv = pic->priv;
    AVEnvideoJob             *job = (AVEnvideoJob *)priv->job_ref->data;
    const AVFrame            *in  = pic->input_image;
    const AVEnvideoFrame *evframe = (const AVEnvideoFrame *)in->buf[0]->data;
    EnvideoCmdbuf *cb = job->cmdbuf;

    if (pic->type == FF_HW_PICTURE_TYPE_P && (!pic->refs[0][0] || !pic->refs[0][0]->priv))
        return AVERROR_BUG;
    if (envideo_map_pin(evframe->map, ctx->channel) < 0)
        return AVERROR(EIO);

    envideo_encode_h265_fill_setup(avctx, pic, envideo_map_get_cpu_addr(job->input_map),
                                   evframe, in->linesize[0]);

#define VAL(m, v)    do { if (envideo_cmdbuf_push_value(cb, m, v) < 0) return AVERROR(EIO); } while (0)
#define REL(m, t, o) do { if (envideo_cmdbuf_push_reloc(cb, m, t, o, EnvideoRelocType_Default, 8) < 0) \
                              return AVERROR(EIO); } while (0)
    if (envideo_cmdbuf_clear(cb) < 0 || envideo_cmdbuf_begin(cb, EnvideoEngine_Nvenc) < 0)
        return AVERROR(EIO);
    VAL(NVENC_SET_APPLICATION_ID, NVENC_APP_ID_H265);
    VAL(NVENC_SET_CONTROL_PARAMS, NVENC_CTRL_SUBFRAME(ctx->subframe));
    VAL(NVENC_SET_PICTURE_INDEX, (uint32_t)pic->encode_order);
    REL(NVENC_SET_IN_DRV_PIC_SETUP, job->input_map, 0);
    REL(NVENC_SET_IN_RCDATA,        ctx->rcdata, 0);
    REL(NVENC_SET_OUT_ENC_STATUS,   priv->status, 0);
    REL(NVENC_SET_OUT_BITSTREAM,    priv->bitstream, 0);
    REL(NVENC_SET_IOHISTORY,        ctx->history, 0);
    REL(NVENC_SET_IO_RC_PROCESS,    ctx->rc_process, 0);
    REL(NVENC_SET_OUT_COLOC_DATA,   ctx->coloc, 0);
    REL(NVENC_SET_OUT_REF_PIC_LUMA, priv->recon, 0);
    /* the H.265 code takes the ME predictor buffers on every picture */
    REL(NVENC_SET_IN_MEPRED,  ctx->mepred[ctx->mepred_cur], 0);
    REL(NVENC_SET_OUT_MEPRED, ctx->mepred[ctx->mepred_cur ^ 1], 0);
    ctx->mepred_cur ^= 1;
    if (pic->type == FF_HW_PICTURE_TYPE_P)
        REL(NVENC_SET_IN_REF_PIC_LUMA(0), ((EnvideoEncodePicture *)pic->refs[0][0]->priv)->recon, 0);
    REL(NVENC_SET_IN_CUR_PIC,          evframe->map, 0);
    REL(NVENC_SET_IN_CUR_PIC_CHROMA_U, evframe->map, in->data[1] - in->data[0]);
    VAL(NVENC_EXECUTE, NVENC_EXECUTE_AWAKEN);
#undef VAL
#undef REL
    if (envideo_cmdbuf_end(cb) < 0 || envideo_channel_submit(ctx->channel, cb, &priv->fence) < 0)
        return AVERROR(EIO);
    return 0;
}

static int envideo_encode_h265_output(AVCodecContext *avctx, FFHWBaseEncodePicture *pic,
                                      AVPacket *pkt)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    EnvideoEncodePicture    *priv = pic->priv;
    /* the H.265 status starts like the shared one: picture_index, error status, bits */
    const nvenc_pic_stat_s *stat = envideo_map_get_cpu_addr(priv->status);
    uint8_t headers[512];
    size_t hlen = 0, bytes;
    int err;

    if (envideo_fence_wait(ctx->device, priv->fence, 2000000) < 0) {
        av_log(avctx, AV_LOG_ERROR, "Picture %"PRId64" did not complete (sub-frame mode %d).\n",
               pic->encode_order, ctx->subframe);
        return AVERROR(EIO);
    }
    pic->encode_complete = 1;
    if (stat->error_status != 2 || stat->ucode_error_status) {
        av_log(avctx, AV_LOG_ERROR, "Picture %"PRId64": firmware status %u, code 0x%x.\n",
               pic->encode_order, stat->error_status, stat->ucode_error_status);
        return AVERROR_EXTERNAL;
    }
    bytes = stat->total_bit_count / 8;
    av_log(avctx, AV_LOG_VERBOSE, "pic %"PRId64" type %s bits %u avgQP %d\n",
           pic->encode_order, ff_hw_base_encode_get_pictype_name(pic->type),
           stat->total_bit_count, stat->avgQP);
    if (!bytes || bytes > ctx->bitstream_size)
        return AVERROR_EXTERNAL;

    if (pic->type == FF_HW_PICTURE_TYPE_IDR && !(avctx->flags & AV_CODEC_FLAG_GLOBAL_HEADER)) {
        hlen = sizeof(headers);
        err = envideo_encode_h265_write_headers(avctx, headers, &hlen);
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

static int envideo_encode_h265_free_picture(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodePicture *priv = pic->priv;
    if (!priv)
        return 0;
    av_buffer_unref(&priv->job_ref);
    free_map(&priv->status);
    free_map(&priv->bitstream);
    free_map(&priv->recon);
    return 0;
}

static const FFHWEncodePictureOperation envideo_encode_h265_ops = {
    .priv_size = sizeof(EnvideoEncodePicture),
    .init      = &envideo_encode_h265_init_picture,
    .issue     = &envideo_encode_h265_issue,
    .output    = &envideo_encode_h265_output,
    .free      = &envideo_encode_h265_free_picture,
};

static int envideo_encode_h265_receive_packet(AVCodecContext *avctx, AVPacket *pkt)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    return ff_hw_base_encode_receive_packet(&ctx->base, avctx, pkt);
}

static av_cold int envideo_encode_h265_close(AVCodecContext *avctx)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    ff_hw_base_encode_close(&ctx->base);
    if (ctx->pool_ready)
        av_envideo_job_pool_uninit(&ctx->pool);
    free_map(&ctx->history);
    free_map(&ctx->rc_process);
    free_map(&ctx->rcdata);
    free_map(&ctx->coloc);
    free_map(&ctx->mepred[0]);
    free_map(&ctx->mepred[1]);
    if (ctx->channel)
        envideo_channel_destroy(ctx->channel);
    ctx->channel = NULL;
    ff_cbs_fragment_free(&ctx->au);
    ff_cbs_close(&ctx->cbc);
    return 0;
}

static av_cold int envideo_encode_h265_init(AVCodecContext *avctx)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    FFHWBaseEncodeContext   *base = &ctx->base;
    FFHWBaseEncodeH265Opts opts = { 0 };
    AVEnvideoDeviceContext *hwctx;
    H265RawSPS *sps;
    int err;

    err = ff_hw_base_encode_init(avctx, base);
    if (err < 0)
        return err;
    base->op = &envideo_encode_h265_ops;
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
                                 CMDBUF_OFF, CMDBUF_SIZE) < 0)
        return AVERROR(ENOMEM);
    ctx->pool_ready = 1;

    /* CTB 32 (CU 8..32, TU 4..32 as hw_base_encode_h265 writes them); the engine codes
     * whole 16-row units, so the coded size is 16-aligned with a conformance window */
    ctx->ctb_size     = 32;
    ctx->coded_width  = FFALIGN(avctx->width, 16);
    ctx->coded_height = FFALIGN(avctx->height, 16);
    base->surface_width      = ctx->coded_width;
    base->surface_height     = ctx->coded_height;
    base->slice_block_width  = base->slice_block_height = ctx->ctb_size;
    ctx->ctb_width  = (ctx->coded_width  + ctx->ctb_size - 1) / ctx->ctb_size;
    ctx->ctb_height = (ctx->coded_height + ctx->ctb_size - 1) / ctx->ctb_size;
    ctx->recon_pitch     = ctx->coded_width;
    ctx->recon_luma_size = FFALIGN((size_t)ctx->recon_pitch * ctx->coded_height, 256);
    ctx->recon_size      = ctx->recon_luma_size + (size_t)ctx->recon_pitch * FFALIGN(ctx->coded_height / 2, 16);
    ctx->bitstream_size  = FFMAX(1 << 20, FFALIGN((size_t)ctx->coded_width * ctx->coded_height * 3 / 2, 4096));
    /* 192 bytes per 16x16 block for one row more, as for H.264 (to be measured for H.265) */
    ctx->history_size    = FFALIGN((size_t)192 * (ctx->coded_width / 16) * (ctx->coded_height / 16 + 1), 4096);

    ctx->history    = new_map(avctx, FFMAX(ctx->history_size, (size_t)RC_BUF_SIZE));
    ctx->rc_process = new_map(avctx, RC_BUF_SIZE);
    ctx->rcdata     = new_map(avctx, RC_BUF_SIZE);
    ctx->coloc      = new_map(avctx, FFMAX((size_t)(ctx->coded_width / 16) * (ctx->coded_height / 16 + 1) * 64,
                                           (size_t)RC_BUF_SIZE));
    for (int i = 0; i < 2; i++)
        ctx->mepred[i] = new_map(avctx, FFMAX((size_t)FFALIGN(ctx->ctb_width * 2, 4) *
                                              (ctx->ctb_height * 2 + 1) * 4, 4096));
    if (!ctx->history || !ctx->rc_process || !ctx->rcdata || !ctx->coloc ||
        !ctx->mepred[0] || !ctx->mepred[1])
        return AVERROR(ENOMEM);

    err = ff_hw_base_init_gop_structure(base, avctx, 1, 0, 0, 0);
    if (err < 0)
        return err;
    err = ff_cbs_init(&ctx->cbc, AV_CODEC_ID_HEVC, avctx);
    if (err < 0)
        return err;

    opts.fixed_qp_idr = ctx->qp;
    opts.nb_slices = 1;
    opts.slice_block_rows = ctx->ctb_height;
    opts.slice_block_cols = ctx->ctb_width;
    err = ff_hw_base_encode_init_params_h265(base, avctx, &ctx->units, &opts);
    if (err < 0)
        return err;
    /* tools the set-up cannot program stay off; the rest as the helper chose them */
    sps = &ctx->units.raw_sps;
    sps->sample_adaptive_offset_enabled_flag = 0;
    sps->sps_temporal_mvp_enabled_flag       = 0;
    sps->pcm_enabled_flag                    = 0;
    sps->long_term_ref_pics_present_flag     = 0;
    sps->scaling_list_enabled_flag           = 0;
    ctx->units.raw_pps.weighted_pred_flag    = 0;
    ctx->units.raw_pps.weighted_bipred_flag  = 0;
    ctx->units.raw_pps.tiles_enabled_flag    = 0;
    ctx->units.raw_pps.entropy_coding_sync_enabled_flag = 0;
    ctx->units.raw_pps.lists_modification_present_flag  = 0;
    ctx->units.raw_pps.num_extra_slice_header_bits      = 0;

    if (avctx->flags & AV_CODEC_FLAG_GLOBAL_HEADER) {
        size_t len = 512;
        avctx->extradata = av_mallocz(len + AV_INPUT_BUFFER_PADDING_SIZE);
        if (!avctx->extradata)
            return AVERROR(ENOMEM);
        err = envideo_encode_h265_write_headers(avctx, avctx->extradata, &len);
        if (err < 0)
            return err;
        avctx->extradata_size = len;
    }
    return 0;
}

#define OFFSET(x) offsetof(EnvideoEncodeH265Context, x)
#define FLAGS (AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM)
static const AVOption envideo_encode_h265_options[] = {
    { "idr_interval", "Distance (in I-frames) between key frames",
      OFFSET(base.idr_interval), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, INT_MAX, FLAGS },
    { "async_depth", "Pictures in flight on the engine",
      OFFSET(base.async_depth), AV_OPT_TYPE_INT, { .i64 = 2 }, 1, MAX_ASYNC_DEPTH, FLAGS },
    { "qp", "Constant QP (I and P)", OFFSET(qp), AV_OPT_TYPE_INT, { .i64 = 28 }, 0, 51, FLAGS },
    /* measurement option: which output mode completes on this firmware (hevc1) */
    { "subframe", "Sub-frame mode (control params bits 17-18): 0 frame, 1 slice flush, 3 offsets + flush",
      OFFSET(subframe), AV_OPT_TYPE_INT, { .i64 = 1 }, 0, 3, FLAGS },
    { NULL },
};

static const FFCodecDefault envideo_encode_h265_defaults[] = {
    { "b",  "0" },
    { "g",  "1" },   /* intra only until H.265 P pictures are measured */
    { "bf", "0" },
    { NULL },
};

static const AVClass envideo_encode_h265_class = {
    .class_name = "hevc_envideo",
    .item_name  = av_default_item_name,
    .option     = envideo_encode_h265_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

static const AVCodecHWConfigInternal *const envideo_encode_h265_hw_configs[] = {
    HW_CONFIG_ENCODER_FRAMES(ENVIDEO, ENVIDEO),
    NULL,
};

const FFCodec ff_hevc_envideo_encoder = {
    .p.name         = "hevc_envideo",
    CODEC_LONG_NAME("H.265/HEVC (envideo, NVENC)"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_HEVC,
    .priv_data_size = sizeof(EnvideoEncodeH265Context),
    .init           = &envideo_encode_h265_init,
    FF_CODEC_RECEIVE_PACKET_CB(&envideo_encode_h265_receive_packet),
    .close          = &envideo_encode_h265_close,
    .p.priv_class   = &envideo_encode_h265_class,
    .p.capabilities = AV_CODEC_CAP_DELAY | AV_CODEC_CAP_HARDWARE |
                      AV_CODEC_CAP_DR1 | AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    .caps_internal  = FF_CODEC_CAP_NOT_INIT_THREADSAFE | FF_CODEC_CAP_INIT_CLEANUP,
    .defaults       = envideo_encode_h265_defaults,
    CODEC_PIXFMTS(AV_PIX_FMT_ENVIDEO),
    .hw_configs     = envideo_encode_h265_hw_configs,
    .p.wrapper_name = "envideo",
};
