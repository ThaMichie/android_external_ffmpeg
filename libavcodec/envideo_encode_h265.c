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
 * The shared job, buffer and submission code is in envideo_encode.c.
 */

#include <envideo/classes/nvenc_drv.h>

#include "libavutil/intreadwrite.h"
#include "libavutil/opt.h"

#include "cbs.h"
#include "cbs_h265.h"
#include "codec_internal.h"
#include "envideo_encode.h"
#include "hevc/hevc.h"
#include "hw_base_encode_h265.h"
#include "hwconfig.h"

#define NVENC_APP_ID_H265               3

/*
 * Control blocks after the 1024-byte picture set-up, each 256-byte aligned as NVIDIA lays
 * them out: with ours packed (MD at 0x540) the H.265 core never started (runs s20-s21).
 */
#define SETUP_OFF_SLICE  1024
#define SETUP_OFF_MD     1280
#define SETUP_OFF_Q      1536
#define SETUP_OFF_ME     1792

typedef struct EnvideoEncodeH265Picture {
    int poc;
} EnvideoEncodeH265Picture;

typedef struct EnvideoEncodeH265Context {
    FFEnvideoEncodeContext common;   /* must be first */

    int qp;
    int subframe;                    /* control params bits 17-18 */

    FFHWBaseEncodeH265 units;
    CodedBitstreamContext *cbc;
    CodedBitstreamFragment au;

    int ctb_size, ctb_width, ctb_height;
    int64_t idr_display_order;
} EnvideoEncodeH265Context;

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
    EnvideoEncodeH265Picture *priv = ff_envideo_encode_codec_priv(pic);
    FFEnvideoEncodeContext   *com  = &ctx->common;
    const H265RawSPS *sps = &ctx->units.raw_sps;
    const H265RawPPS *pps = &ctx->units.raw_pps;
    nvenc_h265_drv_pic_setup_s *s  = (void *)base;
    nvenc_h265_slice_control_s *sl = (void *)(base + SETUP_OFF_SLICE);
    nvenc_h265_md_control_s    *md = (void *)(base + SETUP_OFF_MD);
    uint8_t                    *me = base + SETUP_OFF_ME;
    nvenc_h264_me_limit_mv_s  *lim = (void *)(me + 20);
    nvenc_h265_pic_control_s   *pc = &s->pic_control;
    int is_p = pic->type == FF_HW_PICTURE_TYPE_P;
    int ctbs = ctx->ctb_width * ctx->ctb_height;

    memset(base, 0, FF_ENVIDEO_ENC_SETUP_SIZE);
    s->magic = NVENC_MAGIC_5_0;

    s->input_cfg.frame_width_minus1  = com->coded_width - 1;
    s->input_cfg.frame_height_minus1 = com->coded_height - 1;
    s->input_cfg.sfc_pitch           = in_pitch;
    s->input_cfg.sfc_pitch_chroma    = in_pitch;
    s->input_cfg.tiled_16x16         = 0;
    s->input_cfg.block_height        = in->is_pitch ? 0 : ff_ctz(in->gob_height);
    s->refpic_cfg = s->input_cfg;
    s->refpic_cfg.sfc_pitch = s->refpic_cfg.sfc_pitch_chroma = com->recon_pitch;
    s->refpic_cfg.tiled_16x16 = 1;
    s->refpic_cfg.block_height = 0;
    s->refpic_cfg.chroma_top_frm_offset = com->recon_luma_size / 256;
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
    pc->codec                = 5;     /* NVIDIA's value; with 0 the core stopped after 2 CTUs (s20) */
    pc->hist_buf_size        = com->history_size;
    pc->bitstream_buf_size   = com->bitstream_size;
    pc->pic_type             = pic->type == FF_HW_PICTURE_TYPE_IDR ? 3 :
                               pic->type == FF_HW_PICTURE_TYPE_I   ? 2 : 0;
    pc->ref_pic_flag         = pic->is_reference;
    /*
     * One slice of all CTUs in slice mode 0: the back end takes the slice length from it (in
     * mode 1 from max_slice_size), and without one it never signals the end of the slice and
     * the firmware waits forever (run s22)
     */
    pc->slice_mode           = 0;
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

    /*
     * Mode decision as NVIDIA sets it: all intra directions, 8x8 to 32x32 intra and
     * transforms (no 4x4), intra search mode 7, MV cost; inter partitions and skip for P
     */
    md->h265_intra_luma4x4_mode_enable = md->h265_intra_luma8x8_mode_enable = 0xffffffff;
    md->h265_intra_luma16x16_mode_enable = md->h265_intra_luma32x32_mode_enable = 0xffffffff;
    md->h265_intra_luma_mode_enable_leftbits = 0x3fffffff;
    md->intra_mode_8x8_enable = md->intra_mode_16x16_enable = md->intra_mode_32x32_enable = 1;
    md->h265_intra_chroma_mode_enable = 0x1f;
    md->tusize_8x8_enable = md->tusize_16x16_enable = md->tusize_32x32_enable = 1;
    md->ip_search_mode = 7;
    md->mv_cost_enable = 1;
    md->cu16x16_part_2Nx2N_enable = md->cu16x16_part_2NxN_enable = 1;
    md->cu16x16_part_Nx2N_enable  = md->cu16x16_part_NxN_enable  = 1;
    md->cu32x32_part_2Nx2N_enable = md->cu32x32_part_2NxN_enable = 1;
    md->cu32x32_part_Nx2N_enable  = 1;
    if (is_p)
        md->pskip_enable = 1;

    /*
     * Motion search, on every picture (the H.265 code runs it on I pictures too; with the
     * block all zero the core never started, s20). This firmware reads the H.265 block in
     * its own layout, not the H.264 one of the public header: words set by offset, the vector
     * limits at +20 (in the H.264 limit layout), +-1024 x +-256 pixels.
     */
    AV_WL32(me + 16, 0x00074002);
    me[28] = 0x80;
    me[29] = 0x02;
    me[39] = 0xa9;
    AV_WL32(me + 56, 0x3c3c0089);
    AV_WL32(me + 60, 0x89003c3c);
    me[64] = 0x03;
    AV_WL32(me + 104, 0x1c080800);
    AV_WL32(me + 108, 0x00000808);
    AV_WL32(me + 156, 110);          /* search cache, CTBs */
    lim->mv_limit_enable = 1;
    lim->left_mvx_int = -1024;
    lim->right_mvx_int = 1023;
    lim->top_mvy_int  = -256;
    lim->bottom_mvy_int = 255;
}

static int envideo_encode_h265_init_picture(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    EnvideoEncodeH265Picture *priv = ff_envideo_encode_codec_priv(pic);

    if (pic->type == FF_HW_PICTURE_TYPE_IDR)
        ctx->idr_display_order = pic->display_order;
    priv->poc = pic->display_order - ctx->idr_display_order;
    return 0;
}

static uint32_t envideo_encode_h265_control_params(AVCodecContext *avctx, FFHWBaseEncodePicture *pic)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    /* codec 3 and FORCE_OUT_PIC as NVIDIA sends them: without, the core stops after 2 CTUs */
    return 3 | NVENC_CTRL_FORCE_OUT_PIC | NVENC_CTRL_SUBFRAME(ctx->subframe);
}

static const FFEnvideoEncodeType envideo_encode_type_h265 = {
    .app_id                  = NVENC_APP_ID_H265,
    .picture_priv_size       = sizeof(EnvideoEncodeH265Picture),
    .mepred_on_every_picture = 1,    /* the H.265 code takes the ME predictors on every picture */
    .init_picture            = &envideo_encode_h265_init_picture,
    .fill_setup              = &envideo_encode_h265_fill_setup,
    .control_params          = &envideo_encode_h265_control_params,
    .write_headers           = &envideo_encode_h265_write_headers,
};

static av_cold int envideo_encode_h265_close(AVCodecContext *avctx)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    ff_envideo_encode_close(avctx);
    ff_cbs_fragment_free(&ctx->au);
    ff_cbs_close(&ctx->cbc);
    return 0;
}

static av_cold int envideo_encode_h265_init(AVCodecContext *avctx)
{
    EnvideoEncodeH265Context *ctx = avctx->priv_data;
    FFHWBaseEncodeContext   *base = &ctx->common.base;
    FFHWBaseEncodeH265Opts opts = { 0 };
    int coded_w = FFALIGN(avctx->width, 32), coded_h = FFALIGN(avctx->height, 32);
    H265RawSPS *sps;
    int err;

    /*
     * CTB 32 (CU 8..32, TU 4..32 as hw_base_encode_h265 writes them). The coded size is a
     * whole number of CTBs, cropped by the SPS conformance window: with a half-height last
     * CTB row the core stopped there (run s20). Envideo surfaces are allocated 32-line
     * aligned, so the engine's reads of the padding stay inside the frame.
     */
    ctx->ctb_size   = 32;
    ctx->ctb_width  = (coded_w + ctx->ctb_size - 1) / ctx->ctb_size;
    ctx->ctb_height = (coded_h + ctx->ctb_size - 1) / ctx->ctb_size;

    err = ff_envideo_encode_init(avctx, &envideo_encode_type_h265, coded_w, coded_h,
                                 ctx->ctb_width * 2, ctx->ctb_height * 2);
    if (err < 0)
        return err;
    base->surface_width     = coded_w;
    base->surface_height    = coded_h;
    base->slice_block_width = base->slice_block_height = ctx->ctb_size;

    /*
     * The engine codes 8-bit 4:2:0 only (no 10-bit surface path): Main. The parameter-set
     * helper takes the profile from the context, so it must be set before it runs.
     */
    if (avctx->profile == AV_PROFILE_UNKNOWN)
        avctx->profile = AV_PROFILE_HEVC_MAIN;
    if (avctx->profile != AV_PROFILE_HEVC_MAIN) {
        av_log(avctx, AV_LOG_ERROR, "Only the Main profile is supported.\n");
        return AVERROR(ENOSYS);
    }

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
    /*
     * The engine writes the slice QP as a delta from 26 whatever pps_data says, so the PPS
     * must start at 26 (as NVIDIA's does); with ours at the QP the picture decoded wrong
     * from its first CTU (run s26)
     */
    ctx->units.raw_pps.init_qp_minus26 = 0;
    return ff_envideo_encode_write_extradata(avctx, 512);
}

#define OFFSET(x) offsetof(EnvideoEncodeH265Context, x)
#define FLAGS (AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM)
static const AVOption envideo_encode_h265_options[] = {
    { "idr_interval", "Distance (in I-frames) between key frames",
      OFFSET(common.base.idr_interval), AV_OPT_TYPE_INT, { .i64 = 0 }, 0, INT_MAX, FLAGS },
    { "async_depth", "Pictures in flight on the engine",
      OFFSET(common.base.async_depth), AV_OPT_TYPE_INT, { .i64 = 2 }, 1, MAX_ASYNC_DEPTH, FLAGS },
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
    { "qmin", "-1" },   /* unset: the firmware RC gets 1..51 (FFmpeg's default 31 capped it) */
    { "qmax", "-1" },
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
    FF_CODEC_RECEIVE_PACKET_CB(&ff_envideo_encode_receive_packet),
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
